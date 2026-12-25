//! Decoding of h5ad dataframes and plain HDF5 datasets into memory, plus a
//! minimal h5ad writer. `obs_var` builds its Parquet export on top of the
//! decoders.

use hdf5::types::{TypeDescriptor, VarLenUnicode};
use hdf5::{Container, File, Group, IndexType, IterationOrder, Location, LocationType};
use ndarray::ArrayView2;
use std::ops::Deref;
use std::path::Path;
use std::str::FromStr;

use crate::h5::ann_store::{AnnFile, NodeKind};
use crate::h5::tenx::read_string_dataset;
use crate::prelude::*;

///////////
// Types //
///////////

/// A decoded h5ad dataframe column (or any 1-D dataset)
#[derive(Clone, Debug, PartialEq)]
pub enum ColumnData {
    /// Integers that all fit R's integer type, `None` for missing
    Integer(Vec<Option<i32>>),
    /// Integers of which at least one does not fit R's integer type
    BigInt(Vec<Option<i64>>),
    /// Floats widened to `f64`; NaN stays NaN, `None` is NULL
    Double(Vec<Option<f64>>),
    /// Booleans
    Boolean(Vec<Option<bool>>),
    /// Strings
    String(Vec<Option<String>>),
    /// Categorical; a code outside `0..categories.len()` is NULL
    Categorical {
        /// Per-row level codes
        codes: Vec<i32>,
        /// Levels
        categories: Vec<String>,
    },
}

impl ColumnData {
    /// Number of rows
    ///
    /// ### Returns
    ///
    /// The column length.
    pub(crate) fn len(&self) -> usize {
        match self {
            ColumnData::Integer(v) => v.len(),
            ColumnData::BigInt(v) => v.len(),
            ColumnData::Double(v) => v.len(),
            ColumnData::Boolean(v) => v.len(),
            ColumnData::String(v) => v.len(),
            ColumnData::Categorical { codes, .. } => codes.len(),
        }
    }

    /// Keep the rows at `keep`, in that order
    ///
    /// ### Params
    ///
    /// * `keep` - 0-based row positions, all `< self.len()`
    ///
    /// ### Returns
    ///
    /// The filtered column.
    #[cfg(feature = "parquet")]
    pub(crate) fn gather(self, keep: &[usize]) -> Self {
        /// The elements at `keep`, in that order.
        ///
        /// ### Params
        ///
        /// * `v` - Values
        /// * `keep` - Positions to take
        ///
        /// ### Returns
        ///
        /// The gathered values.
        fn pick<T: Clone>(v: &[T], keep: &[usize]) -> Vec<T> {
            keep.iter().map(|&i| v[i].clone()).collect()
        }
        match self {
            ColumnData::Integer(v) => ColumnData::Integer(pick(&v, keep)),
            ColumnData::BigInt(v) => ColumnData::BigInt(pick(&v, keep)),
            ColumnData::Double(v) => ColumnData::Double(pick(&v, keep)),
            ColumnData::Boolean(v) => ColumnData::Boolean(pick(&v, keep)),
            ColumnData::String(v) => ColumnData::String(pick(&v, keep)),
            ColumnData::Categorical { codes, categories } => ColumnData::Categorical {
                codes: pick(&codes, keep),
                categories,
            },
        }
    }

    /// Set the rows flagged in `mask` to NULL (anndata nullable encoding)
    ///
    /// ### Params
    ///
    /// * `mask` - `Some(true)` marks a missing value
    fn apply_mask(&mut self, mask: &[Option<bool>]) {
        let missing = |i: usize| mask.get(i).copied().flatten().unwrap_or(false);
        match self {
            ColumnData::Integer(v) => mask_vec(v, missing),
            ColumnData::BigInt(v) => mask_vec(v, missing),
            ColumnData::Double(v) => mask_vec(v, missing),
            ColumnData::Boolean(v) => mask_vec(v, missing),
            ColumnData::String(v) => mask_vec(v, missing),
            ColumnData::Categorical { codes, .. } => {
                for (i, c) in codes.iter_mut().enumerate() {
                    if missing(i) {
                        *c = -1;
                    }
                }
            }
        }
    }

    /// Render the values as categorical levels, the way R's `factor()` turns
    /// non-character levels into strings
    ///
    /// ### Returns
    ///
    /// The levels, or `None` for a categorical of categoricals.
    pub(crate) fn into_levels(self) -> Option<Vec<String>> {
        /// Format every value, `NA` for a missing one.
        ///
        /// ### Params
        ///
        /// * `v` - Values
        /// * `f` - Formatter for present values
        ///
        /// ### Returns
        ///
        /// The strings.
        fn render<T>(v: Vec<Option<T>>, f: impl Fn(T) -> String) -> Vec<String> {
            v.into_iter()
                .map(|x| x.map(&f).unwrap_or_else(|| "NA".to_string()))
                .collect()
        }
        match self {
            ColumnData::Integer(v) => Some(render(v, |x| x.to_string())),
            ColumnData::BigInt(v) => Some(render(v, |x| x.to_string())),
            ColumnData::Double(v) => Some(render(v, |x| x.to_string())),
            ColumnData::Boolean(v) => {
                Some(render(v, |x| if x { "TRUE" } else { "FALSE" }.to_string()))
            }
            ColumnData::String(v) => Some(render(v, |x| x)),
            ColumnData::Categorical { .. } => None,
        }
    }
}

/// Null out the masked entries of an optional vector
///
/// ### Params
///
/// * `v` - Values
/// * `missing` - Whether row `i` is missing
fn mask_vec<T>(v: &mut [Option<T>], missing: impl Fn(usize) -> bool) {
    for (i, x) in v.iter_mut().enumerate() {
        if missing(i) {
            *x = None;
        }
    }
}

/// An h5ad dataframe group as read, before renaming and filtering
pub struct H5adFrame {
    /// Columns in R's order (groups, then datasets, each by name)
    pub cols: Vec<(String, ColumnData)>,
    /// The index column, if the group has one
    pub idx: Option<ColumnData>,
    /// Name of the index column, `"_index"` for an unnamed one
    pub idx_name: Option<String>,
    /// Columns left out for an unsupported encoding
    pub skipped: Vec<String>,
}

/////////////
// Readers //
/////////////

/// Convert an HDF5 integer to an R integer: out of range, or R's NA sentinel
/// `i32::MIN`, becomes missing
///
/// ### Params
///
/// * `x` - The value
///
/// ### Returns
///
/// The value as `i32`, or `None`.
#[inline]
pub(crate) fn to_r_int<T: TryInto<i32>>(x: T) -> Option<i32> {
    x.try_into().ok().filter(|&v| v != i32::MIN)
}

/// An integer column as `Integer`, or as `BigInt` when any value is not an R
/// integer
///
/// ### Params
///
/// * `v` - The values
///
/// ### Returns
///
/// The column, or `None` when a value does not fit `i64` either: no column
/// type holds it exactly, and a rounded identifier is worse than none.
pub(crate) fn int_column<T: Into<i128> + Copy>(v: Vec<T>) -> Option<ColumnData> {
    let ints: Vec<Option<i32>> = v.iter().map(|&x| to_r_int(x.into())).collect();
    if !ints.contains(&None) {
        return Some(ColumnData::Integer(ints));
    }
    v.into_iter()
        .map(|x| i64::try_from(x.into()).ok().map(Some))
        .collect::<Option<_>>()
        .map(ColumnData::BigInt)
}

/// Read a plain 1-D array
///
/// HDF5 enums with only `FALSE` / `TRUE` members are booleans (anndata writes
/// no other enums).
///
/// ### Params
///
/// * `file` - The open file
/// * `path` - Path of the array
///
/// ### Returns
///
/// The column, or `None` for a dtype or shape R would not turn into a vector.
fn read_dataset(file: &AnnFile, path: &str) -> Result<Option<ColumnData>, ScDataErrors> {
    if file.shape(path)?.len() != 1 {
        return Ok(None);
    }
    match file {
        AnnFile::H5(f) => read_values(&f.dataset(path)?),
        #[cfg(feature = "zarr")]
        AnnFile::Zarr(_) => file.read_zarr_column(path),
    }
}

/// Dispatch an HDF5 dataset or attribute on its dtype, ignoring its shape
///
/// ### Params
///
/// * `ds` - The dataset or attribute
///
/// ### Returns
///
/// The values flattened, or `None` for an unsupported dtype.
fn read_values(ds: &impl Deref<Target = Container>) -> Result<Option<ColumnData>, ScDataErrors> {
    let col = match ds.dtype()?.to_descriptor()? {
        TypeDescriptor::Integer(_) => return Ok(int_column(ds.read_raw::<i64>()?)),
        TypeDescriptor::Unsigned(_) => return Ok(int_column(ds.read_raw::<u64>()?)),
        TypeDescriptor::Float(_) => {
            ColumnData::Double(ds.read_raw::<f64>()?.into_iter().map(Some).collect())
        }
        TypeDescriptor::Boolean => {
            ColumnData::Boolean(ds.read_raw::<bool>()?.into_iter().map(Some).collect())
        }
        TypeDescriptor::Enum(e)
            if e.members
                .iter()
                .all(|m| m.name == "FALSE" || m.name == "TRUE") =>
        {
            ColumnData::Boolean(ds.read_raw::<bool>()?.into_iter().map(Some).collect())
        }
        TypeDescriptor::VarLenUnicode
        | TypeDescriptor::VarLenAscii
        | TypeDescriptor::FixedAscii(_)
        | TypeDescriptor::FixedUnicode(_) => {
            ColumnData::String(read_string_dataset(ds)?.into_iter().map(Some).collect())
        }
        _ => return Ok(None),
    };
    Ok(Some(col))
}

/// Names of the members of the group at `path` of one kind, in name order
///
/// ### Params
///
/// * `file` - The open file
/// * `path` - Path of the group
/// * `kind` - Keep members of this kind
///
/// ### Returns
///
/// The member names.
fn members_of_kind(
    file: &AnnFile,
    path: &str,
    kind: NodeKind,
) -> Result<Vec<String>, ScDataErrors> {
    Ok(file
        .members(path)?
        .into_iter()
        .filter(|(_, k)| *k == kind)
        .map(|(n, _)| n)
        .collect())
}

/// Read one dataframe column: a plain array, a categorical group
/// (`categories` + `codes`, negative code is NA) or a nullable group
/// (`values` + optional `mask`)
///
/// ### Params
///
/// * `file` - The open file
/// * `path` - Path of the column
///
/// ### Returns
///
/// The column, or `None` for an unsupported encoding.
fn read_column(file: &AnnFile, path: &str) -> Result<Option<ColumnData>, ScDataErrors> {
    match file.node(path) {
        Some(NodeKind::Array) => read_dataset(file, path),
        Some(NodeKind::Group) => {
            let subs = members_of_kind(file, path, NodeKind::Array)?;
            let has = |s: &str| subs.iter().any(|x| x == s);
            let sub = |s: &str| format!("{path}/{s}");

            if has("categories") && has("codes") {
                let Some(categories) =
                    read_dataset(file, &sub("categories"))?.and_then(ColumnData::into_levels)
                else {
                    return Ok(None);
                };
                let Some(ColumnData::Integer(codes)) = read_dataset(file, &sub("codes"))? else {
                    return Ok(None);
                };
                let codes = codes.into_iter().map(|c| c.unwrap_or(-1)).collect();
                return Ok(Some(ColumnData::Categorical { codes, categories }));
            }

            if has("values") {
                let Some(mut values) = read_dataset(file, &sub("values"))? else {
                    return Ok(None);
                };
                if has("mask") {
                    let Some(ColumnData::Boolean(mask)) = read_dataset(file, &sub("mask"))? else {
                        return Ok(None);
                    };
                    values.apply_mask(&mask);
                }
                return Ok(Some(values));
            }

            Ok(None)
        }
        None => Ok(None),
    }
}

/// Where the index and the columns of a dataframe group are, as
/// `(name, path)` pairs
pub(crate) struct FrameChildren {
    /// The index, if the group has one
    pub index: Option<(String, String)>,
    /// The columns
    pub cols: Vec<(String, String)>,
}

/// Locate the index and columns of an anndata dataframe group
///
/// Up to encoding 0.2.0 the children carry the column names, and the index is
/// the one named by the `_index` attribute, else an `_index` array. Encoding
/// 0.3.0 keeps the names in a list and calls the children `column_{i}`.
///
/// ### Params
///
/// * `file` - The open h5ad file or Zarr store
/// * `group` - Path of the dataframe group
///
/// ### Returns
///
/// The [`FrameChildren`], or an error for a legacy compound table.
pub(crate) fn frame_children(file: &AnnFile, group: &str) -> Result<FrameChildren, ScDataErrors> {
    if file.node(group) == Some(NodeKind::Array) {
        return Err(ScDataErrors::UnsupportedH5adFormat(format!(
            "/{group} is a compound table (legacy h5ad); re-save the file with anndata: \
             anndata.read_h5ad(old).write_h5ad(new)"
        )));
    }
    let col = |name: &str| format!("{group}/{name}");

    if file.attr_str(group, "encoding-version")?.as_deref() == Some("0.3.0") {
        let (names, idx_pos) = file.indexed_frame_names(group)?;
        let mut cols: Vec<(String, String)> = names
            .into_iter()
            .enumerate()
            .map(|(i, name)| (name, col(&format!("column_{i}"))))
            .collect();
        let index = idx_pos.filter(|&i| i < cols.len()).map(|i| {
            let (name, path) = cols.remove(i);
            let name = if name.is_empty() {
                "_index".to_string()
            } else {
                name
            };
            (name, path)
        });
        return Ok(FrameChildren { index, cols });
    }

    let index = match file.attr_str(group, "_index")? {
        Some(name) => {
            let path = col(&name);
            Some((name, path))
        }
        None => (file.node(&col("_index")) == Some(NodeKind::Array))
            .then(|| ("_index".to_string(), col("_index"))),
    };
    let mut names = members_of_kind(file, group, NodeKind::Group)?;
    names.extend(members_of_kind(file, group, NodeKind::Array)?);
    names.retain(|n| {
        n != "_index" && n != "__categories" && index.as_ref().is_none_or(|(i, _)| n != i)
    });
    let cols = names.into_iter().map(|n| (n.clone(), col(&n))).collect();
    Ok(FrameChildren { index, cols })
}

/// Read an anndata dataframe group
///
/// The index and columns are found by [`frame_children`]. Old-style
/// categoricals (integer codes in an array, levels under
/// `__categories/<name>`) are resolved.
///
/// ### Params
///
/// * `file` - The open h5ad file or Zarr store
/// * `group` - Path of the dataframe group
///
/// ### Returns
///
/// The [`H5adFrame`].
pub(crate) fn read_frame(file: &AnnFile, group: &str) -> Result<H5adFrame, ScDataErrors> {
    let col = |name: &str| format!("{group}/{name}");
    let children = frame_children(file, group)?;
    let (idx_name, idx) = match children.index {
        Some((name, path)) => (Some(name), read_column(file, &path)?),
        None => (None, None),
    };

    let old_cats: Vec<String> = if file.node(&col("__categories")) == Some(NodeKind::Group) {
        members_of_kind(file, &col("__categories"), NodeKind::Array)?
    } else {
        Vec::new()
    };

    let mut cols = Vec::with_capacity(children.cols.len());
    let mut skipped = Vec::new();
    for (name, path) in children.cols {
        let Some(mut c) = read_column(file, &path)? else {
            skipped.push(name);
            continue;
        };
        if old_cats.contains(&name)
            && let ColumnData::Integer(codes) = &c
        {
            let categories = read_dataset(file, &col(&format!("__categories/{name}")))?
                .and_then(ColumnData::into_levels);
            if let Some(categories) = categories {
                c = ColumnData::Categorical {
                    codes: codes.iter().map(|c| c.unwrap_or(-1)).collect(),
                    categories,
                };
            }
        }
        cols.push((name, c));
    }

    Ok(H5adFrame {
        cols,
        idx,
        idx_name,
        skipped,
    })
}

/////////////
// Exports //
/////////////

/// Read an anndata dataframe group (`obs`, `var` or any other) into memory
///
/// ### Params
///
/// * `h5_path` - The h5ad file or Zarr store
/// * `group` - Path of the dataframe group
///
/// ### Returns
///
/// The decoded [`H5adFrame`].
pub fn read_h5ad_frame<P: AsRef<Path>>(h5_path: P, group: &str) -> Result<H5adFrame, ScDataErrors> {
    read_frame(&AnnFile::open(h5_path)?, group)
}

/// Read one column of a dataframe group as strings, e.g. the gene names
///
/// ### Params
///
/// * `h5_path` - The h5ad file or Zarr store
/// * `group` - Path of the dataframe group
/// * `column` - Column name; `"_index"` is the index whatever it is called
///
/// ### Returns
///
/// The values, or an error if the column is missing or has missing values.
pub fn read_h5ad_frame_strings<P: AsRef<Path>>(
    h5_path: P,
    group: &str,
    column: &str,
) -> Result<Vec<String>, ScDataErrors> {
    let frame = read_h5ad_frame(h5_path, group)?;
    let found = if column == "_index" || frame.idx_name.as_deref() == Some(column) {
        frame.idx
    } else {
        frame
            .cols
            .into_iter()
            .find(|(name, _)| name == column)
            .map(|(_, c)| c)
    };
    let values = match found {
        None => {
            return Err(ScDataErrors::InvalidArgument(format!(
                "column '{column}' not found in {group}"
            )));
        }
        Some(ColumnData::String(v)) => v.into_iter().collect(),
        Some(ColumnData::Categorical { codes, categories }) => codes
            .into_iter()
            .map(|c| {
                usize::try_from(c)
                    .ok()
                    .and_then(|c| categories.get(c))
                    .cloned()
            })
            .collect(),
        Some(other) => other.into_levels(),
    };
    values.ok_or_else(|| {
        ScDataErrors::InvalidArgument(format!("{group} column '{column}' has missing values"))
    })
}

/// Read one 1-D dataset or encoded column (categorical, nullable) at any path
///
/// The R package uses it in place of rhdf5; there is no caller in the
/// workspace.
///
/// Scalars are read from HDF5 only.
///
/// ### Params
///
/// * `h5_path` - The h5ad file or Zarr store
/// * `path` - Path of the dataset or column group
///
/// ### Returns
///
/// The column, or `None` for an unsupported dtype, shape or encoding.
pub fn read_h5_column<P: AsRef<Path>>(
    h5_path: P,
    path: &str,
) -> Result<Option<ColumnData>, ScDataErrors> {
    let file = AnnFile::open(h5_path)?;
    let path = path.trim_start_matches('/');
    if let Some(f) = file.h5()
        && file.node(path) == Some(NodeKind::Array)
    {
        let ds = f.dataset(path)?;
        if ds.ndim() == 0 {
            return read_values(&ds);
        }
    }
    read_column(&file, path)
}

/// One member of an HDF5 group
///
/// Part of the API the R package uses in place of rhdf5.
#[derive(Clone, Debug)]
pub struct H5Member {
    /// Member name
    pub name: String,
    /// Group (`true`) or dataset (`false`)
    pub is_group: bool,
    /// Dataset shape; empty for groups and scalars
    pub shape: Vec<usize>,
}

/// List the groups and datasets directly inside a group
///
/// The R package uses it in place of rhdf5; there is no caller in the
/// workspace.
///
/// ### Params
///
/// * `h5_path` - The HDF5 file
/// * `group` - Path of the group; `"/"` for the root
///
/// ### Returns
///
/// The members in HDF5 name order. Other link types are left out.
pub fn list_h5_group<P: AsRef<Path>>(
    h5_path: P,
    group: &str,
) -> Result<Vec<H5Member>, ScDataErrors> {
    let file = File::open(h5_path)?;
    let g = file.group(group)?;
    let mut out = Vec::new();
    for name in g.member_names_by(IndexType::Name, IterationOrder::Increasing)? {
        match g.loc_type_by_name(&name)? {
            LocationType::Group => out.push(H5Member {
                name,
                is_group: true,
                shape: Vec::new(),
            }),
            LocationType::Dataset => {
                let shape = g.dataset(&name)?.shape();
                out.push(H5Member {
                    name,
                    is_group: false,
                    shape,
                });
            }
            _ => {}
        }
    }
    Ok(out)
}

/// Read every attribute of a group or dataset
///
/// The R package uses it in place of rhdf5; there is no caller in the
/// workspace.
///
/// Scalar attributes come back as length-one columns. Attributes of an
/// unsupported dtype are left out.
///
/// ### Params
///
/// * `h5_path` - The HDF5 file
/// * `path` - Path of the group or dataset; `"/"` for the root
///
/// ### Returns
///
/// `(name, values)` pairs in HDF5 name order.
pub fn read_h5_attrs<P: AsRef<Path>>(
    h5_path: P,
    path: &str,
) -> Result<Vec<(String, ColumnData)>, ScDataErrors> {
    let file = File::open(h5_path)?;
    let trimmed = path.trim_start_matches('/');
    let loc: Location = if trimmed.is_empty() {
        file.group("/")?.deref().clone()
    } else {
        match file.loc_type_by_name(trimmed)? {
            LocationType::Dataset => file.dataset(trimmed)?.deref().deref().clone(),
            _ => file.group(trimmed)?.deref().clone(),
        }
    };
    let mut out = Vec::new();
    for name in loc.attr_names()? {
        if let Some(col) = read_values(&loc.attr(&name)?)? {
            out.push((name, col));
        }
    }
    Ok(out)
}

/// Read a 2-D numeric dataset as `f64`
///
/// The R package uses it in place of rhdf5; there is no caller in the
/// workspace.
///
/// ### Params
///
/// * `h5_path` - The HDF5 file
/// * `path` - Path of the dataset
///
/// ### Returns
///
/// The values in row-major order with the number of rows and columns.
pub fn read_h5_matrix<P: AsRef<Path>>(
    h5_path: P,
    path: &str,
) -> Result<(Vec<f64>, usize, usize), ScDataErrors> {
    let file = File::open(h5_path)?;
    let ds = file.dataset(path.trim_start_matches('/'))?;
    let shape = ds.shape();
    if shape.len() != 2 {
        return Err(ScDataErrors::InvalidArgument(format!(
            "{path} has {} dimensions, expected 2",
            shape.len()
        )));
    }
    Ok((ds.read_raw::<f64>()?, shape[0], shape[1]))
}

////////////
// Writer //
////////////

/// The `X` matrix for [`write_h5ad_plain`]
///
/// Part of the API the R package uses in place of rhdf5.
pub enum PlainX<'a> {
    /// Cell-major sparse: `indptr` over cells, `indices` are genes
    Csr {
        /// Non-zero values
        data: &'a [f64],
        /// 0-based minor indices
        indices: &'a [i32],
        /// 0-based major offsets
        indptr: &'a [i32],
    },
    /// Gene-major sparse: `indptr` over genes, `indices` are cells
    Csc {
        /// Non-zero values
        data: &'a [f64],
        /// 0-based minor indices
        indices: &'a [i32],
        /// 0-based major offsets
        indptr: &'a [i32],
    },
    /// Dense, cells x genes in row-major order
    Dense(&'a [f64]),
}

/// Write one dataframe column as a plain dataset, or a categorical group
///
/// ### Params
///
/// * `g` - The dataframe group
/// * `name` - Column name
/// * `col` - The values
///
/// ### Returns
///
/// `Ok(())`, or an error for a string that is not valid UTF-8 or a missing
/// value in a logical or 64-bit integer column.
fn write_column(g: &Group, name: &str, col: &ColumnData) -> Result<(), ScDataErrors> {
    let strings = |v: &[Option<String>]| -> Result<Vec<VarLenUnicode>, ScDataErrors> {
        v.iter()
            .map(|s| {
                VarLenUnicode::from_str(s.as_deref().unwrap_or("NA"))
                    .map_err(|e| ScDataErrors::InvalidArgument(format!("{name}: {e}")))
            })
            .collect()
    };
    match col {
        ColumnData::Integer(v) => {
            let v: Vec<i32> = v.iter().map(|x| x.unwrap_or(i32::MIN)).collect();
            g.new_dataset_builder().with_data(&v).create(name)?;
        }
        ColumnData::BigInt(v) => {
            let v: Vec<i64> = v.iter().copied().collect::<Option<_>>().ok_or_else(|| {
                ScDataErrors::InvalidArgument(format!(
                    "{name}: missing values in a 64-bit integer column are not supported"
                ))
            })?;
            g.new_dataset_builder().with_data(&v).create(name)?;
        }
        ColumnData::Double(v) => {
            let v: Vec<f64> = v.iter().map(|x| x.unwrap_or(f64::NAN)).collect();
            g.new_dataset_builder().with_data(&v).create(name)?;
        }
        ColumnData::Boolean(v) => {
            let v = v
                .iter()
                .map(|x| {
                    x.ok_or_else(|| {
                        ScDataErrors::InvalidArgument(format!(
                            "{name}: missing values in a logical column are not supported"
                        ))
                    })
                })
                .collect::<Result<Vec<bool>, _>>()?;
            g.new_dataset_builder().with_data(&v).create(name)?;
        }
        ColumnData::String(v) => {
            g.new_dataset_builder()
                .with_data(&strings(v)?)
                .create(name)?;
        }
        ColumnData::Categorical { codes, categories } => {
            let cg = g.create_group(name)?;
            let cats: Vec<Option<String>> = categories.iter().cloned().map(Some).collect();
            cg.new_dataset_builder()
                .with_data(&strings(&cats)?)
                .create("categories")?;
            cg.new_dataset_builder().with_data(codes).create("codes")?;
        }
    }
    Ok(())
}

/// Write a minimal h5ad file: `X` plus `obs` / `var` as plain datasets
///
/// The R package uses it in place of rhdf5; there is no caller in the
/// workspace.
///
/// No anndata encoding attributes are written; this is the bare layout older
/// tools produce, used for test fixtures. The first column of `obs` and `var`
/// becomes `_index`.
///
/// ### Params
///
/// * `h5_path` - Output file, overwritten
/// * `x` - The count matrix
/// * `n_obs` - Number of cells
/// * `n_var` - Number of genes
/// * `obs` - Cell columns, identifier first
/// * `var` - Gene columns, identifier first
///
/// ### Returns
///
/// `Ok(())`, or an error for a column whose length does not match.
pub fn write_h5ad_plain<P: AsRef<Path>>(
    h5_path: P,
    x: PlainX,
    n_obs: usize,
    n_var: usize,
    obs: &[(String, ColumnData)],
    var: &[(String, ColumnData)],
) -> Result<(), ScDataErrors> {
    let file = File::create(h5_path)?;

    match x {
        PlainX::Csr {
            data,
            indices,
            indptr,
        }
        | PlainX::Csc {
            data,
            indices,
            indptr,
        } => {
            let g = file.create_group("X")?;
            g.new_dataset_builder().with_data(data).create("data")?;
            g.new_dataset_builder()
                .with_data(indices)
                .create("indices")?;
            g.new_dataset_builder().with_data(indptr).create("indptr")?;
        }
        PlainX::Dense(data) => {
            let view = ArrayView2::from_shape((n_obs, n_var), data)
                .map_err(|e| ScDataErrors::InvalidArgument(format!("X: {e}")))?;
            file.new_dataset_builder().with_data(&view).create("X")?;
        }
    }

    for (group, cols, n) in [("obs", obs, n_obs), ("var", var, n_var)] {
        let g = file.create_group(group)?;
        for (i, (name, col)) in cols.iter().enumerate() {
            if col.len() != n {
                return Err(ScDataErrors::InvalidArgument(format!(
                    "{group}/{name} has {} rows, expected {n}",
                    col.len()
                )));
            }
            write_column(&g, if i == 0 { "_index" } else { name }, col)?;
        }
    }
    Ok(())
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h5::scan::get_h5ad_dimensions;
    use tempfile::NamedTempFile;

    /// Dataframe 0.3.0 frames with indexed column keys read back names and
    /// values.
    #[test]
    fn test_read_frame_indexed_keys_dataframe_0_3_0() {
        let file = NamedTempFile::with_suffix(".h5ad")
            .unwrap()
            .into_temp_path();
        let strings =
            |xs: &[&str]| -> Vec<VarLenUnicode> { xs.iter().map(|x| x.parse().unwrap()).collect() };
        {
            let f = File::create(&file).unwrap();
            f.new_dataset_builder()
                .with_data(&ndarray::Array2::<f32>::zeros((3, 2)))
                .create("X")
                .unwrap();
            for (group, n) in [("obs", 3), ("var", 2)] {
                let g = f.create_group(group).unwrap();
                for (attr, value) in [
                    ("encoding-type", "dataframe"),
                    ("encoding-version", "0.3.0"),
                ] {
                    g.new_attr::<VarLenUnicode>()
                        .create(attr)
                        .unwrap()
                        .write_scalar(&value.parse::<VarLenUnicode>().unwrap())
                        .unwrap();
                }
                g.new_attr::<i64>()
                    .create("df:index")
                    .unwrap()
                    .write_scalar(&0)
                    .unwrap();
                // unnamed index first, then a column whose name no HDF5 child
                // could have
                g.new_dataset_builder()
                    .with_data(&strings(&["", "a/b"]))
                    .create("columns")
                    .unwrap();
                g.new_dataset_builder()
                    .with_data(&strings(&["r1", "r2", "r3"][..n]))
                    .create("column_0")
                    .unwrap();
                g.new_dataset_builder()
                    .with_data(&[7i32, 8, 9][..n])
                    .create("column_1")
                    .unwrap();
            }
        }
        let dims = get_h5ad_dimensions(&file).unwrap();
        assert_eq!((dims.n_obs, dims.n_var), (3, 2));
        let frame = read_h5ad_frame(&file, "var").unwrap();
        assert_eq!(
            frame.idx,
            Some(ColumnData::String(vec![
                Some("r1".into()),
                Some("r2".into())
            ]))
        );
        assert_eq!(
            frame.cols,
            [(
                "a/b".to_string(),
                ColumnData::Integer(vec![Some(7), Some(8)])
            )]
        );
    }
}
