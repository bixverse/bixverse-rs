//! Cheap scans of an h5ad file or Zarr store ahead of ingestion: the obs / var
//! lengths, how `X` is stored, and which slot holds raw counts. Ports of the rhdf5 helpers
//! of the R package (`get_h5ad_dimensions()`, `detect_raw_count_slot()`), so
//! a front end without its own HDF5 binding can prescan through the crate.
//! Nothing here reads more than a sample of the counts.

use std::path::Path;

use crate::h5::ann_store::{AnnFile, NodeKind};
use crate::h5::h5ad::{H5ADFormat, RawDataSlot};
use crate::h5::h5ad_frame::frame_children;
use crate::prelude::*;

////////////////
// Structures //
////////////////

/// Shape and storage layout of an h5ad file
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct H5adDimensions {
    /// Rows of the obs dataframe
    pub n_obs: usize,
    /// Rows of the var dataframe
    pub n_var: usize,
    /// How `X` is stored
    pub format: H5ADFormat,
}

/////////////
// Helpers //
/////////////

/// Length of the 1-D array at `path`.
///
/// ### Params
///
/// * `file` - The open file
/// * `path` - Path of the array
///
/// ### Returns
///
/// The first dimension, 0 for a scalar.
fn len_of(file: &AnnFile, path: &str) -> Result<usize, ScDataErrors> {
    Ok(file.shape(path)?.first().copied().unwrap_or(0))
}

/// Number of rows of an anndata dataframe group
///
/// Mirrors `.h5ad_frame_length()` in R: the length of the index (a plain array,
/// or a group holding `codes` or `values`), else of the first plain array in
/// the group.
///
/// ### Params
///
/// * `file` - The open file
/// * `group` - `"obs"` or `"var"`
///
/// ### Returns
///
/// The number of rows, or [ScDataErrors::UnsupportedH5adFormat] if none can be
/// resolved.
fn frame_length(file: &AnnFile, group: &str) -> Result<usize, ScDataErrors> {
    let unresolved =
        || ScDataErrors::UnsupportedH5adFormat(format!("cannot resolve the length of /{group}"));

    let children = frame_children(file, group)?;
    let is_array = |(_, p): &&(String, String)| file.node(p) == Some(NodeKind::Array);
    let (_, path) = children
        .index
        .as_ref()
        .or_else(|| children.cols.iter().find(is_array))
        .or_else(|| children.cols.first())
        .ok_or_else(unresolved)?;
    let path = path.clone();

    match file.node(&path) {
        Some(NodeKind::Array) => len_of(file, &path),
        Some(NodeKind::Group) => {
            for (name, kind) in file.members(&path)? {
                if kind == NodeKind::Array && (name == "codes" || name == "values") {
                    return len_of(file, &format!("{path}/{name}"));
                }
            }
            Err(unresolved())
        }
        None => Err(unresolved()),
    }
}

/// Read a sample of the values of a count slot
///
/// Mirrors `.read_slot_value_sample()` in R: for a sparse slot (a group with
/// `data`) the first `n_sample` stored values, for a dense one the top left
/// `ceil(sqrt(n_sample))` square.
///
/// ### Params
///
/// * `file` - The open file
/// * `slot` - Which slot to sample
/// * `n_sample` - Maximum number of values to read
///
/// ### Returns
///
/// The sampled values, or `None` if the slot does not exist.
fn sample_slot(
    file: &AnnFile,
    slot: &RawDataSlot,
    n_sample: usize,
) -> Result<Option<Vec<f64>>, ScDataErrors> {
    let path = slot.get_dense_path();
    match file.node(path) {
        Some(NodeKind::Group) => {
            if file.node(slot.get_data()) != Some(NodeKind::Array) {
                return Ok(None);
            }
            let n = len_of(file, slot.get_data())?.min(n_sample);
            Ok(Some(file.array(slot.get_data())?.read::<f64>(0..n)?))
        }
        Some(NodeKind::Array) => {
            let shape = file.shape(path)?;
            if shape.len() != 2 {
                return Ok(None);
            }
            let side = (n_sample as f64).sqrt().ceil().max(1.0) as usize;
            let block = file.read_2d::<f64>(path, 0..shape[0].min(side), 0..shape[1].min(side))?;
            Ok(Some(block.iter().copied().collect()))
        }
        None => Ok(None),
    }
}

///////////////
// Functions //
///////////////

/// Read the dimensions and the storage layout of an h5ad file
///
/// [get_h5ad_slot_dimensions] for `X`. Mirrors `get_h5ad_dimensions()` in R.
///
/// ### Params
///
/// * `h5_path` - Path to the h5ad file or Zarr store
///
/// ### Returns
///
/// The [H5adDimensions], or an error if `X` is missing or its shape fits
/// neither ordering.
pub fn get_h5ad_dimensions<P: AsRef<Path>>(h5_path: P) -> Result<H5adDimensions, ScDataErrors> {
    get_h5ad_slot_dimensions(h5_path, &RawDataSlot::DataX)
}

/// Read the dimensions and the storage layout of one count slot
///
/// The layout is the slot's own, and `n_var` comes from its own gene frame:
/// `raw.X` has `raw/var`, and a layer may be CSC under a CSR `X`. A sparse
/// slot takes its layout from the `encoding-type` attribute, falling back to
/// comparing the `indptr` length against the gene count. A dense slot is
/// `DENSE_COL` when its on-disk shape is `(n_var, n_obs)` and `DENSE_ROW`
/// otherwise, ties included, the AnnData convention.
///
/// ### Params
///
/// * `h5_path` - Path to the h5ad file or Zarr store
/// * `slot` - Which count slot
///
/// ### Returns
///
/// The [H5adDimensions], or an error if the slot is missing or its shape fits
/// neither ordering.
pub fn get_h5ad_slot_dimensions<P: AsRef<Path>>(
    h5_path: P,
    slot: &RawDataSlot,
) -> Result<H5adDimensions, ScDataErrors> {
    let file = AnnFile::open(h5_path)?;
    let n_obs = frame_length(&file, "obs")?;
    let n_var = frame_length(&file, slot.get_var_group())?;
    let path = slot.get_dense_path();

    let format = match file.node(path) {
        Some(NodeKind::Group) => {
            let indptr = slot.get_indptr();
            if file.node(indptr) != Some(NodeKind::Array) {
                return Err(ScDataErrors::UnsupportedH5adFormat(format!(
                    "/{path} is a group but contains no indptr dataset"
                )));
            }
            match file.attr_str(path, "encoding-type")?.as_deref() {
                Some("csr_matrix") => H5ADFormat::Csr,
                Some("csc_matrix") => H5ADFormat::Csc,
                _ if len_of(&file, indptr)? == n_var + 1 => H5ADFormat::Csc,
                _ => H5ADFormat::Csr,
            }
        }
        Some(NodeKind::Array) => {
            let shape = file.shape(path)?;
            match shape.as_slice() {
                [r, c] if *r == n_obs && *c == n_var => H5ADFormat::DenseRow,
                [r, c] if *r == n_var && *c == n_obs => H5ADFormat::DenseCol,
                [r, c] => {
                    return Err(ScDataErrors::UnsupportedH5adFormat(format!(
                        "/{path} dense dims ({r} x {c}) match neither obs/var ({n_obs} / {n_var}) ordering"
                    )));
                }
                other => {
                    return Err(ScDataErrors::UnsupportedH5adFormat(format!(
                        "unexpected /{path} rank: {}",
                        other.len()
                    )));
                }
            }
        }
        None => {
            return Err(ScDataErrors::UnsupportedH5adFormat(format!(
                "could not locate /{path} in the h5ad file"
            )));
        }
    };

    Ok(H5adDimensions {
        n_obs,
        n_var,
        format,
    })
}

/// Detect which slot of an h5ad file holds raw integer counts
///
/// Mirrors `detect_raw_count_slot()` in R: samples each candidate in turn and
/// returns the first whose non-zero values are whole numbers at a rate of at
/// least `threshold`. A missing slot, or one sampled to all zeros, is
/// skipped.
///
/// ### Params
///
/// * `h5_path` - Path to the h5ad file or Zarr store
/// * `candidates` - Slots to test, in priority order
/// * `n_sample` - Values to sample per slot
/// * `threshold` - Minimum fraction of whole numbers among the non-zeros
///
/// ### Returns
///
/// The first qualifying slot, or `None`. An error when `layers/counts` is a
/// candidate and the layers are stored by number (anndata's `compat="0.14"`),
/// as passing over them could hand back a processed `X`.
pub fn detect_raw_count_slot<P: AsRef<Path>>(
    h5_path: P,
    candidates: &[RawDataSlot],
    n_sample: usize,
    threshold: f64,
) -> Result<Option<RawDataSlot>, ScDataErrors> {
    let file = AnnFile::open(h5_path)?;
    if candidates
        .iter()
        .any(|s| matches!(s, RawDataSlot::LayerCounts))
        && file.node("layers/item_0").is_some()
    {
        return Err(ScDataErrors::UnsupportedH5adFormat(
            "the layers are stored by number (anndata compat=\"0.14\"), so a counts layer cannot \
             be found; re-save without compat, or name the slot if the counts are in X or raw.X"
                .into(),
        ));
    }
    for slot in candidates {
        let Some(values) = sample_slot(&file, slot, n_sample)? else {
            continue;
        };
        let nz: Vec<f64> = values.into_iter().filter(|&v| v != 0.0).collect();
        if nz.is_empty() {
            continue;
        }
        let whole = nz.iter().filter(|v| v.fract() == 0.0).count();
        if whole as f64 / nz.len() as f64 >= threshold {
            return Ok(Some(*slot));
        }
    }
    Ok(None)
}

/// Read a 1-D string array of an h5ad file or Zarr store
///
/// ### Params
///
/// * `h5_path` - Path to the h5ad file or Zarr store
/// * `dataset` - Path of the dataset inside it, e.g. `"var/_index"`
///
/// ### Returns
///
/// The strings.
pub fn read_h5_strings<P: AsRef<Path>>(
    h5_path: P,
    dataset: &str,
) -> Result<Vec<String>, ScDataErrors> {
    AnnFile::open(h5_path)?.read_strings(dataset)
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use hdf5::File;
    use hdf5::types::VarLenUnicode;
    use tempfile::NamedTempFile;

    /// Variable-length UTF-8 strings for a dataset.
    ///
    /// ### Params
    ///
    /// * `xs` - The strings
    ///
    /// ### Returns
    ///
    /// The HDF5 strings.
    fn strings(xs: &[&str]) -> Vec<VarLenUnicode> {
        xs.iter().map(|x| x.parse().unwrap()).collect()
    }

    /// A raw slot reports its own gene number and layout, not those of `X`.
    #[test]
    fn test_h5ad_slot_dimensions_take_the_slot_layout_and_genes() {
        let file = NamedTempFile::with_suffix(".h5ad")
            .unwrap()
            .into_temp_path();
        write_h5ad(&file, |f| {
            f.new_dataset_builder()
                .with_data(&ndarray::Array2::<f32>::zeros((3, 2)))
                .create("X")
                .unwrap();
            let raw = f.create_group("raw").unwrap();
            let var = raw.create_group("var").unwrap();
            var.new_dataset_builder()
                .with_data(&strings(&["g1", "g2", "g3", "g4"]))
                .create("_index")
                .unwrap();
            let x = raw.create_group("X").unwrap();
            x.new_dataset_builder()
                .with_data(&[0i32, 0, 0, 0, 0])
                .create("indptr")
                .unwrap();
        });
        let dims = get_h5ad_slot_dimensions(&file, &RawDataSlot::RawX).unwrap();
        // CSC by the indptr length: 4 genes + 1
        assert_eq!((dims.n_var, dims.format), (4, H5ADFormat::Csc));
        assert_eq!(get_h5ad_dimensions(&file).unwrap().n_var, 2);
    }

    /// An h5ad with a 3 x 2 obs / var, `X` as given by `write_x`.
    ///
    /// ### Params
    ///
    /// * `path` - Output file
    /// * `write_x` - Writes the `X` group or dataset into the file
    fn write_h5ad(path: &Path, write_x: impl Fn(&File)) {
        let f = File::create(path).unwrap();
        for (grp, ids) in [("obs", vec!["c1", "c2", "c3"]), ("var", vec!["g1", "g2"])] {
            let g = f.create_group(grp).unwrap();
            g.new_dataset_builder()
                .with_data(&strings(&ids))
                .create("_index")
                .unwrap();
            let idx: VarLenUnicode = "_index".parse().unwrap();
            g.new_attr::<VarLenUnicode>()
                .create("_index")
                .unwrap()
                .write_scalar(&idx)
                .unwrap();
        }
        write_x(&f);
    }

    #[test]
    fn test_h5ad_dimensions_sparse_dense_and_raw_slot() {
        let csr = NamedTempFile::with_suffix(".h5ad")
            .unwrap()
            .into_temp_path();
        write_h5ad(&csr, |f| {
            let x = f.create_group("X").unwrap();
            x.new_dataset_builder()
                .with_data(&[1f32, 2.0, 3.0])
                .create("data")
                .unwrap();
            x.new_dataset_builder()
                .with_data(&[0i32, 1, 0])
                .create("indices")
                .unwrap();
            x.new_dataset_builder()
                .with_data(&[0i32, 1, 2, 3])
                .create("indptr")
                .unwrap();
        });
        let dims = get_h5ad_dimensions(&csr).unwrap();
        assert_eq!((dims.n_obs, dims.n_var), (3, 2));
        // no encoding attribute, indptr is n_obs + 1 long
        assert_eq!(dims.format, H5ADFormat::Csr);
        let slots = [
            RawDataSlot::LayerCounts,
            RawDataSlot::RawX,
            RawDataSlot::DataX,
        ];
        let found = detect_raw_count_slot(&csr, &slots, 10, 0.99).unwrap();
        assert!(matches!(found, Some(RawDataSlot::DataX)));

        let dense = NamedTempFile::with_suffix(".h5ad")
            .unwrap()
            .into_temp_path();
        write_h5ad(&dense, |f| {
            f.new_dataset_builder()
                .with_data(&ndarray::arr2(&[[0.5f32, 1.0], [2.0, 0.0], [1.5, 3.0]]))
                .create("X")
                .unwrap();
        });
        let dims = get_h5ad_dimensions(&dense).unwrap();
        assert_eq!(dims.format, H5ADFormat::DenseRow);
        // two of four non-zeros are fractional
        assert!(
            detect_raw_count_slot(&dense, &slots, 10, 0.99)
                .unwrap()
                .is_none()
        );
        assert_eq!(read_h5_strings(&dense, "var/_index").unwrap(), ["g1", "g2"]);
    }

    /// Layer slots error if the layer names are unreadable; `X` is still found.
    #[test]
    fn test_detect_refuses_layers_without_readable_names() {
        let file = NamedTempFile::with_suffix(".h5ad")
            .unwrap()
            .into_temp_path();
        write_h5ad(&file, |f| {
            for path in ["X", "layers/item_0"] {
                f.new_dataset_builder()
                    .with_data(&ndarray::Array2::<f32>::ones((3, 2)))
                    .create(path)
                    .unwrap();
            }
        });
        let detect = |slots: &[RawDataSlot]| detect_raw_count_slot(&file, slots, 10, 0.99);
        let err = detect(&[RawDataSlot::LayerCounts, RawDataSlot::DataX]).err();
        assert!(matches!(err, Some(ScDataErrors::UnsupportedH5adFormat(_))));
        let found = detect(&[RawDataSlot::DataX]).unwrap();
        assert!(matches!(found, Some(RawDataSlot::DataX)));
    }
}
