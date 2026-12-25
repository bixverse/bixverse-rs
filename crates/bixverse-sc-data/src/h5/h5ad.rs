//! Contains the h5ad-related parts to do read in data from h5ad files and
//! transform them into the binarised files for usage in bixverse-rs.

use hdf5::Result;
use ndarray::Array2;
use num_traits::Float;
use rayon::prelude::*;
use serde::{Deserialize, Deserializer, de::Error as _};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use thousands::Separable;

use crate::h5::ann_store::{AnnFile, NodeKind};
use crate::h5::filters::{check_h5_filters, check_h5ad_filters};
use crate::h5::scan::get_h5ad_slot_dimensions;
use crate::h5::{H5_GENE_CHUNK, H5_SCAN_CHUNK, H5_SLICE_SIZE};
use crate::prelude::*;
use crate::store::chunk::{dense_index_map, remap};
use crate::store::plan_nnz_ranges;
use crate::store::writer::{
    compress_cell_row, write_cell_chunks_built, write_cell_rows, write_cell_rows_flat,
};
use crate::store::{quality::CellOnFileQuality, writer::CellGeneSparseWriter};

////////////
// Consts //
////////////

/// Number of data entries to check
const N_CHECK: usize = 100;

/////////////////
// h5ad format //
/////////////////

/// The format in which the H5AD counts were stored (because the field is
/// insane and stores them in so many ways...)
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum H5ADFormat {
    /// CSR type format.
    Csr,
    /// CSC type format
    Csc,
    /// Dense (row major)
    DenseRow,
    /// Dense (col major)
    DenseCol,
}

/// Parse the h5ad save format
///
/// ### Param
///
/// * `s` - The string to parse
///
/// ### Returns
///
/// The [H5ADFormat]
///
/// ### Params
///
/// * `s` - `"csr"`, `"csc"`, `"dense_row"` or `"dense_col"`, any case
pub fn parse_h5ad_format(s: &str) -> Option<H5ADFormat> {
    match s.to_lowercase().as_str() {
        "csr" => Some(H5ADFormat::Csr),
        "csc" => Some(H5ADFormat::Csc),
        "dense_row" => Some(H5ADFormat::DenseRow),
        "dense_col" => Some(H5ADFormat::DenseCol),
        _ => None,
    }
}

impl H5ADFormat {
    /// The name [parse_h5ad_format] maps back to this format
    ///
    /// ### Returns
    ///
    /// `"CSR"`, `"CSC"`, `"DENSE_ROW"` or `"DENSE_COL"`, as the R side
    /// spells it.
    pub fn as_str(&self) -> &'static str {
        match self {
            H5ADFormat::Csr => "CSR",
            H5ADFormat::Csc => "CSC",
            H5ADFormat::DenseRow => "DENSE_ROW",
            H5ADFormat::DenseCol => "DENSE_COL",
        }
    }
}

/// Deserialise an [H5ADFormat] through [parse_h5ad_format]
///
/// ### Params
///
/// * `d` - The deserialiser, holding a string
///
/// ### Returns
///
/// The format, or an error naming the unrecognised value.
pub fn de_h5ad_format<'de, D: Deserializer<'de>>(d: D) -> Result<H5ADFormat, D::Error> {
    let s = String::deserialize(d)?;
    parse_h5ad_format(&s).ok_or_else(|| {
        D::Error::custom(format!(
            "cs_type must be one of 'csr', 'csc', 'dense_row' or 'dense_col', got '{s}'"
        ))
    })
}

///////////////////
// Raw data slot //
///////////////////

/// Enum describing in which of the slots the raw counts are stored
#[derive(Clone, Debug, Default, Copy)]
pub enum RawDataSlot {
    /// Default assumption that raw counts are stored `ad.X`
    #[default]
    DataX,
    /// Alternative assumption that raw counts are stored in `ad.raw.X`
    RawX,
    /// Alternative assumption that raw counts are stored in `ad.layers.counts`
    LayerCounts,
}

impl RawDataSlot {
    /// Returns the indptr path
    ///
    /// ### Returns
    ///
    /// `indptr` path from the h5ad file
    #[inline]
    pub fn get_indptr(&self) -> &str {
        match self {
            RawDataSlot::DataX => "X/indptr",
            RawDataSlot::RawX => "raw/X/indptr",
            RawDataSlot::LayerCounts => "layers/counts/indptr",
        }
    }

    /// Returns the indices path
    ///
    /// ### Returns
    ///
    /// `indices` path from the h5ad file
    #[inline]
    pub fn get_indices(&self) -> &str {
        match self {
            RawDataSlot::DataX => "X/indices",
            RawDataSlot::RawX => "raw/X/indices",
            RawDataSlot::LayerCounts => "layers/counts/indices",
        }
    }

    /// Returns the data path
    ///
    /// ### Returns
    ///
    /// `data` path from the h5ad file
    #[inline]
    pub fn get_data(&self) -> &str {
        match self {
            RawDataSlot::DataX => "X/data",
            RawDataSlot::RawX => "raw/X/data",
            RawDataSlot::LayerCounts => "layers/counts/data",
        }
    }

    /// Returns the dataframe group naming the slot's genes
    ///
    /// ### Returns
    ///
    /// `"raw/var"` for `raw.X`, which keeps its own genes, else `"var"`
    #[inline]
    pub fn get_var_group(&self) -> &str {
        match self {
            RawDataSlot::RawX => "raw/var",
            RawDataSlot::DataX | RawDataSlot::LayerCounts => "var",
        }
    }

    /// Get the dense path
    ///
    /// ### Returns
    ///
    /// The path to the dense array
    #[inline]
    pub fn get_dense_path(&self) -> &str {
        match self {
            RawDataSlot::DataX => "X",
            RawDataSlot::RawX => "raw/X",
            RawDataSlot::LayerCounts => "layers/counts",
        }
    }
}

/// Parse where the raw counts are stored
///
/// ### Params
///
/// * `s` - String to parse
///
/// ### Returns
///
/// An option of the [RawDataSlot] to use subsequently.
pub fn parse_raw_slot(s: &str) -> Option<RawDataSlot> {
    match s.to_lowercase().as_str() {
        "x" | "X" => Some(RawDataSlot::DataX),
        "raw" | "raw.x" => Some(RawDataSlot::RawX),
        "layers.counts" => Some(RawDataSlot::LayerCounts),
        _ => None,
    }
}

/// Deserialise an optional [RawDataSlot] through [parse_raw_slot]
///
/// A missing or null value is the default slot (`X`), as an unset or `NA`
/// `raw_slot` is on the R side.
///
/// ### Params
///
/// * `d` - The deserialiser, holding a string or null
///
/// ### Returns
///
/// The slot, or an error naming the unrecognised value.
pub fn de_raw_slot<'de, D: Deserializer<'de>>(d: D) -> Result<RawDataSlot, D::Error> {
    match Option::<String>::deserialize(d)? {
        None => Ok(RawDataSlot::default()),
        Some(s) => parse_raw_slot(&s).ok_or_else(|| {
            D::Error::custom(format!(
                "raw_slot must be one of 'X', 'raw.X' or 'layers.counts', got '{s}'"
            ))
        }),
    }
}

/// Helper function to check if data is likely raw data
///
/// ### Params
///
/// * `data` - Numeric vector to test
/// * `n_check` - Number of values to check
///
/// ### Returns
///
/// Nothing if okay, Err if not.
pub fn check_is_raw<T>(data: &[T], n_check: Option<usize>) -> Result<(), ScDataErrors>
where
    T: Float,
{
    let n_check = n_check.unwrap_or(N_CHECK);

    let res = data.iter().take(n_check).all(|x| x.fract() == T::zero());

    if res {
        Ok(())
    } else {
        Err(ScDataErrors::NotRawCounts)
    }
}

/// One stored value as a raw count.
///
/// The up-front raw checks only sample, so every value that is loaded goes
/// through here.
///
/// ### Params
///
/// * `x` - The stored value
///
/// ### Returns
///
/// The count, or [`ScDataErrors::NotRawCounts`] for a fractional, negative,
/// non-finite or too large value.
#[inline]
pub(crate) fn raw_count(x: f32) -> Result<u32, ScDataErrors> {
    if x >= 0.0 && x < u32::MAX as f32 && x.fract() == 0.0 {
        Ok(x as u32)
    } else {
        Err(ScDataErrors::NotRawCounts)
    }
}

/// Check raw data in h5ad
///
/// ### Params
///
/// * `file` - The h5ad file reference
/// * `raw_slot` - The slot for the raw data
/// * `n_check` - Optional number of entries to check. If not provided, defaults
///   to `N_CHECK` (100).
///
/// ### Returns
///
/// Nothing if okay, Err if not.
pub fn check_h5ad_is_raw(
    file: &AnnFile,
    raw_slot: &RawDataSlot,
    n_check: Option<usize>,
) -> Result<(), ScDataErrors> {
    let len = file
        .shape(raw_slot.get_data())?
        .first()
        .copied()
        .unwrap_or(0);
    let n_check = n_check.unwrap_or(N_CHECK).min(len);

    let data: Vec<f32> = file.array(raw_slot.get_data())?.read(0..n_check)?;

    check_is_raw(&data, Some(n_check))?;

    Ok(())
}

/// Sanity-check that a dense slot looks like raw counts.
///
/// ### Params
///
/// * `file` - The h5ad file reference
/// * `raw_slot` - The slot for the raw data
/// * `n_check` - Optional number of entries to check. If not provided, defaults
///   to `N_CHECK` (100).
///
/// ### Returns
///
/// Nothing if okay, Err if not.
pub fn check_h5ad_dense_is_raw(
    file: &AnnFile,
    raw_slot: &RawDataSlot,
    n_check: Option<usize>,
) -> Result<(), ScDataErrors> {
    let n_check = n_check.unwrap_or(100);

    let shape = file.shape(raw_slot.get_dense_path())?;
    if shape.len() != 2 {
        return Ok(());
    }

    let rows = shape[0];
    let cols = shape[1];
    if rows == 0 || cols == 0 {
        return Ok(());
    }

    let take_cols = cols.min(n_check.max(1));
    let take_rows = n_check.div_ceil(take_cols).min(rows).max(1);

    let block = file.read_2d::<f32>(raw_slot.get_dense_path(), 0..take_rows, 0..take_cols)?;
    let nonzeros: Vec<f32> = block.iter().copied().filter(|&v| v != 0.0).collect();
    if nonzeros.is_empty() {
        return Ok(());
    }
    let n = nonzeros.len().min(n_check);
    check_is_raw(&nonzeros[..n], Some(n))
}

/// Refuse a layout or gene count that is not the slot's own (they were read
/// from `X` and `var` before, which mislabels `raw.X`), and an h5ad whose count
/// datasets use an HDF5 filter this build cannot decode. Zarr reports a missing
/// codec itself on the first read.
///
/// ### Params
///
/// * `path` - The h5ad file or Zarr store
/// * `raw_slot` - Where the counts are
/// * `format` - How the slot is stored
/// * `no_genes` - Genes the caller expects in the slot
///
/// ### Returns
///
/// `Ok(())`, [`ScDataErrors::UnsupportedH5adFormat`] for a layout or gene count
/// of another slot, or [`ScDataErrors::UnsupportedH5Filter`].
pub(crate) fn check_count_slot(
    path: &Path,
    raw_slot: &RawDataSlot,
    format: &H5ADFormat,
    no_genes: usize,
) -> Result<(), ScDataErrors> {
    let file = AnnFile::open(path)?;
    // a file of bare counts has no gene frame to compare with
    if file.node(raw_slot.get_var_group()).is_some() {
        let dims = get_h5ad_slot_dimensions(path, raw_slot)?;
        if dims.format != *format || dims.n_var != no_genes {
            return Err(ScDataErrors::UnsupportedH5adFormat(format!(
                "/{} is {} with {} genes, but {} with {no_genes} genes was asked for; \
                 read the dimensions of that slot",
                raw_slot.get_dense_path(),
                dims.format.as_str(),
                dims.n_var,
                format.as_str(),
            )));
        }
    }
    match file.h5() {
        Some(file) => check_h5ad_filters(file, raw_slot, format),
        None => Ok(()),
    }
}

/// Parse the format, check the filters and run the QC pass that fits it.
///
/// The shared first step of [`write_h5_counts`] and [`stream_h5_counts`].
///
/// ### Params
///
/// * `h5_path` - The h5ad file or Zarr store
/// * `h5ad_format` - How `X` is stored, see [`parse_h5ad_format`]
/// * `shape` - `(no_cells, no_genes)`
/// * `cell_quality` - Minimum cell and gene quality
/// * `raw_slot` - Where the raw counts are
/// * `verbose` - Controls verbosity
///
/// ### Returns
///
/// The parsed format and the cells and genes passing QC.
fn h5ad_quality(
    h5_path: &Path,
    h5ad_format: &str,
    shape: (usize, usize),
    cell_quality: &MinCellQuality,
    raw_slot: &RawDataSlot,
    verbose: bool,
) -> Result<(H5ADFormat, CellOnFileQuality), ScDataErrors> {
    let format = parse_h5ad_format(h5ad_format)
        .ok_or_else(|| ScDataErrors::UnsupportedH5adFormat(h5ad_format.to_string()))?;
    check_count_slot(h5_path, raw_slot, &format, shape.1)?;
    let quality = match format {
        H5ADFormat::Csr => parse_h5_csr_quality(h5_path, shape, raw_slot, cell_quality, verbose)?,
        H5ADFormat::Csc => parse_h5_csc_quality(h5_path, shape, raw_slot, cell_quality, verbose)?,
        H5ADFormat::DenseRow => {
            parse_h5_dense_row_quality(h5_path, shape, raw_slot, cell_quality, verbose)?
        }
        H5ADFormat::DenseCol => return dense_col_not_supported(),
    };
    Ok((format, quality))
}

/// Print how many genes and cells passed QC.
///
/// ### Params
///
/// * `quality` - Result of the QC pass
/// * `shape` - `(no_cells, no_genes)` before QC
fn print_h5ad_quality(quality: &CellOnFileQuality, shape: (usize, usize)) {
    println!(
        "  Genes passing QC: {} / {}",
        quality.genes_to_keep.len().separate_with_underscores(),
        shape.1.separate_with_underscores()
    );
    println!(
        "  Cells passing QC: {} / {}",
        quality.cells_to_keep.len().separate_with_underscores(),
        shape.0.separate_with_underscores()
    );
}

/////////////
// Writers //
/////////////

/// Writes h5ad data to disk in the binarised format
///
/// Function to take in h5 data and write it to disk (first the cells) in a
/// binarised format for fast retrieval of cells. Pending on how the file was
/// stored (CSC or CSR) different paths will be used to process the data.
///
/// ### Params
///
/// * `h5_path` - Path to the h5 object.
/// * `bin_path` - Path to the binarised object on disk to write to
/// * `h5ad_format` - Was the h5ad data stored in: "csc", "csr", "dense_row",
///   or "dense_col".
/// * `no_cells` - Total number of observations in the data.
/// * `no_genes` - Total number of vars in the data.
/// * `cell_quality` - Structure containing information on the desired minimum
///   cell and gene quality + target size for library normalisation.
/// * `raw_slot` - Where to find the raw counts in the h5ad object, see
///   [RawDataSlot]
/// * `verbose` - Controls verbosity of the function.
///
/// ### Returns
///
/// A tuple with `(no_cells, no_genes, cell quality metrics)`
#[allow(clippy::too_many_arguments)]
pub fn write_h5_counts<P: AsRef<Path>>(
    h5_path: P,
    bin_path: P,
    h5ad_format: &str,
    no_cells: usize,
    no_genes: usize,
    cell_quality: MinCellQuality,
    raw_slot: RawDataSlot,
    verbose: bool,
) -> Result<(usize, usize, CellQuality), ScDataErrors> {
    if verbose {
        println!(
            "Step 1/4: Analysing data structure, calculating QC metrics and identifying cells/genes to take..."
        );
    }

    let (file_format, file_quality) = h5ad_quality(
        h5_path.as_ref(),
        h5ad_format,
        (no_cells, no_genes),
        &cell_quality,
        &raw_slot,
        verbose,
    )?;

    if verbose {
        println!("Step 2/4: QC Results:");
        print_h5ad_quality(&file_quality, (no_cells, no_genes));
        println!("Step 3/4: Loading filtered data from h5...");
    }

    let file_data: CompressedSparseData2<u32> = match file_format {
        H5ADFormat::Csr => read_h5ad_x_data_csr(&h5_path, &file_quality, &raw_slot, verbose)?,
        H5ADFormat::Csc => {
            let data = read_h5ad_x_data_csc(&h5_path, &file_quality, &raw_slot, verbose)?;
            data.transpose_and_convert()
        }
        H5ADFormat::DenseRow => {
            read_h5ad_x_data_dense_row(&h5_path, &file_quality, &raw_slot, verbose)?
        }
        H5ADFormat::DenseCol => return dense_col_not_supported(),
    };

    if verbose {
        println!("Step 4/4: Writing to binary format...");
    }

    let n_cells = file_data.indptr.len() - 1;
    let mut writer =
        CellGeneSparseWriter::new(bin_path, true, no_cells, no_genes, cell_quality.target_size)?;

    let (nnz, lib_size) = write_cell_chunks_built(
        n_cells,
        |i| {
            let start_i = file_data.indptr[i] as usize;
            let end_i = file_data.indptr[i + 1] as usize;
            CsrCellChunk::from_data(
                &file_data.data[start_i..end_i],
                &file_data.indices[start_i..end_i],
                i,
                cell_quality.target_size,
                true,
            )
        },
        &mut writer,
    )?;

    if verbose {
        println!(
            "  Written {} / {} cells (complete).",
            n_cells.separate_with_underscores(),
            n_cells.separate_with_underscores()
        );
        println!("Finalising file...");
    }

    writer.update_header_no_cells(file_quality.cells_to_keep.len());
    writer.update_header_no_genes(file_quality.genes_to_keep.len());
    writer.finalise()?;

    let cell_qc = CellQuality {
        cell_indices: file_quality.cells_to_keep.clone(),
        gene_indices: file_quality.genes_to_keep.clone(),
        lib_size,
        nnz,
    };

    Ok((
        file_quality.cells_to_keep.len(),
        file_quality.genes_to_keep.len(),
        cell_qc,
    ))
}

/// Function that streams the h5 counts to disk
///
/// This function will avoid (as far as possible) loading in the data into
/// memory and leverage direct streaming to disk where possible. Works best
/// with data that is already stored in CSR on disk (assuming genes * cells):
/// that layout takes [`write_h5_csr_fused`], which decompresses the values
/// once.
///
/// ### Params
///
/// * `h5_path` - Path to the h5 object.
/// * `bin_path` - Path to the binarised object on disk to write to
/// * `h5ad_format` - Was the h5ad data stored in: "csc", "csr", "dense_row",
///   or "dense_col".
/// * `no_cells` - Total number of observations in the data.
/// * `no_genes` - Total number of vars in the data.
/// * `cell_quality` - Structure containing information on the desired minimum
///   cell and gene quality + target size for library normalisation.
/// * `raw_slot` - Where to find the raw counts in the h5ad object, see
///   [RawDataSlot]
/// * `max_nnz_in_memory` - Entries held at once by the CSC transpose, the
///   same unit as [crate::store::gene_file::write_gene_file]'s budget. `None`
///   transposes in one phase. Ignored for the other layouts.
/// * `verbose` - Controls verbosity of the function.
///
/// ### Returns
///
/// A tuple with `(no_cells, no_genes, cell quality metrics)`
#[allow(clippy::too_many_arguments)]
pub fn stream_h5_counts<P: AsRef<Path>>(
    h5_path: P,
    bin_path: P,
    h5ad_format: &str,
    no_cells: usize,
    no_genes: usize,
    cell_quality: MinCellQuality,
    raw_slot: RawDataSlot,
    max_nnz_in_memory: Option<usize>,
    verbose: bool,
) -> Result<(usize, usize, CellQuality), ScDataErrors> {
    let format = parse_h5ad_format(h5ad_format)
        .ok_or_else(|| ScDataErrors::UnsupportedH5adFormat(h5ad_format.to_string()))?;
    if matches!(format, H5ADFormat::Csr) {
        check_count_slot(h5_path.as_ref(), &raw_slot, &format, no_genes)?;
        if verbose {
            println!("Reading CSR h5ad: gene pass, then QC while writing the cells...");
        }
        let (file_quality, mut cell_qc) = write_h5_csr_fused(
            h5_path.as_ref(),
            bin_path.as_ref(),
            (no_cells, no_genes),
            cell_quality,
            &raw_slot,
            verbose,
        )?;
        if verbose {
            print_h5ad_quality(&file_quality, (no_cells, no_genes));
        }
        cell_qc.set_cell_indices(&file_quality.cells_to_keep);
        cell_qc.set_gene_indices(&file_quality.genes_to_keep);
        return Ok((
            file_quality.cells_to_keep.len(),
            file_quality.genes_to_keep.len(),
            cell_qc,
        ));
    }

    if verbose {
        println!("Step 1/3: Analysing data structure and calculating QC metrics...");
    }

    let (file_format, file_quality) = h5ad_quality(
        h5_path.as_ref(),
        h5ad_format,
        (no_cells, no_genes),
        &cell_quality,
        &raw_slot,
        verbose,
    )?;

    if verbose {
        println!("Step 2/3: QC Results:");
        print_h5ad_quality(&file_quality, (no_cells, no_genes));
        println!("Step 3/3: Writing cells to CSR format...");
    }

    let mut cell_qc = match file_format {
        H5ADFormat::Csr => write_h5_csr_streaming(
            &h5_path,
            &bin_path,
            &file_quality,
            cell_quality,
            &raw_slot,
            verbose,
        ),
        H5ADFormat::Csc => write_h5_csc_to_csr_streaming(
            &h5_path,
            &bin_path,
            &file_quality,
            &raw_slot,
            cell_quality.target_size,
            max_nnz_in_memory,
            verbose,
        ),
        H5ADFormat::DenseRow => write_h5_dense_row_streaming(
            &h5_path,
            &bin_path,
            &file_quality,
            cell_quality,
            &raw_slot,
            verbose,
        ),
        H5ADFormat::DenseCol => return dense_col_not_supported(),
    }?;

    cell_qc.set_cell_indices(&file_quality.cells_to_keep);
    cell_qc.set_gene_indices(&file_quality.genes_to_keep);

    Ok((
        file_quality.cells_to_keep.len(),
        file_quality.genes_to_keep.len(),
        cell_qc,
    ))
}

//////////////
// CSC data //
//////////////

/// Get the cell quality data from a CSC file
///
/// This file assumes that the rows are representing cells and the columns
/// represent genes (typical for h5ad).
///
/// ### Params
///
/// * `file_path` - Path to the h5ad file
/// * `shape` - Tuple with `(no_cells, no_genes)`.
/// * `raw_slot` - Where to find the raw counts in the h5ad object, see
///   [RawDataSlot]
/// * `cell_quality` - Structure defining the minimum quality values that are
///   expected here.
/// * `verbose` - Controls verbosity of the function.
///
/// ### Returns
///
/// `CellOnFileQuality` structure that contains all of the information about
/// which cells and genes to include.
pub fn parse_h5_csc_quality<P: AsRef<Path>>(
    file_path: P,
    shape: (usize, usize),
    raw_slot: &RawDataSlot,
    cell_quality: &MinCellQuality,
    verbose: bool,
) -> Result<CellOnFileQuality, ScDataErrors> {
    let file_path = file_path.as_ref();

    if verbose {
        println!(
            "  Reading CSC matrix structure (shape: {} x {})...",
            shape.0.separate_with_underscores(),
            shape.1.separate_with_underscores()
        );
    }

    let file = AnnFile::open(file_path)?;
    let indptr = file.indptr(raw_slot.get_indptr())?;

    check_h5ad_is_raw(&file, raw_slot, None)?;

    let mut no_cells_exp_gene: Vec<usize> = Vec::with_capacity(shape.1);
    for i in 0..shape.1 {
        no_cells_exp_gene.push(indptr[i + 1] - indptr[i]);
    }

    if verbose {
        let max_expr = no_cells_exp_gene.iter().max().unwrap_or(&0);
        let min_expr = no_cells_exp_gene.iter().min().unwrap_or(&0);
        let avg_expr = no_cells_exp_gene
            .iter()
            .sum::<usize>()
            .checked_div(shape.1)
            .unwrap_or(0);
        println!(
            "  Gene expression stats: min = {} | max = {} | avg = {} cells per gene",
            min_expr.separate_with_underscores(),
            max_expr.separate_with_underscores(),
            avg_expr.separate_with_underscores()
        );
    }

    let genes_to_keep: Vec<usize> = (0..shape.1)
        .filter(|&i| no_cells_exp_gene[i] >= cell_quality.min_cells)
        .collect();

    if verbose {
        println!(
            "  Genes passing filter: {} / {}",
            genes_to_keep.len().separate_with_underscores(),
            shape.1.separate_with_underscores()
        );
        println!("Calculating cell metrics in parallel...");
    }

    let gene_chunks: Vec<&[usize]> = genes_to_keep.chunks(H5_SCAN_CHUNK).collect();
    let num_chunks = gene_chunks.len();

    let calc_time = Instant::now();
    let completed_chunks = Arc::new(AtomicUsize::new(0));
    let report_interval = (num_chunks / 10).max(1);

    let data_rd = file.array(raw_slot.get_data())?;
    let indices_rd = file.array(raw_slot.get_indices())?;

    let cell_stats: Vec<(Vec<usize>, Vec<f32>)> = gene_chunks
        .par_iter()
        .map(|gene_chunk| {
            let mut local_unique = vec![0usize; shape.0];
            let mut local_lib_size = vec![0.0f32; shape.0];

            let chunk_start_gene = gene_chunk[0];
            let chunk_end_gene = gene_chunk[gene_chunk.len() - 1];
            let data_start = indptr[chunk_start_gene];
            let data_end = indptr[chunk_end_gene + 1];

            if data_start >= data_end {
                return Ok((local_unique, local_lib_size));
            }

            let chunk_data = data_rd.read::<f32>(data_start..data_end)?;
            let chunk_indices = indices_rd.read::<u32>(data_start..data_end)?;

            for &gene_idx in gene_chunk.iter() {
                let gene_data_start = indptr[gene_idx] - data_start;
                let gene_data_end = indptr[gene_idx + 1] - data_start;

                for idx in gene_data_start..gene_data_end {
                    let cell_idx = chunk_indices[idx] as usize;
                    if cell_idx < shape.0 {
                        local_unique[cell_idx] += 1;
                        local_lib_size[cell_idx] += chunk_data[idx];
                    }
                }
            }

            if verbose {
                let completed = completed_chunks.fetch_add(1, Ordering::Relaxed) + 1;
                if completed.is_multiple_of(report_interval) || completed == num_chunks {
                    let progress =
                        ((completed as f64 / num_chunks as f64 * 10.0).round() as usize) * 10;
                    println!(
                        "  Processed {}% of chunks ({}/{})",
                        progress, completed, num_chunks
                    );
                }
            }

            Ok((local_unique, local_lib_size))
        })
        .collect::<Result<_, ScDataErrors>>()?;

    let mut cell_unique_genes = vec![0usize; shape.0];
    let mut cell_lib_size = vec![0.0f32; shape.0];

    for (local_unique, local_lib) in cell_stats {
        for i in 0..shape.0 {
            cell_unique_genes[i] += local_unique[i];
            cell_lib_size[i] += local_lib[i];
        }
    }

    let calc_elapsed = calc_time.elapsed();

    if verbose {
        println!("Cell metrics calculation done: {:.2?}", calc_elapsed);

        let max_genes = cell_unique_genes.iter().max().unwrap_or(&0);
        let min_genes = cell_unique_genes.iter().min().unwrap_or(&0);
        let max_lib = cell_lib_size.iter().fold(0.0f32, |a, &b| a.max(b));
        let min_lib = cell_lib_size.iter().fold(f32::INFINITY, |a, &b| a.min(b));

        println!(
            "  Cell stats: genes per cell: min = {} | max={}",
            min_genes.separate_with_underscores(),
            max_genes.separate_with_underscores()
        );
        println!(
            "  Cell stats: library size: min = {} | max = {}",
            min_lib.separate_with_underscores(),
            max_lib.separate_with_underscores()
        );
    }

    let cells_to_keep: Vec<usize> = (0..shape.0)
        .filter(|&i| {
            cell_unique_genes[i] >= cell_quality.min_unique_genes
                && cell_lib_size[i] >= cell_quality.min_lib_size as f32
        })
        .collect();

    if verbose {
        println!(
            "  Cells passing filter: {} / {}",
            cells_to_keep.len().separate_with_underscores(),
            shape.0.separate_with_underscores()
        );
    }

    let cell_nnz: Vec<usize> = cells_to_keep
        .iter()
        .map(|&c| cell_unique_genes[c])
        .collect();
    let mut file_quality_data = CellOnFileQuality::new(cells_to_keep, genes_to_keep);
    file_quality_data.cell_nnz = cell_nnz;
    file_quality_data.generate_maps_sets();

    Ok(file_quality_data)
}

/// Helper function that reads in full CSC data from an h5 file
///
/// The h5ad stores cells x genes in CSC, so every gene is one contiguous run
/// of cell indices.
///
/// ### Params
///
/// * `file_path` - Path to the h5ad file.
/// * `quality` - Information on the which cells and genes to include after a
///   first pass of the file.
/// * `raw_slot` - Where to find the raw counts in the h5ad object, see
///   [RawDataSlot]
/// * `verbose` - Controls verbosity of the function.
///
/// ### Returns
///
/// The kept genes as rows (indptr over genes, cell indices), labelled CSR and
/// shaped `(genes, cells)`, with the counts as u32. Transpose for cell-major.
pub fn read_h5ad_x_data_csc<P: AsRef<Path>>(
    file_path: P,
    quality: &CellOnFileQuality,
    raw_slot: &RawDataSlot,
    verbose: bool,
) -> Result<CompressedSparseData2<u32>, ScDataErrors> {
    let file = AnnFile::open(file_path)?;

    check_h5ad_is_raw(&file, raw_slot, None)?;

    let data_rd = file.array(raw_slot.get_data())?;
    let indices_rd = file.array(raw_slot.get_indices())?;

    // Read indptr first (small array)
    let indptr_raw = file.indptr(raw_slot.get_indptr())?;

    let mut new_data: Vec<u32> = Vec::new();
    let mut new_indices: Vec<usize> = Vec::new();
    let mut new_indptr: Vec<usize> = Vec::with_capacity(quality.genes_to_keep.len() + 1);
    new_indptr.push(0);
    let cell_map = dense_index_map(&quality.cells_to_keep);

    let total_genes = quality.genes_to_keep.len();

    if verbose {
        println!(
            "  Processing {} genes in chunks...",
            total_genes.separate_with_underscores()
        );
    }

    // Process genes in chunks to reduce memory usage

    for (chunk_idx, gene_chunk) in quality.genes_to_keep.chunks(H5_SLICE_SIZE).enumerate() {
        if verbose && chunk_idx % 10 == 0 {
            let processed = chunk_idx * H5_SLICE_SIZE;
            println!(
                "   Processed {} / {} genes",
                processed.min(total_genes).separate_with_underscores(),
                total_genes.separate_with_underscores()
            );
        }

        // calculate range for this chunk
        let start_pos = gene_chunk.iter().map(|&g| indptr_raw[g]).min().unwrap_or(0);
        let end_pos = gene_chunk
            .iter()
            .map(|&g| indptr_raw[g + 1])
            .max()
            .unwrap_or(0);

        if start_pos >= end_pos {
            continue;
        }

        // read only the data range needed for this chunk
        let chunk_data: Vec<f32> = data_rd.read(start_pos..end_pos)?;
        let chunk_indices: Vec<u32> = indices_rd.read(start_pos..end_pos)?;

        // process each gene in the chunk
        for &gene_idx in gene_chunk {
            let gene_start = indptr_raw[gene_idx];
            let gene_end = indptr_raw[gene_idx + 1];

            for idx in gene_start..gene_end {
                let local_idx = idx - start_pos;
                let old_cell_idx = chunk_indices[local_idx] as usize;

                if let Some(new_cell_idx) = remap(&cell_map, old_cell_idx) {
                    new_data.push(raw_count(chunk_data[local_idx])?);
                    new_indices.push(new_cell_idx as usize);
                }
            }
            new_indptr.push(new_data.len());
        }
    }

    if verbose {
        println!(
            "   Processed {} / {} genes (complete)",
            total_genes.separate_with_underscores(),
            total_genes.separate_with_underscores()
        );
    }

    let shape = (quality.genes_to_keep.len(), quality.cells_to_keep.len());

    Ok(CompressedSparseData2 {
        data: new_data,
        indices: new_indices.index_cast(),
        indptr: new_indptr.index_cast(),
        cs_type: CompressedSparseFormat::Csr,
        data_2: None::<Vec<u32>>,
        shape,
    })
}

/// Helper function that streams CSC data to CSR format on disk
///
/// Transposes in phases of contiguous kept cells, each holding at most
/// `max_nnz_in_memory` entries (8 bytes each) in one flat buffer, plus 8 bytes
/// per kept cell. Every phase re-reads the kept genes; `None` is one phase and
/// one read.
///
/// ### Params
///
/// * `file_path` - Path to the h5ad file.
/// * `bin_path` - Path to the binary file on disk to write to.
/// * `quality` - Information on the which cells and genes to include after a
///   first pass of the file. Needs `cell_nnz`, which [parse_h5_csc_quality]
///   fills.
/// * `raw_slot` - Where to find the raw counts in the h5ad object, see
///   [RawDataSlot]
/// * `target_size` - Target size for the library normalisation.
/// * `max_nnz_in_memory` - Entries held per phase, `None` for a single phase.
/// * `verbose` - Controls verbosity of the function.
///
/// ### Returns
///
/// After writing, information on the CellQuality with cell and gene indices,
/// NNZ and lib size per gene.
pub fn write_h5_csc_to_csr_streaming<P: AsRef<Path>>(
    file_path: P,
    bin_path: P,
    quality: &CellOnFileQuality,
    raw_slot: &RawDataSlot,
    target_size: f32,
    max_nnz_in_memory: Option<usize>,
    verbose: bool,
) -> Result<CellQuality, ScDataErrors> {
    let n_cells = quality.cells_to_keep.len();
    if quality.cell_nnz.len() != n_cells {
        return Err(ScDataErrors::InvalidArgument(format!(
            "CSC transpose needs per-cell nnz for {} kept cells, got {}",
            n_cells,
            quality.cell_nnz.len()
        )));
    }

    let file = AnnFile::open(file_path)?;

    check_h5ad_is_raw(&file, raw_slot, None)?;

    let data_rd = file.array(raw_slot.get_data())?;
    let indices_rd = file.array(raw_slot.get_indices())?;
    let indptr_raw = file.indptr(raw_slot.get_indptr())?;

    let cell_map = dense_index_map(&quality.cells_to_keep);
    let phases = plan_nnz_ranges(&quality.cell_nnz, max_nnz_in_memory);

    let total_genes = quality.genes_to_keep.len();

    if verbose {
        println!(
            "  Transposing {} genes x {} cells in {} phase(s)...",
            total_genes.separate_with_underscores(),
            n_cells.separate_with_underscores(),
            phases.len()
        );
    }

    let mut writer = CellGeneSparseWriter::new(bin_path, true, n_cells, total_genes, target_size)?;
    let mut nnz = Vec::with_capacity(n_cells);
    let mut lib_size = Vec::with_capacity(n_cells);

    for (phase_idx, &(c0, c1)) in phases.iter().enumerate() {
        let mut offsets = Vec::with_capacity(c1 - c0 + 1);
        offsets.push(0usize);
        for &n in &quality.cell_nnz[c0..c1] {
            offsets.push(offsets.last().unwrap() + n);
        }
        let mut cursor = offsets[..c1 - c0].to_vec();
        let mut entries = vec![(0u32, 0u32); offsets[c1 - c0]];

        // genes are visited in ascending new index, so every row comes out sorted
        for (chunk_idx, gene_chunk) in quality.genes_to_keep.chunks(H5_GENE_CHUNK).enumerate() {
            let start_pos = indptr_raw[gene_chunk[0]];
            let end_pos = indptr_raw[gene_chunk[gene_chunk.len() - 1] + 1];
            if start_pos >= end_pos {
                continue;
            }

            let chunk_data: Vec<f32> = data_rd.read(start_pos..end_pos)?;
            let chunk_indices: Vec<u32> = indices_rd.read(start_pos..end_pos)?;

            for (k, &gene_idx) in gene_chunk.iter().enumerate() {
                let new_gene_idx = (chunk_idx * H5_GENE_CHUNK + k) as u32;
                for idx in indptr_raw[gene_idx]..indptr_raw[gene_idx + 1] {
                    let local_idx = idx - start_pos;
                    if let Some(new_cell) = remap(&cell_map, chunk_indices[local_idx] as usize)
                        .map(|c| c as usize)
                        .filter(|c| (c0..c1).contains(c))
                    {
                        let slot = &mut cursor[new_cell - c0];
                        entries[*slot] = (new_gene_idx, raw_count(chunk_data[local_idx])?);
                        *slot += 1;
                    }
                }
            }
        }

        if cursor[..] != offsets[1..] {
            return Err(ScDataErrors::InvalidArgument(
                "CSC transpose: entries per cell differ from the QC pass".to_string(),
            ));
        }

        let (phase_nnz, phase_lib) =
            write_cell_rows_flat(&mut entries, &offsets, c0, target_size, &mut writer)?;
        nnz.extend(phase_nnz);
        lib_size.extend(phase_lib);

        if verbose {
            println!(
                "   Phase {} / {} written: cells {} / {}",
                phase_idx + 1,
                phases.len(),
                c1.separate_with_underscores(),
                n_cells.separate_with_underscores()
            );
        }
    }

    writer.finalise()?;

    Ok(CellQuality {
        cell_indices: Vec::new(),
        gene_indices: Vec::new(),
        lib_size,
        nnz,
    })
}

/////////
// CSR //
/////////

/// Statistics of one chunk of cells in [`csr_quality_stats`].
struct CsrChunkStats {
    /// Stored entries per gene
    gene_counts: Vec<u32>,
    /// Genes per cell, over every counted gene
    unique: Vec<usize>,
    /// Library size per cell, over every counted gene
    lib: Vec<f64>,
    /// `(gene, cell in chunk, value)` of counted genes with fewer than
    /// `min_cells` entries in this chunk
    rare: Vec<(u32, u32, f32)>,
}

/// Gene and cell QC statistics of a cell-major (CSR) matrix.
pub(crate) struct CsrQualityStats {
    /// Cells per gene, every gene
    pub gene_cells: Vec<usize>,
    /// Kept genes per cell
    pub cell_genes: Vec<usize>,
    /// Library size per cell over the kept genes
    pub cell_lib: Vec<f64>,
}

/// Cells per gene of a cell-major (CSR) matrix, from the gene indices alone.
///
/// The first pass of [`write_h5_csr_fused`]: `min_cells` needs only the
/// indices, so the values are not decompressed here.
///
/// ### Params
///
/// * `indptr` - Per-cell offsets, `n_cells + 1` long
/// * `n_genes` - Genes (columns); indices at or above it are not counted
/// * `read` - Reads the gene indices of an entry range
///
/// ### Returns
///
/// Stored entries per gene, or the first read error.
fn csr_gene_cells<R>(indptr: &[usize], n_genes: usize, read: R) -> Result<Vec<usize>, ScDataErrors>
where
    R: Fn(std::ops::Range<usize>) -> Result<Vec<u32>, ScDataErrors> + Sync,
{
    let n_cells = indptr.len() - 1;
    let blocks: Vec<usize> = (0..n_cells).step_by(H5_SCAN_CHUNK).collect();
    let counts = blocks
        .par_iter()
        .map(|&start| {
            let end = (start + H5_SCAN_CHUNK).min(n_cells);
            let mut counts = vec![0u32; n_genes];
            if indptr[start] < indptr[end] {
                for g in read(indptr[start]..indptr[end])? {
                    if let Some(c) = counts.get_mut(g as usize) {
                        *c += 1;
                    }
                }
            }
            Ok::<_, ScDataErrors>(counts)
        })
        .try_reduce(
            || vec![0u32; n_genes],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
                Ok(a)
            },
        )?;
    Ok(counts.into_iter().map(|c| c as usize).collect())
}

/// Cell QC statistics over the genes that pass `min_cells`, in one read of
/// the matrix.
///
/// Cell statistics are taken over every counted gene, and the entries of the
/// genes that turn out to be dropped are subtracted afterwards. A gene below
/// `min_cells` overall is below it in every chunk, so each chunk records the
/// entries of its locally rare genes, which cover all of them. Library sizes
/// are summed in f64, exact for counts.
///
/// ### Params
///
/// * `indptr` - Per-cell offsets, `n_cells + 1` long
/// * `n_genes` - Genes (columns)
/// * `counted` - Genes that can be kept (a 10x modality), `None` for all
/// * `min_cells` - Cells a gene needs to be kept
/// * `verbose` - Report chunk progress
/// * `read` - Reads the `(data, indices)` of an entry range
///
/// ### Returns
///
/// The [`CsrQualityStats`], or the first read error.
pub(crate) fn csr_quality_stats<R>(
    indptr: &[usize],
    n_genes: usize,
    counted: Option<&[bool]>,
    min_cells: usize,
    verbose: bool,
    read: R,
) -> Result<CsrQualityStats, ScDataErrors>
where
    R: Fn(std::ops::Range<usize>) -> Result<(Vec<f32>, Vec<u32>), ScDataErrors> + Sync,
{
    let n_cells = indptr.len() - 1;
    let chunks: Vec<usize> = (0..n_cells).step_by(H5_SCAN_CHUNK).collect();
    let num_chunks = chunks.len();
    let completed_chunks = AtomicUsize::new(0);
    let report_interval = (num_chunks / 10).max(1);
    let is_counted = |g: usize| g < n_genes && counted.is_none_or(|m| m[g]);

    let chunk_stats: Vec<CsrChunkStats> = chunks
        .par_iter()
        .map(|&chunk_start| {
            let chunk_end = (chunk_start + H5_SCAN_CHUNK).min(n_cells);
            let n = chunk_end - chunk_start;
            let mut st = CsrChunkStats {
                gene_counts: vec![0u32; n_genes],
                unique: vec![0usize; n],
                lib: vec![0.0f64; n],
                rare: Vec::new(),
            };
            let data_start = indptr[chunk_start];
            let data_end = indptr[chunk_end];
            if data_start >= data_end {
                return Ok(st);
            }
            let (chunk_data, chunk_indices) = read(data_start..data_end)?;
            let cell_range = |c: usize| {
                indptr[chunk_start + c] - data_start..indptr[chunk_start + c + 1] - data_start
            };

            for c in 0..n {
                for k in cell_range(c) {
                    let g = chunk_indices[k] as usize;
                    if g < n_genes {
                        st.gene_counts[g] += 1;
                    }
                    if is_counted(g) {
                        st.unique[c] += 1;
                        st.lib[c] += chunk_data[k] as f64;
                    }
                }
            }
            for c in 0..n {
                for k in cell_range(c) {
                    let g = chunk_indices[k] as usize;
                    if is_counted(g) && (st.gene_counts[g] as usize) < min_cells {
                        st.rare.push((g as u32, c as u32, chunk_data[k]));
                    }
                }
            }

            if verbose {
                let completed = completed_chunks.fetch_add(1, Ordering::Relaxed) + 1;
                if completed.is_multiple_of(report_interval) || completed == num_chunks {
                    let progress =
                        ((completed as f64 / num_chunks as f64 * 10.0).round() as usize) * 10;
                    println!(
                        "  Processed {}% of chunks ({}/{})",
                        progress, completed, num_chunks
                    );
                }
            }
            Ok(st)
        })
        .collect::<Result<_, ScDataErrors>>()?;

    let mut gene_cells = vec![0usize; n_genes];
    for st in &chunk_stats {
        for (total, &c) in gene_cells.iter_mut().zip(&st.gene_counts) {
            *total += c as usize;
        }
    }

    let mut cell_genes = vec![0usize; n_cells];
    let mut cell_lib = vec![0.0f64; n_cells];
    for (st, &chunk_start) in chunk_stats.into_iter().zip(&chunks) {
        let n = st.unique.len();
        cell_genes[chunk_start..chunk_start + n].copy_from_slice(&st.unique);
        cell_lib[chunk_start..chunk_start + n].copy_from_slice(&st.lib);
        for (g, c, v) in st.rare {
            if gene_cells[g as usize] < min_cells {
                cell_genes[chunk_start + c as usize] -= 1;
                cell_lib[chunk_start + c as usize] -= v as f64;
            }
        }
    }

    Ok(CsrQualityStats {
        gene_cells,
        cell_genes,
        cell_lib,
    })
}

/// Get the cell quality data from a CSR file
///
/// This file assumes that the rows are representing the cells and the columns
/// the genes and the data was stored in CSR type format.
///
/// ### Params
///
/// * `file_path` - Path to the h5ad file
/// * `shape` - Tuple with `(no_cells, no_genes)`.
/// * `cell_quality` - Structure defining the minimum quality values that are
///   expected here.
/// * `raw_slot` - Where to find the raw counts in the h5ad object, see
///   [RawDataSlot].
/// * `verbose` - Controls verbosity of the function.
///
/// ### Returns
///
/// `CellOnFileQuality` structure that contains all of the information about
/// which cells and genes to include.
pub fn parse_h5_csr_quality<P: AsRef<Path>>(
    file_path: P,
    shape: (usize, usize),
    raw_slot: &RawDataSlot,
    cell_quality: &MinCellQuality,
    verbose: bool,
) -> Result<CellOnFileQuality, ScDataErrors> {
    let file_path = file_path.as_ref();

    if verbose {
        println!(
            "  Reading CSR matrix structure (shape: {} x {} )...",
            shape.0.separate_with_underscores(),
            shape.1.separate_with_underscores()
        );
    }

    let file = AnnFile::open(file_path)?;

    check_h5ad_is_raw(&file, raw_slot, None)?;

    let indptr = file.indptr(raw_slot.get_indptr())?;

    let min_cells = cell_quality.min_cells;
    if verbose {
        println!("Quality pass - gene and cell statistics:");
    }
    let pass_time = Instant::now();
    let indices_rd = file.array(raw_slot.get_indices())?;
    let data_rd = file.array(raw_slot.get_data())?;
    let stats = csr_quality_stats(&indptr, shape.1, None, min_cells, verbose, |r| {
        Ok((data_rd.read::<f32>(r.clone())?, indices_rd.read::<u32>(r)?))
    })?;
    let CsrQualityStats {
        gene_cells: no_cells_exp_gene,
        cell_genes: cell_unique_genes,
        cell_lib: cell_lib_size,
    } = stats;
    let genes_to_keep: Vec<usize> = (0..shape.1)
        .filter(|&i| no_cells_exp_gene[i] >= min_cells)
        .collect();

    if verbose {
        let max_expr = no_cells_exp_gene.iter().max().unwrap_or(&0);
        let min_expr = no_cells_exp_gene.iter().min().unwrap_or(&0);
        let avg_expr = no_cells_exp_gene
            .iter()
            .sum::<usize>()
            .checked_div(shape.1)
            .unwrap_or(0);
        println!(
            "  Gene expression stats: min = {} | max = {} | avg = {} cells per gene",
            min_expr.separate_with_underscores(),
            max_expr.separate_with_underscores(),
            avg_expr.separate_with_underscores()
        );
        println!(
            "  Genes passing filter: {} / {}",
            genes_to_keep.len().separate_with_underscores(),
            shape.1.separate_with_underscores()
        );
        let max_genes = cell_unique_genes.iter().max().unwrap_or(&0);
        let min_genes = cell_unique_genes.iter().min().unwrap_or(&0);
        let max_lib = cell_lib_size.iter().fold(0.0f64, |a, &b| a.max(b));
        let min_lib = cell_lib_size.iter().fold(f64::INFINITY, |a, &b| a.min(b));
        println!(
            "  Cell stats: genes per cell: min = {} | max = {}",
            min_genes.separate_with_underscores(),
            max_genes.separate_with_underscores()
        );
        println!(
            "  Cell stats: library size: min = {} | max = {}",
            min_lib, max_lib
        );
    }

    let cells_to_keep: Vec<usize> = (0..shape.0)
        .filter(|&i| {
            cell_unique_genes[i] >= cell_quality.min_unique_genes
                && cell_lib_size[i] >= cell_quality.min_lib_size as f64
        })
        .collect();

    if verbose {
        println!("Quality pass done: {:.2?}", pass_time.elapsed());
        println!(
            "  Cells passing filter: {} / {}",
            cells_to_keep.len().separate_with_underscores(),
            shape.0.separate_with_underscores()
        );
    }

    let mut file_quality_data = CellOnFileQuality::new(cells_to_keep, genes_to_keep);
    file_quality_data.generate_maps_sets();

    Ok(file_quality_data)
}

/// Helper function that reads in full CSR data from an h5 file
///
/// The function assumes that the data is stored as cells x genes.
///
/// ### Params
///
/// * `file_path` - Path to the h5ad file.
/// * `quality` - Information on the which cells and genes to include after a
///   first pass of the file.
/// * `raw_slot` - Where to find the raw counts in the h5ad object, see
///   [RawDataSlot].
/// * `verbose` - Controls verbosity of the function.
///
/// ### Returns
///
/// The `CompressedSparseData2` in CSR format with the counts stored as u32.
pub fn read_h5ad_x_data_csr<P: AsRef<Path>>(
    file_path: P,
    quality: &CellOnFileQuality,
    raw_slot: &RawDataSlot,
    verbose: bool,
) -> Result<CompressedSparseData2<u32>, ScDataErrors> {
    let file = AnnFile::open(file_path)?;

    let data_rd = file.array(raw_slot.get_data())?;
    let indices_rd = file.array(raw_slot.get_indices())?;

    let indptr_raw = file.indptr(raw_slot.get_indptr())?;

    // Build CSC format directly: indptr = cells, indices = genes. Sized from
    // the kept cells' stored values, an upper bound before gene filtering, so
    // neither vector reallocates.
    let max_nnz: usize = quality
        .cells_to_keep
        .iter()
        .map(|&c| indptr_raw[c + 1] - indptr_raw[c])
        .sum();
    let mut new_data: Vec<u32> = Vec::with_capacity(max_nnz);
    let mut new_indices: Vec<u32> = Vec::with_capacity(max_nnz);
    let mut cell_data: Vec<(usize, u32)> = Vec::new();
    let mut new_indptr: Vec<usize> = Vec::with_capacity(quality.cells_to_keep.len() + 1);
    new_indptr.push(0);
    let gene_map = dense_index_map(&quality.genes_to_keep);

    let total_cells = quality.cells_to_keep.len();

    let start_write = Instant::now();

    if verbose {
        println!(
            "  Processing {} cells in chunks (CSC format)...",
            total_cells.separate_with_underscores()
        );
    }

    for (chunk_idx, cell_chunk) in quality.cells_to_keep.chunks(H5_SLICE_SIZE).enumerate() {
        if verbose && chunk_idx % 100 == 0 {
            let processed = chunk_idx * H5_SLICE_SIZE;
            println!(
                "   Processed {} / {} cells",
                processed.min(total_cells).separate_with_underscores(),
                total_cells.separate_with_underscores()
            );
        }

        let start_pos = cell_chunk.iter().map(|&c| indptr_raw[c]).min().unwrap_or(0);
        let end_pos = cell_chunk
            .iter()
            .map(|&c| indptr_raw[c + 1])
            .max()
            .unwrap_or(0);

        if start_pos >= end_pos {
            // Add empty cells to maintain indptr structure
            for _ in cell_chunk {
                new_indptr.push(new_data.len());
            }
            continue;
        }

        let chunk_data: Vec<f32> = data_rd.read(start_pos..end_pos)?;
        let chunk_indices: Vec<u32> = indices_rd.read(start_pos..end_pos)?;

        for &old_cell_idx in cell_chunk {
            let cell_start = indptr_raw[old_cell_idx];
            let cell_end = indptr_raw[old_cell_idx + 1];

            // Collect this cell's data with gene filtering
            cell_data.clear();

            for idx in cell_start..cell_end {
                let local_idx = idx - start_pos;
                let old_gene_idx = chunk_indices[local_idx] as usize;

                if let Some(new_gene_idx) = remap(&gene_map, old_gene_idx) {
                    cell_data.push((new_gene_idx as usize, raw_count(chunk_data[local_idx])?));
                }
            }

            // Sort by gene index to maintain consistent ordering
            cell_data.sort_by_key(|&(gene_idx, _)| gene_idx);

            // Add to CSC arrays
            for &(gene_idx, value) in &cell_data {
                new_data.push(value);
                new_indices.push(gene_idx as u32);
            }

            new_indptr.push(new_data.len());
        }
    }

    let end_write = start_write.elapsed();

    if verbose {
        println!(
            "   Processed {} / {} cells (complete) in {:.2?}.",
            total_cells.separate_with_underscores(),
            total_cells.separate_with_underscores(),
            end_write
        );
    }

    let shape = (quality.genes_to_keep.len(), quality.cells_to_keep.len());

    Ok(CompressedSparseData2 {
        data: new_data,
        indices: new_indices,
        indptr: new_indptr.index_cast(),
        cs_type: CompressedSparseFormat::Csc, // Return CSC format
        data_2: None::<Vec<u32>>,
        shape,
    })
}

/// Slices the h5 reader thread may run ahead of the cell builder.
///
/// Two keeps the reader busy while one slice is being built and one is queued,
/// and caps the queued raw data at two slices.
const H5_READ_AHEAD: usize = 2;

/// Cells per slice of the sparse cell-major writer. Larger than
/// [`H5_SLICE_SIZE`], which also sizes dense reads: a sparse slice holds
/// only its nonzeros (8 bytes each, about 70 MB at 1,000 genes per cell), and
/// smaller slices leave the encoder idle between serial appends.
const H5_CSR_SLICE_CELLS: usize = 8_192;

/// `(nnz, lib_size, written)` of [`write_h5_cell_major_cells`], one entry per
/// written cell; `written` holds the file-local index of each.
type WrittenCells = (Vec<usize>, Vec<usize>, Vec<usize>);

/// Write cells from cell-major compressed h5 data into the cell-based binary.
///
/// Shared by the h5ad CSR and the 10x paths, which store the same layout: one
/// `indptr` run per cell over `data` and `indices`. A dedicated thread reads
/// the next [`H5_CSR_SLICE_CELLS`] cells from the h5 file (HDF5 decompression
/// is single-threaded) while the current slice is filtered, normalised,
/// serialised and lz4-compressed in parallel. Payloads are then appended in
/// cell order.
///
/// ### Params
///
/// * `file_path` - Path to the h5 file
/// * `data_path` - Dataset path of the stored values
/// * `indices_path` - Dataset path of the gene indices
/// * `indptr` - Per-cell offsets into `data` and `indices`
/// * `cells_to_keep` - File-local cells to write, in output order
/// * `gene_map` - Dense file-local to output gene map, see [`dense_index_map`]
/// * `cell_offset` - Output index of the first written cell
/// * `target_size` - Target size for the library normalisation
/// * `writer` - Cell-based writer to append to
/// * `cell_filter` - Drop the cells below `min_unique_genes` or
///   `min_lib_size` over the kept genes while writing, so the caller needs no
///   QC pass over the values. `None` writes every cell of `cells_to_keep`.
/// * `verbose` - Controls verbosity
///
/// ### Returns
///
/// `(nnz, lib_size, written)` per written cell, `written` the file-local
/// index of each.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_h5_cell_major_cells(
    file_path: &Path,
    data_path: &str,
    indices_path: &str,
    indptr: &[usize],
    cells_to_keep: &[usize],
    gene_map: &[u32],
    cell_offset: usize,
    target_size: f32,
    writer: &mut CellGeneSparseWriter,
    cell_filter: Option<&MinCellQuality>,
    verbose: bool,
) -> Result<WrittenCells, ScDataErrors> {
    let total_cells = cells_to_keep.len();
    let batches: Vec<&[usize]> = cells_to_keep.chunks(H5_CSR_SLICE_CELLS).collect();
    let num_batches = batches.len();

    let mut nnz = Vec::with_capacity(total_cells);
    let mut lib_size = Vec::with_capacity(total_cells);
    let mut written = Vec::with_capacity(total_cells);

    if verbose {
        println!(
            "  Processing {} cells in batches of {}...",
            total_cells.separate_with_underscores(),
            H5_CSR_SLICE_CELLS.separate_with_underscores()
        );
    }

    /// One read-ahead slice: offset of its first entry, values, gene indices.
    type Slice = (usize, Vec<f32>, Vec<u32>);

    std::thread::scope(|scope| -> Result<(), ScDataErrors> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<Slice, ScDataErrors>>(H5_READ_AHEAD);
        let batches_ref = &batches;

        scope.spawn(move || {
            let read_all = || -> Result<(), ScDataErrors> {
                let file = AnnFile::open(file_path)?;
                let data_rd = file.array(data_path)?;
                let indices_rd = file.array(indices_path)?;
                for batch in batches_ref {
                    let start = batch.iter().map(|&c| indptr[c]).min().unwrap_or(0);
                    let end = batch.iter().map(|&c| indptr[c + 1]).max().unwrap_or(0);
                    let slice = if start < end {
                        (
                            start,
                            data_rd.read(start..end)?,
                            indices_rd.read(start..end)?,
                        )
                    } else {
                        (start, Vec::new(), Vec::new())
                    };
                    // the builder only hangs up after an error of its own
                    if tx.send(Ok(slice)).is_err() {
                        return Ok(());
                    }
                }
                Ok(())
            };
            if let Err(e) = read_all() {
                let _ = tx.send(Err(e));
            }
        });

        let mut offset = 0;
        for (batch_idx, batch) in batches.iter().enumerate() {
            let (start, data, indices) = rx
                .recv()
                .expect("h5 reader thread sends one slice per batch or an error")?;

            // the same rule as the QC pass of the other paths: genes and
            // library over the kept genes, the library summed in f64
            let kept: Vec<usize> = match cell_filter {
                None => batch.to_vec(),
                Some(qc) => {
                    let pass: Vec<bool> = batch
                        .par_iter()
                        .map(|&old| {
                            let (mut genes, mut lib) = (0usize, 0.0f64);
                            for idx in indptr[old] - start..indptr[old + 1] - start {
                                if remap(gene_map, indices[idx] as usize).is_some() {
                                    genes += 1;
                                    lib += data[idx] as f64;
                                }
                            }
                            genes >= qc.min_unique_genes && lib >= qc.min_lib_size as f64
                        })
                        .collect();
                    batch
                        .iter()
                        .zip(pass)
                        .filter_map(|(&c, p)| p.then_some(c))
                        .collect()
                }
            };

            let built = kept
                .par_iter()
                .enumerate()
                .map_init(Vec::<(u32, u32)>::new, |buf, (k, &old)| {
                    buf.clear();
                    for idx in indptr[old] - start..indptr[old + 1] - start {
                        if let Some(new) = remap(gene_map, indices[idx] as usize) {
                            buf.push((new, raw_count(data[idx])?));
                        }
                    }
                    compress_cell_row(buf, cell_offset + offset + k, target_size, writer.format())
                })
                .collect::<Result<Vec<_>, ScDataErrors>>()?;

            let mut payloads = Vec::with_capacity(built.len());
            for (nnz_i, payload) in built {
                nnz.push(nnz_i);
                lib_size.push(payload.library_size);
                payloads.push(payload);
            }
            writer.write_compressed_cell_chunks(&payloads)?;
            offset += kept.len();
            written.extend_from_slice(&kept);

            if verbose
                && (batch_idx % (num_batches / 10).max(1) == 0 || batch_idx == num_batches - 1)
            {
                let seen = ((batch_idx + 1) * H5_CSR_SLICE_CELLS).min(total_cells);
                println!(
                    "  Processed {} / {} cells",
                    seen.separate_with_underscores(),
                    total_cells.separate_with_underscores()
                );
            }
        }
        Ok(())
    })?;

    Ok((nnz, lib_size, written))
}

/// Stream h5 CSR data directly to disk with batched reading
///
/// Memory stays bounded by a few slices of `H5_CSR_SLICE_CELLS` cells, see
/// `write_h5_cell_major_cells`.
///
/// ### Params
///
/// * `file_path` - Path to the h5ad file
/// * `bin_path` - Path to the to-be-written binary file for the cell data
/// * `quality` - Information on the which cells and genes to include after a
///   first pass of the file.
/// * `cell_qc` - Structure containing the information on which minimum criteria
///   cells and genes need to pass.
/// * `raw_slot` - Where to find the raw counts in the h5ad object, see
///   [RawDataSlot].
/// * `verbose` - Controls verbosity of the function
///
/// ### Returns
///
/// After writing, information on the CellQuality with cell and gene indices,
/// NNZ and lib size per gene.
pub fn write_h5_csr_streaming<P: AsRef<Path>>(
    file_path: P,
    bin_path: P,
    quality: &CellOnFileQuality,
    cell_qc: MinCellQuality,
    raw_slot: &RawDataSlot,
    verbose: bool,
) -> Result<CellQuality, ScDataErrors> {
    let indptr_raw = {
        let file = AnnFile::open(&file_path)?;
        file.indptr(raw_slot.get_indptr())?
    };

    let mut writer = CellGeneSparseWriter::new(
        bin_path,
        true,
        quality.cells_to_keep.len(),
        quality.genes_to_keep.len(),
        cell_qc.target_size,
    )?;

    let start_write = Instant::now();

    let (nnz, lib_size, _) = write_h5_cell_major_cells(
        file_path.as_ref(),
        raw_slot.get_data(),
        raw_slot.get_indices(),
        &indptr_raw,
        &quality.cells_to_keep,
        &dense_index_map(&quality.genes_to_keep),
        0,
        cell_qc.target_size,
        &mut writer,
        None,
        verbose,
    )?;

    writer.finalise()?;

    if verbose {
        println!("  Writing complete in {:.2?}", start_write.elapsed());
    }

    Ok(CellQuality {
        cell_indices: Vec::new(),
        gene_indices: Vec::new(),
        lib_size,
        nnz,
    })
}

/// QC and write a CSR h5ad in two passes, the values decompressed once.
///
/// Pass one reads only the gene indices to find the genes in at least
/// `min_cells` cells. Pass two is [`write_h5_cell_major_cells`] over every
/// cell, which drops the cells failing `min_unique_genes` or `min_lib_size`
/// over the kept genes as it writes. Same store and the same kept cells as
/// [`parse_h5_csr_quality`] followed by [`write_h5_csr_streaming`].
///
/// ### Params
///
/// * `file_path` - Path to the h5ad file
/// * `bin_path` - Path to the to-be-written binary file for the cell data
/// * `shape` - Tuple with `(no_cells, no_genes)`
/// * `cell_qc` - Minimum cell and gene quality
/// * `raw_slot` - Where to find the raw counts in the h5ad object, see
///   [RawDataSlot]
/// * `verbose` - Controls verbosity of the function
///
/// ### Returns
///
/// The kept cells and genes, and `(nnz, lib_size)` per written cell.
fn write_h5_csr_fused(
    file_path: &Path,
    bin_path: &Path,
    shape: (usize, usize),
    cell_qc: MinCellQuality,
    raw_slot: &RawDataSlot,
    verbose: bool,
) -> Result<(CellOnFileQuality, CellQuality), ScDataErrors> {
    let file = AnnFile::open(file_path)?;
    check_h5ad_is_raw(&file, raw_slot, None)?;
    let indptr = file.indptr(raw_slot.get_indptr())?;

    let pass_time = Instant::now();
    let indices_rd = file.array(raw_slot.get_indices())?;
    let gene_cells = csr_gene_cells(&indptr, shape.1, |r| indices_rd.read::<u32>(r))?;
    let genes_to_keep: Vec<usize> = (0..shape.1)
        .filter(|&g| gene_cells[g] >= cell_qc.min_cells)
        .collect();
    if verbose {
        println!(
            "  Gene pass: {} / {} genes in at least {} cells, {:.2?}",
            genes_to_keep.len().separate_with_underscores(),
            shape.1.separate_with_underscores(),
            cell_qc.min_cells,
            pass_time.elapsed()
        );
    }

    let write_time = Instant::now();
    let mut writer = CellGeneSparseWriter::new(
        bin_path,
        true,
        shape.0,
        genes_to_keep.len(),
        cell_qc.target_size,
    )?;
    let all_cells: Vec<usize> = (0..shape.0).collect();
    let (nnz, lib_size, cells_to_keep) = write_h5_cell_major_cells(
        file_path,
        raw_slot.get_data(),
        raw_slot.get_indices(),
        &indptr,
        &all_cells,
        &dense_index_map(&genes_to_keep),
        0,
        cell_qc.target_size,
        &mut writer,
        Some(&cell_qc),
        verbose,
    )?;
    writer.update_header_no_cells(cells_to_keep.len());
    writer.finalise()?;
    if verbose {
        println!("  Writing complete in {:.2?}", write_time.elapsed());
    }

    Ok((
        CellOnFileQuality::new(cells_to_keep, genes_to_keep),
        CellQuality {
            cell_indices: Vec::new(),
            gene_indices: Vec::new(),
            lib_size,
            nnz,
        },
    ))
}

/////////////////////////
// Special case: dense //
/////////////////////////

/// Error helper for unsupported `DENSE_COL`.
///
/// ### Returns
///
/// Returns an [ScDataErrors::UnsupportedH5adFormat]
pub fn dense_col_not_supported<T>() -> Result<T, ScDataErrors> {
    Err(ScDataErrors::UnsupportedH5adFormat(
        "dense_col ingestion is not yet implemented".to_string(),
    ))
}

/// First-pass QC scan for `DENSE_ROW` (cells-as-rows) storage.
///
/// Reads contiguous row-chunks in parallel; per chunk it tracks per-cell
/// `(lib_size, unique_genes)` and per-gene `nnz`. Applies the `MinCellQuality`
/// thresholds to produce a `CellOnFileQuality`.
///
/// ### Params
///
/// * `file_path` - Path to the h5ad file.
/// * `shape` - Array shape
/// * `raw_slot` - Where to find the raw counts in the h5ad object, see
///   [RawDataSlot].
/// * `cell_quality` - Information on the which cells and genes to include after
///   a first pass of the file.
/// * `verbose` - Controls verbosity of the function
///
/// ### Returns
///
/// The [CellOnFileQuality]
pub fn parse_h5_dense_row_quality<P: AsRef<Path>>(
    file_path: P,
    shape: (usize, usize),
    raw_slot: &RawDataSlot,
    cell_quality: &MinCellQuality,
    verbose: bool,
) -> Result<CellOnFileQuality, ScDataErrors> {
    let file_path = file_path.as_ref();

    if verbose {
        println!(
            "  Reading dense (row-major) matrix structure (shape: {} x {} )...",
            shape.0.separate_with_underscores(),
            shape.1.separate_with_underscores()
        );
    }

    {
        let file = AnnFile::open(file_path)?;
        check_h5ad_dense_is_raw(&file, raw_slot, None)?;
    }

    let chunk_starts: Vec<usize> = (0..shape.0).step_by(H5_SCAN_CHUNK).collect();
    let num_chunks = chunk_starts.len();

    if verbose {
        println!("First pass - gene expression statistics:");
    }

    let first_pass_time = Instant::now();
    let completed_chunks = Arc::new(AtomicUsize::new(0));
    let report_interval = (num_chunks / 10).max(1);

    // Pass 1: per-gene nnz across all cells
    let gene_counts: Vec<Vec<usize>> = chunk_starts
        .par_iter()
        .map(|&chunk_start| -> Result<Vec<usize>, ScDataErrors> {
            let mut local_counts = vec![0usize; shape.1];

            let file = AnnFile::open(file_path)?;

            let chunk_end = (chunk_start + H5_SCAN_CHUNK).min(shape.0);
            let block: Array2<f32> = file.read_2d::<f32>(
                raw_slot.get_dense_path(),
                chunk_start..chunk_end,
                0..shape.1,
            )?;

            for row in block.outer_iter() {
                for (gene_idx, &val) in row.iter().enumerate() {
                    if val != 0.0 {
                        local_counts[gene_idx] += 1;
                    }
                }
            }

            if verbose {
                let completed = completed_chunks.fetch_add(1, Ordering::Relaxed) + 1;
                if completed.is_multiple_of(report_interval) || completed == num_chunks {
                    let progress =
                        ((completed as f64 / num_chunks as f64 * 10.0).round() as usize) * 10;
                    println!(
                        "  Processed {}% of chunks ({}/{})",
                        progress, completed, num_chunks
                    );
                }
            }

            Ok(local_counts)
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut no_cells_exp_gene = vec![0usize; shape.1];
    for local_counts in gene_counts {
        for (i, c) in local_counts.into_iter().enumerate() {
            no_cells_exp_gene[i] += c;
        }
    }

    if verbose {
        let max_expr = no_cells_exp_gene.iter().max().unwrap_or(&0);
        let min_expr = no_cells_exp_gene.iter().min().unwrap_or(&0);
        let avg_expr = no_cells_exp_gene
            .iter()
            .sum::<usize>()
            .checked_div(shape.1)
            .unwrap_or(0);
        println!(
            "  Gene expression stats: min = {} | max = {} | avg = {} cells per gene",
            min_expr.separate_with_underscores(),
            max_expr.separate_with_underscores(),
            avg_expr.separate_with_underscores()
        );
    }

    let genes_to_keep: Vec<usize> = (0..shape.1)
        .filter(|&i| no_cells_exp_gene[i] >= cell_quality.min_cells)
        .collect();

    if verbose {
        println!("First pass done: {:.2?}", first_pass_time.elapsed());
        println!(
            "  Genes passing filter: {} / {}",
            genes_to_keep.len().separate_with_underscores(),
            shape.1.separate_with_underscores()
        );
        println!("Second pass - cell statistics over kept genes:");
    }

    let mut genes_to_keep_lookup = vec![false; shape.1];
    for &g in &genes_to_keep {
        genes_to_keep_lookup[g] = true;
    }

    let second_pass_time = Instant::now();
    let completed_chunks = Arc::new(AtomicUsize::new(0));

    // Pass 2: per-cell stats restricted to kept genes
    let cell_stats: Vec<(Vec<usize>, Vec<f32>)> = chunk_starts
        .par_iter()
        .map(
            |&chunk_start| -> Result<(Vec<usize>, Vec<f32>), ScDataErrors> {
                let chunk_end = (chunk_start + H5_SCAN_CHUNK).min(shape.0);
                let n = chunk_end - chunk_start;
                let mut local_unique = vec![0usize; n];
                let mut local_lib_size = vec![0.0f32; n];

                let file = AnnFile::open(file_path)?;

                let block: Array2<f32> = file.read_2d::<f32>(
                    raw_slot.get_dense_path(),
                    chunk_start..chunk_end,
                    0..shape.1,
                )?;

                for (local_row, row) in block.outer_iter().enumerate() {
                    for (gene_idx, &val) in row.iter().enumerate() {
                        if val != 0.0 && genes_to_keep_lookup[gene_idx] {
                            local_unique[local_row] += 1;
                            local_lib_size[local_row] += val;
                        }
                    }
                }

                if verbose {
                    let completed = completed_chunks.fetch_add(1, Ordering::Relaxed) + 1;
                    if completed.is_multiple_of(report_interval) || completed == num_chunks {
                        let progress =
                            ((completed as f64 / num_chunks as f64 * 10.0).round() as usize) * 10;
                        println!(
                            "  Processed {}% of chunks ({}/{})",
                            progress, completed, num_chunks
                        );
                    }
                }

                Ok((local_unique, local_lib_size))
            },
        )
        .collect::<Result<Vec<_>, _>>()?;

    let mut cell_unique_genes = vec![0usize; shape.0];
    let mut cell_lib_size = vec![0.0f32; shape.0];

    for (chunk_idx, (local_unique, local_lib)) in cell_stats.into_iter().enumerate() {
        let chunk_start = chunk_starts[chunk_idx];
        for (i, (u, l)) in local_unique.into_iter().zip(local_lib).enumerate() {
            cell_unique_genes[chunk_start + i] = u;
            cell_lib_size[chunk_start + i] = l;
        }
    }

    if verbose {
        let max_genes = cell_unique_genes.iter().max().unwrap_or(&0);
        let min_genes = cell_unique_genes.iter().min().unwrap_or(&0);
        let max_lib = cell_lib_size.iter().fold(0.0f32, |a, &b| a.max(b));
        let min_lib = cell_lib_size.iter().fold(f32::INFINITY, |a, &b| a.min(b));
        println!(
            "  Cell stats: genes per cell: min = {} | max = {}",
            min_genes.separate_with_underscores(),
            max_genes.separate_with_underscores()
        );
        println!(
            "  Cell stats: library size: min = {} | max = {}",
            min_lib, max_lib
        );
        println!("Second pass done: {:.2?}", second_pass_time.elapsed());
    }

    let cells_to_keep: Vec<usize> = (0..shape.0)
        .filter(|&i| {
            cell_unique_genes[i] >= cell_quality.min_unique_genes
                && cell_lib_size[i] >= cell_quality.min_lib_size as f32
        })
        .collect();

    let mut quality = CellOnFileQuality::new(cells_to_keep, genes_to_keep);
    quality.generate_maps_sets();
    Ok(quality)
}

/// Helper function that reads in full data from a dense, row-major (cells x
/// genes) h5ad file.
///
/// Mirrors [read_h5ad_x_data_csr] but reads contiguous row-blocks from the
/// dense dataset and filters non-zeros on the fly.
///
/// ### Params
///
/// * `file_path` - Path to the h5ad file.
/// * `quality` - Information on the which cells and genes to include after a
///   first pass of the file.
/// * `raw_slot` - Where to find the raw counts in the h5ad object, see
///   [RawDataSlot].
/// * `verbose` - Controls verbosity of the function.
///
/// ### Returns
///
/// The `CompressedSparseData2` with the counts stored as u32.
pub fn read_h5ad_x_data_dense_row<P: AsRef<Path>>(
    file_path: P,
    quality: &CellOnFileQuality,
    raw_slot: &RawDataSlot,
    verbose: bool,
) -> Result<CompressedSparseData2<u32>, ScDataErrors> {
    let file = AnnFile::open(file_path)?;
    let no_genes_total = file
        .shape(raw_slot.get_dense_path())?
        .get(1)
        .copied()
        .unwrap_or(0);

    let mut new_data: Vec<u32> = Vec::new();
    let mut new_indices: Vec<usize> = Vec::new();
    let mut new_indptr: Vec<usize> = Vec::with_capacity(quality.cells_to_keep.len() + 1);
    new_indptr.push(0);
    let gene_map = dense_index_map(&quality.genes_to_keep);

    let total_cells = quality.cells_to_keep.len();

    let start_write = Instant::now();

    if verbose {
        println!(
            "  Processing {} cells in chunks (dense row-major)...",
            total_cells.separate_with_underscores()
        );
    }

    for (chunk_idx, cell_chunk) in quality.cells_to_keep.chunks(H5_SLICE_SIZE).enumerate() {
        if verbose && chunk_idx % 100 == 0 {
            let processed = chunk_idx * H5_SLICE_SIZE;
            println!(
                "   Processed {} / {} cells",
                processed.min(total_cells).separate_with_underscores(),
                total_cells.separate_with_underscores()
            );
        }

        // `chunks` never yields an empty slice.
        let row_start = *cell_chunk
            .iter()
            .min()
            .expect("batch non-empty by construction");
        let row_end = *cell_chunk
            .iter()
            .max()
            .expect("batch non-empty by construction")
            + 1;
        let block = file.read_2d::<f32>(
            raw_slot.get_dense_path(),
            row_start..row_end,
            0..no_genes_total,
        )?;

        for &old_cell_idx in cell_chunk {
            let row = block.row(old_cell_idx - row_start);

            // Dense iteration already yields ascending gene_idx; no sort needed.
            for (gene_idx, &val) in row.iter().enumerate() {
                if val == 0.0 {
                    continue;
                }
                if let Some(new_gene_idx) = remap(&gene_map, gene_idx) {
                    new_data.push(raw_count(val)?);
                    new_indices.push(new_gene_idx as usize);
                }
            }

            new_indptr.push(new_data.len());
        }
    }

    let end_write = start_write.elapsed();

    if verbose {
        println!(
            "   Processed {} / {} cells (complete) in {:.2?}.",
            total_cells.separate_with_underscores(),
            total_cells.separate_with_underscores(),
            end_write
        );
    }

    let shape = (quality.genes_to_keep.len(), quality.cells_to_keep.len());

    Ok(CompressedSparseData2 {
        data: new_data,
        indices: new_indices.index_cast(),
        indptr: new_indptr.index_cast(),
        cs_type: CompressedSparseFormat::Csc,
        data_2: None::<Vec<u32>>,
        shape,
    })
}

/// Write the dense row-major h5 in a streaming fashion on disk
///
/// Iterates kept cells in row-chunks, scans non-zeros, drops entries pointing
/// at filtered genes, remaps gene indices via `quality.gene_old_to_new`, and
/// emits a `CsrCellChunk` per kept cell.
///
/// ### Params
///
/// * `file_path` - Path to the h5ad file
/// * `bin_path` - Path to the to-be-written binary file for the cell data
/// * `quality` - Information on the which cells and genes to include after a
///   first pass of the file.
/// * `cell_qc` - Structure containing the information on which minimum criteria
///   cells and genes need to pass.
/// * `raw_slot` - Where to find the raw counts in the h5ad object, see
///   [RawDataSlot].
/// * `verbose` - Controls verbosity of the function
///
/// ### Returns
///
/// The [CellQuality] or errors
pub fn write_h5_dense_row_streaming<P: AsRef<Path>>(
    file_path: P,
    bin_path: P,
    quality: &CellOnFileQuality,
    cell_qc: MinCellQuality,
    raw_slot: &RawDataSlot,
    verbose: bool,
) -> Result<CellQuality, ScDataErrors> {
    let file = AnnFile::open(&file_path)?;
    let no_genes_total = file
        .shape(raw_slot.get_dense_path())?
        .get(1)
        .copied()
        .unwrap_or(0);

    let mut writer = CellGeneSparseWriter::new(
        bin_path,
        true,
        quality.cells_to_keep.len(),
        quality.genes_to_keep.len(),
        cell_qc.target_size,
    )?;

    let mut lib_size = Vec::with_capacity(quality.cells_to_keep.len());
    let mut nnz = Vec::with_capacity(quality.cells_to_keep.len());

    let total_cells = quality.cells_to_keep.len();
    let num_batches = total_cells.div_ceil(H5_SLICE_SIZE);

    if verbose {
        println!(
            "  Processing {} cells in batches of {}...",
            total_cells.separate_with_underscores(),
            H5_SLICE_SIZE.separate_with_underscores()
        );
    }

    let start_write = Instant::now();

    let gene_map = dense_index_map(&quality.genes_to_keep);
    let mut offset = 0;

    for (batch_idx, cell_batch) in quality.cells_to_keep.chunks(H5_SLICE_SIZE).enumerate() {
        if verbose
            && (batch_idx.is_multiple_of((num_batches / 10).max(1)) || batch_idx == num_batches - 1)
        {
            let progress = ((batch_idx as f64 / num_batches as f64 * 10.0).round() as usize) * 10;
            let processed = (batch_idx + 1) * H5_SLICE_SIZE;
            println!(
                "  Processed {}% ({} / {} cells)",
                progress,
                processed.min(total_cells).separate_with_underscores(),
                total_cells.separate_with_underscores()
            );
        }

        // Batched read: span = [min(batch), max(batch)+1]. Kept cells should be
        // sorted (they came from an ordered scan), but be defensive.
        let row_start = *cell_batch
            .iter()
            .min()
            .expect("batch non-empty by construction");
        let row_end = *cell_batch
            .iter()
            .max()
            .expect("batch non-empty by construction")
            + 1;
        let block: Array2<f32> = file.read_2d::<f32>(
            raw_slot.get_dense_path(),
            row_start..row_end,
            0..no_genes_total,
        )?;

        let built = cell_batch
            .par_iter()
            .enumerate()
            .map_init(Vec::<(u32, u32)>::new, |buf, (k, &old_cell_idx)| {
                buf.clear();
                let row = block.row(old_cell_idx - row_start);
                for (gene_idx, &val) in row.iter().enumerate() {
                    if val != 0.0
                        && let Some(new_gene) = remap(&gene_map, gene_idx)
                    {
                        buf.push((new_gene, raw_count(val)?));
                    }
                }
                compress_cell_row(buf, offset + k, cell_qc.target_size, writer.format())
            })
            .collect::<Result<Vec<_>, ScDataErrors>>()?;

        let mut payloads = Vec::with_capacity(built.len());
        for (nnz_i, payload) in built {
            nnz.push(nnz_i);
            lib_size.push(payload.library_size);
            payloads.push(payload);
        }
        writer.write_compressed_cell_chunks(&payloads)?;
        offset += cell_batch.len();
    }

    writer.finalise()?;

    if verbose {
        println!("  Writing complete in {:.2?}", start_write.elapsed());
    }

    Ok(CellQuality {
        cell_indices: Vec::new(),
        gene_indices: Vec::new(),
        lib_size,
        nnz,
    })
}

////////////////////////////////////
// Special case: only norm counts //
////////////////////////////////////

//////////////////
// QC functions //
//////////////////

/// Get the cell quality data from a CSC file (with only normalised counts)
///
/// This is a specialised function that will deal with cases in which authors
/// only provide normalised counts.
///
/// ### Params
///
/// * `file_path` - Path to the h5ad file
/// * `shape` - Tuple with `(no_cells, no_genes)`.
/// * `lib_sizes` - Library size per cell/spot from the observations.
/// * `cell_quality` - Structure defining the minimum quality values that are
///   expected here.
/// * `verbose` - Controls verbosity of the function.
///
/// ### Returns
///
/// `CellOnFileQuality` structure that contains all of the information about
/// which cells and genes to include.
pub fn parse_h5_normalised_quality_csc<P: AsRef<Path>>(
    file_path: P,
    shape: (usize, usize),
    lib_sizes: &[f32],
    cell_quality: &MinCellQuality,
    verbose: bool,
) -> Result<CellOnFileQuality, ScDataErrors> {
    let file_path = file_path.as_ref();

    if verbose {
        println!(
            "  Reading CSC matrix structure (shape: {} x {})...",
            shape.0.separate_with_underscores(),
            shape.1.separate_with_underscores()
        );
    }

    let file = AnnFile::open(file_path)?;
    let indptr = file.indptr("X/indptr")?;

    // NNZ per gene is directly readable from indptr
    let no_cells_exp_gene: Vec<usize> = (0..shape.1).map(|i| indptr[i + 1] - indptr[i]).collect();

    let genes_to_keep: Vec<usize> = (0..shape.1)
        .filter(|&i| no_cells_exp_gene[i] >= cell_quality.min_cells)
        .collect();

    if verbose {
        println!(
            "  Genes passing filter: {} / {}",
            genes_to_keep.len().separate_with_underscores(),
            shape.1.separate_with_underscores()
        );
        println!("  Calculating unique genes per cell...");
    }

    // Still need unique genes per cell - requires scanning indices
    let mut cell_unique_genes = vec![0usize; shape.0];

    let indices_rd = file.array("X/indices")?;
    for gene_chunk in genes_to_keep.chunks(H5_SCAN_CHUNK) {
        let start_pos = gene_chunk.iter().map(|&g| indptr[g]).min().unwrap_or(0);
        let end_pos = gene_chunk.iter().map(|&g| indptr[g + 1]).max().unwrap_or(0);

        if start_pos >= end_pos {
            continue;
        }

        let chunk_indices: Vec<u32> = indices_rd.read(start_pos..end_pos)?;

        for &gene_idx in gene_chunk {
            let gene_start = indptr[gene_idx];
            let gene_end = indptr[gene_idx + 1];

            for idx in gene_start..gene_end {
                let local_idx = idx - start_pos;
                let cell_idx = chunk_indices[local_idx] as usize;
                if cell_idx < shape.0 {
                    cell_unique_genes[cell_idx] += 1;
                }
            }
        }
    }

    // QC using obs lib sizes, not summed X values
    let cells_to_keep: Vec<usize> = (0..shape.0)
        .filter(|&i| {
            cell_unique_genes[i] >= cell_quality.min_unique_genes
                && lib_sizes[i] >= cell_quality.min_lib_size as f32
        })
        .collect();

    if verbose {
        println!(
            "  Cells passing filter: {} / {}",
            cells_to_keep.len().separate_with_underscores(),
            shape.0.separate_with_underscores()
        );
    }

    let mut file_quality_data = CellOnFileQuality::new(cells_to_keep, genes_to_keep);
    file_quality_data.generate_maps_sets();

    Ok(file_quality_data)
}

/// Get the cell quality data from a CSR file (with only normalised counts)
///
/// This is a specialised function that will deal with cases in which authors
/// only provide normalised counts.
///
/// ### Params
///
/// * `file_path` - Path to the h5ad file
/// * `shape` - Tuple with `(no_cells, no_genes)`.
/// * `lib_sizes` - Library size per cell/spot from the observations.
/// * `cell_quality` - Structure defining the minimum quality values that are
///   expected here.
/// * `verbose` - Controls verbosity of the function.
///
/// ### Returns
///
/// `CellOnFileQuality` structure that contains all of the information about
/// which cells and genes to include.
pub fn parse_h5_normalised_quality_csr<P: AsRef<Path>>(
    file_path: P,
    shape: (usize, usize),
    lib_sizes: &[f32],
    cell_quality: &MinCellQuality,
    verbose: bool,
) -> Result<CellOnFileQuality, ScDataErrors> {
    let file_path = file_path.as_ref();

    if verbose {
        println!(
            "  Reading CSR matrix structure (shape: {} x {})...",
            shape.0.separate_with_underscores(),
            shape.1.separate_with_underscores()
        );
    }

    let file = AnnFile::open(file_path)?;
    let indptr = file.indptr("X/indptr")?;
    let indices_rd = file.array("X/indices")?;

    // Unique genes per cell is directly readable from indptr
    let cell_unique_genes: Vec<usize> = (0..shape.0).map(|i| indptr[i + 1] - indptr[i]).collect();

    // Still need cells-per-gene for gene filtering - requires scanning
    let mut no_cells_exp_gene = vec![0usize; shape.1];

    for chunk_start in (0..shape.0).step_by(H5_SCAN_CHUNK) {
        let chunk_end = (chunk_start + H5_SCAN_CHUNK).min(shape.0) - 1;
        let data_start = indptr[chunk_start];
        let data_end = indptr[chunk_end + 1];

        if data_start >= data_end {
            continue;
        }

        let chunk_indices: Vec<u32> = indices_rd.read(data_start..data_end)?;

        for cell_idx in chunk_start..=chunk_end {
            let cell_start = indptr[cell_idx] - data_start;
            let cell_end = indptr[cell_idx + 1] - data_start;
            for local_idx in cell_start..cell_end {
                let gene_idx = chunk_indices[local_idx] as usize;
                if gene_idx < shape.1 {
                    no_cells_exp_gene[gene_idx] += 1;
                }
            }
        }
    }

    let genes_to_keep: Vec<usize> = (0..shape.1)
        .filter(|&i| no_cells_exp_gene[i] >= cell_quality.min_cells)
        .collect();

    if verbose {
        println!(
            "  Genes passing filter: {} / {}",
            genes_to_keep.len().separate_with_underscores(),
            shape.1.separate_with_underscores()
        );
    }

    // QC using obs lib sizes, not summed X values
    let cells_to_keep: Vec<usize> = (0..shape.0)
        .filter(|&i| {
            cell_unique_genes[i] >= cell_quality.min_unique_genes
                && lib_sizes[i] >= cell_quality.min_lib_size as f32
        })
        .collect();

    if verbose {
        println!(
            "  Cells passing filter: {} / {}",
            cells_to_keep.len().separate_with_underscores(),
            shape.0.separate_with_underscores()
        );
    }

    let mut file_quality_data = CellOnFileQuality::new(cells_to_keep, genes_to_keep);
    file_quality_data.generate_maps_sets();

    Ok(file_quality_data)
}

////////////////////////////
// Reconstruction helpers //
////////////////////////////

/// How far a rebuilt count may sit from a whole number: the absolute part
/// covers small counts, the relative part the `f32` rounding of large ones.
const NORM_COUNT_TOL: (f32, f32) = (0.05, 1e-4);

/// Low mantissa bits an `f32` widened from an `f16` leaves at zero.
const F16_ZERO_BITS: u32 = (1 << 13) - 1;

/// Largest rounding error of an `f16`, relative to the power of two below the
/// value.
const F16_HALF_ULP: f32 = 1.0 / 2048.0;

/// Largest count that rebuilds to the unit from an `f16` norm.
const F16_EXACT_COUNT: u32 = 100;

/// Largest count that rebuilds to the unit from an `f32` norm.
const F32_EXACT_COUNT: u32 = 10_000;

/// Whether a norm may have been stored as `f16`, as older stores and some
/// exports do
///
/// ### Params
///
/// * `norm_val` - The normalised count
///
/// ### Returns
///
/// `true` when the value has no more precision than an `f16`.
#[inline(always)]
fn is_half_precision(norm_val: f32) -> bool {
    norm_val.to_bits() & F16_ZERO_BITS == 0
}

/// Reconstruct a raw integer count from a log1p-normalised value
///
/// Reverses: norm = ln1p(x / lib_size * target_size)
///
/// A norm that went through `f16` only places a large count to within a few
/// tenths, and above a few hundred not to the unit, so the tolerance follows
/// its rounding error and the nearest count is taken.
///
/// ### Params
///
/// * `norm_val` - The normalised count
/// * `lib_size` - The library size
/// * `target_size` - The target size the authors chose
///
/// ### Returns
///
/// The reconstructed count, or [`ScDataErrors::InvalidArgument`] when the
/// inputs do not give a whole, non-negative number.
#[inline(always)]
fn reconstruct_raw_count(
    norm_val: f32,
    lib_size: f32,
    target_size: f32,
) -> Result<u32, ScDataErrors> {
    if norm_val == 0.0 {
        return Ok(0);
    }
    let x = norm_val.exp_m1() * lib_size / target_size;
    let count = x.round();
    let mut tol = NORM_COUNT_TOL.0.max(NORM_COUNT_TOL.1 * count);
    if is_half_precision(norm_val) {
        let power_of_two = f32::from_bits(norm_val.to_bits() & f32::INFINITY.to_bits());
        tol += (x + lib_size / target_size) * (power_of_two * F16_HALF_ULP).exp_m1();
    }
    // a stored value is at least one count
    if norm_val > 0.0 && lib_size > 0.0 && count >= 1.0 && (x - count).abs() <= tol {
        raw_count(count)
    } else {
        Err(ScDataErrors::InvalidArgument(format!(
            "normalised value {norm_val} does not rebuild into a whole count (got {x}) with \
             target_size {target_size} and size {lib_size}; check target_size, the size column and \
             that X holds log1p(count / size * target_size)"
        )))
    }
}

/// Fold a rebuilt count into the common divisor of all counts so far.
///
/// Counts too large to rebuild to the unit are left out.
///
/// ### Params
///
/// * `divisor` - Common divisor so far, `0` before the first count
/// * `count` - The rebuilt count
/// * `norm_val` - The norm it was rebuilt from
///
/// ### Returns
///
/// The new common divisor.
fn fold_divisor(divisor: u32, count: u32, norm_val: f32) -> u32 {
    let exact = if is_half_precision(norm_val) {
        F16_EXACT_COUNT
    } else {
        F32_EXACT_COUNT
    };
    if count > exact {
        divisor
    } else {
        common_divisor(divisor, count)
    }
}

/// Greatest common divisor, with `0` as the neutral element.
///
/// ### Params
///
/// * `a` - First number
/// * `b` - Second number
///
/// ### Returns
///
/// The greatest common divisor.
fn common_divisor(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Refuse rebuilt counts that are all multiples of one number.
///
/// A target size a power of ten too small still gives whole numbers, but every
/// count is then a multiple of ten, while real counts hold ones.
///
/// ### Params
///
/// * `divisor` - Common divisor of the counts, see [`fold_divisor`]
/// * `nnz` - Rebuilt counts per cell
///
/// ### Returns
///
/// `Ok(())`, or [`ScDataErrors::InvalidArgument`].
fn check_common_divisor(divisor: u32, nnz: &[usize]) -> Result<(), ScDataErrors> {
    if divisor == 1 || nnz.iter().all(|&n| n == 0) {
        return Ok(());
    }
    let what = if divisor == 0 {
        "far too large".to_string()
    } else {
        format!("all multiples of {divisor}")
    };
    Err(ScDataErrors::InvalidArgument(format!(
        "the rebuilt counts are {what}; check target_size and the size column"
    )))
}

/// Reconstruct raw counts from normalised CSR data and write to binary
///
/// Specialised function that deals with cases where authors only provide
/// normalised counts
///
/// ### Params
///
/// * `file_path` - Path to the h5ad file.
/// * `bin_path` - Path to the binary file.
/// * `quality` - The quality reference.
/// * `lib_sizes` - Vector of library sizes for reconstructing the raw counts.
/// * `target_size` - The target size the authors chose.
/// * `cell_qc` - MinCellQc parameters you wish to apply
/// * `verbose` - Controls verbosity of the function
///
/// ### Returns
///
/// `CellQuality` structure
fn reconstruct_and_write_csr<P: AsRef<Path>>(
    file_path: P,
    bin_path: P,
    quality: &CellOnFileQuality,
    lib_sizes: &[f32],
    target_size: f32,
    cell_qc: &MinCellQuality,
    verbose: bool,
) -> Result<CellQuality, ScDataErrors> {
    let file = AnnFile::open(file_path)?;
    let data_rd = file.array("X/data")?;
    let indices_rd = file.array("X/indices")?;
    let indptr_raw = file.indptr("X/indptr")?;

    let mut writer = CellGeneSparseWriter::new(
        bin_path,
        true,
        quality.cells_to_keep.len(),
        quality.genes_to_keep.len(),
        // the norm layer is rebuilt at our target, not the authors' one
        cell_qc.target_size,
    )?;

    let mut lib_size_out = Vec::with_capacity(quality.cells_to_keep.len());
    let mut nnz_out = Vec::with_capacity(quality.cells_to_keep.len());
    let mut divisor = 0;

    let total_cells = quality.cells_to_keep.len();
    // (gene_index, raw_count) - gene index as usize, count as u32
    let gene_map = dense_index_map(&quality.genes_to_keep);
    for (batch_idx, cell_batch) in quality.cells_to_keep.chunks(H5_SLICE_SIZE).enumerate() {
        if verbose && batch_idx % 10 == 0 {
            let processed = (batch_idx * H5_SLICE_SIZE).min(total_cells);
            println!(
                "   Processed {} / {} cells",
                processed.separate_with_underscores(),
                total_cells.separate_with_underscores()
            );
        }

        let start_pos = cell_batch.iter().map(|&c| indptr_raw[c]).min().unwrap_or(0);
        let end_pos = cell_batch
            .iter()
            .map(|&c| indptr_raw[c + 1])
            .max()
            .unwrap_or(0);

        // an all-empty batch has nothing to read; every cell range is empty
        let (chunk_data, chunk_indices): (Vec<f32>, Vec<u32>) = if start_pos >= end_pos {
            (Vec::new(), Vec::new())
        } else {
            (
                data_rd.read(start_pos..end_pos)?,
                indices_rd.read(start_pos..end_pos)?,
            )
        };

        let (mut rows, divisors): (Vec<_>, Vec<u32>) = cell_batch
            .par_iter()
            .map(|&old_cell_idx| {
                let cell_start = indptr_raw[old_cell_idx];
                let cell_end = indptr_raw[old_cell_idx + 1];
                let lib_size = lib_sizes[old_cell_idx];

                // (gene_index, raw_count)
                let mut cell_data: Vec<(u32, u32)> = Vec::new();
                let mut divisor = 0;
                for idx in cell_start..cell_end {
                    let local_idx = idx - start_pos;
                    let old_gene_idx = chunk_indices[local_idx] as usize;

                    if let Some(new_gene_idx) = remap(&gene_map, old_gene_idx) {
                        let norm_val = chunk_data[local_idx];
                        let count = reconstruct_raw_count(norm_val, lib_size, target_size)?;
                        if count > 0 {
                            divisor = fold_divisor(divisor, count, norm_val);
                            cell_data.push((new_gene_idx, count));
                        }
                    }
                }

                Ok((cell_data, divisor))
            })
            .collect::<Result<Vec<_>, ScDataErrors>>()?
            .into_iter()
            .unzip();
        divisor = divisors.into_iter().fold(divisor, common_divisor);

        // kept cells are stored under their position in `cells_to_keep`
        let (nnz_batch, lib_batch) =
            write_cell_rows(&mut rows, nnz_out.len(), cell_qc.target_size, &mut writer)?;
        nnz_out.extend(nnz_batch);
        lib_size_out.extend(lib_batch);
    }
    check_common_divisor(divisor, &nnz_out)?;

    writer.finalise()?;

    Ok(CellQuality {
        cell_indices: Vec::new(),
        gene_indices: Vec::new(),
        lib_size: lib_size_out,
        nnz: nnz_out,
    })
}

/// Reconstruct raw counts from normalised CSC data and write to binary
///
/// Specialised function that deals with cases where authors only provide
/// normalised counts
///
/// ### Params
///
/// * `file_path` - Path to the h5ad file.
/// * `bin_path` - Path to the binary file.
/// * `quality` - The quality reference.
/// * `lib_sizes` - Vector of library sizes for reconstructing the raw counts.
/// * `target_size` - The target size the authors chose.
/// * `cell_qc` - MinCellQc parameters you wish to apply
/// * `verbose` - Controls verbosity of the function
///
/// ### Returns
///
/// `CellQuality` structure
fn reconstruct_and_write_csc<P: AsRef<Path>>(
    file_path: P,
    bin_path: P,
    quality: &CellOnFileQuality,
    lib_sizes: &[f32],
    target_size: f32,
    cell_qc: &MinCellQuality,
    verbose: bool,
) -> Result<CellQuality, ScDataErrors> {
    let file = AnnFile::open(file_path)?;
    let data_rd = file.array("X/data")?;
    let indices_rd = file.array("X/indices")?;
    let indptr_raw = file.indptr("X/indptr")?;

    // Accumulate per-cell data in memory - necessary for CSR output
    // (gene_index, raw_count) - gene index as u32 to support >65k features
    let mut cell_data: Vec<Vec<(u32, u32)>> = vec![Vec::new(); quality.cells_to_keep.len()];
    let mut divisor = 0;
    let cell_map = dense_index_map(&quality.cells_to_keep);

    let total_genes = quality.genes_to_keep.len();

    for (chunk_idx, gene_chunk) in quality.genes_to_keep.chunks(H5_GENE_CHUNK).enumerate() {
        if verbose && chunk_idx % 10 == 0 {
            let processed = (chunk_idx * H5_GENE_CHUNK).min(total_genes);
            println!(
                "   Processed {} / {} genes",
                processed.separate_with_underscores(),
                total_genes.separate_with_underscores()
            );
        }

        let start_pos = gene_chunk.iter().map(|&g| indptr_raw[g]).min().unwrap_or(0);
        let end_pos = gene_chunk
            .iter()
            .map(|&g| indptr_raw[g + 1])
            .max()
            .unwrap_or(0);

        if start_pos >= end_pos {
            continue;
        }

        let chunk_data: Vec<f32> = data_rd.read(start_pos..end_pos)?;
        let chunk_indices: Vec<u32> = indices_rd.read(start_pos..end_pos)?;

        for &gene_idx in gene_chunk {
            let new_gene_idx = quality.gene_old_to_new[&gene_idx] as u32;
            let gene_start = indptr_raw[gene_idx];
            let gene_end = indptr_raw[gene_idx + 1];

            for idx in gene_start..gene_end {
                let local_idx = idx - start_pos;
                let old_cell_idx = chunk_indices[local_idx] as usize;

                if let Some(new_cell_idx) = remap(&cell_map, old_cell_idx) {
                    let norm_val = chunk_data[local_idx];
                    let lib_size = lib_sizes[old_cell_idx];
                    let count = reconstruct_raw_count(norm_val, lib_size, target_size)?;
                    if count > 0 {
                        divisor = fold_divisor(divisor, count, norm_val);
                        cell_data[new_cell_idx as usize].push((new_gene_idx, count));
                    }
                }
            }
        }
    }

    if verbose {
        println!(
            "   Processed {} / {} genes (complete)",
            total_genes.separate_with_underscores(),
            total_genes.separate_with_underscores()
        );
        println!(
            "  Writing {} cells to disk...",
            quality.cells_to_keep.len().separate_with_underscores()
        );
    }

    let nnz: Vec<usize> = cell_data.iter().map(Vec::len).collect();
    check_common_divisor(divisor, &nnz)?;

    let mut writer = CellGeneSparseWriter::new(
        bin_path,
        true,
        quality.cells_to_keep.len(),
        quality.genes_to_keep.len(),
        // the norm layer is rebuilt at our target, not the authors' one
        cell_qc.target_size,
    )?;
    let (nnz_out, lib_size_out) =
        write_cell_rows(&mut cell_data, 0, cell_qc.target_size, &mut writer)?;

    writer.finalise()?;

    Ok(CellQuality {
        cell_indices: Vec::new(),
        gene_indices: Vec::new(),
        lib_size: lib_size_out,
        nnz: nnz_out,
    })
}

/// Library sizes for the QC when the size column may hold size factors.
///
/// Sums the rebuilt counts of every cell and takes the column where it is
/// larger: a true library size also covers genes missing from `X`.
///
/// ### Params
///
/// * `file` - The open h5ad file
/// * `format` - Layout of `X`
/// * `sizes` - The size column, for a target size of 1
///
/// ### Returns
///
/// One library size per cell.
fn rebuilt_library_sizes(
    file: &AnnFile,
    format: CompressedSparseFormat,
    sizes: &[f32],
) -> Result<Vec<f32>, ScDataErrors> {
    let indptr = file.indptr("X/indptr")?;
    let data_rd = file.array("X/data")?;
    let indices_rd = file.array("X/indices")?;
    let mut sums = vec![0f64; sizes.len()];

    let n_major = indptr.len() - 1;
    for start in (0..n_major).step_by(H5_SCAN_CHUNK) {
        let end = (start + H5_SCAN_CHUNK).min(n_major);
        let (from, to) = (indptr[start], indptr[end]);
        if from >= to {
            continue;
        }
        let data: Vec<f32> = data_rd.read(from..to)?;
        match format {
            CompressedSparseFormat::Csr => {
                for cell in start..end {
                    let row = &data[indptr[cell] - from..indptr[cell + 1] - from];
                    sums[cell] += row.iter().map(|&x| (x as f64).exp_m1()).sum::<f64>();
                }
            }
            CompressedSparseFormat::Csc => {
                let cells: Vec<u32> = indices_rd.read(from..to)?;
                for (&cell, &x) in cells.iter().zip(&data) {
                    if let Some(sum) = sums.get_mut(cell as usize) {
                        *sum += (x as f64).exp_m1();
                    }
                }
            }
        }
    }

    Ok(sizes
        .iter()
        .zip(sums)
        .map(|(&size, sum)| size.max((sum * size as f64).round() as f32))
        .collect())
}

/// Writes h5ad normalised counts to disk by reconstructing raw counts
///
/// For datasets where only normalised counts are available in X, this function
/// reads the library sizes from an obs column, reverses the normalisation to
/// reconstruct integer counts, and writes them in the standard binary format.
///
/// Assumes normalisation was: norm = ln1p(x / lib_size * target_size). With size
/// factors in the column in place of library sizes, `target_size` is 1.
///
/// Reconstruction: x = round(expm1(norm) * lib_size / target_size)
///
/// ### Params
///
/// * `h5_path` - Path to the h5ad file
/// * `bin_path` - Path to the binary file to write to
/// * `cs_type` - Storage format of X: "csc" or "csr"
/// * `no_cells` - Total number of observations
/// * `no_genes` - Total number of variables
/// * `obs_lib_size_col` - Name of the obs column containing total counts per cell
/// * `target_size` - Target size used in the original normalisation (e.g. 1e4)
/// * `cell_quality` - Minimum QC thresholds
/// * `verbose` - Controls verbosity
///
/// ### Returns
///
/// A tuple of `(no_cells_kept, no_genes_kept, CellQuality)`
#[allow(clippy::too_many_arguments)]
pub fn write_h5_normalised_counts<P: AsRef<Path>>(
    h5_path: P,
    bin_path: P,
    cs_type: &str,
    no_cells: usize,
    no_genes: usize,
    obs_lib_size_col: &str,
    target_size: f32,
    cell_quality: MinCellQuality,
    verbose: bool,
) -> Result<(usize, usize, CellQuality), ScDataErrors> {
    if verbose {
        println!(
            "Step 1/4: Reading library sizes from obs/{}...",
            obs_lib_size_col
        );
    }

    let file_format = parse_compressed_sparse_format(cs_type)
        .ok_or_else(|| ScDataErrors::UnknownSparseFormat(cs_type.to_string()))?;

    let file = AnnFile::open(h5_path.as_ref())?;
    let lib_size_path = format!("obs/{}", obs_lib_size_col);

    if let Some(h5) = file.h5() {
        check_h5_filters(h5, &[&lib_size_path, "X/data", "X/indices", "X/indptr"])?;
    }

    if file.node(&lib_size_path) != Some(NodeKind::Array) {
        return Err(ScDataErrors::ObsColumnMissing(obs_lib_size_col.to_string()));
    }
    let lib_sizes_raw: Vec<f32> = file.read_1d(&lib_size_path)?;

    if lib_sizes_raw.len() != no_cells {
        return Err(ScDataErrors::LibSizeLengthMismatch {
            expected: no_cells,
            found: lib_sizes_raw.len(),
        });
    }

    if verbose {
        let max_lib = lib_sizes_raw.iter().cloned().fold(0.0f32, f32::max);
        let min_lib = lib_sizes_raw.iter().cloned().fold(f32::INFINITY, f32::min);
        println!(
            "  Library sizes: min = {:.0} | max = {:.0}",
            min_lib, max_lib
        );
    }

    if verbose {
        println!("Step 2/4: Calculating QC metrics...");
    }

    // size factors say nothing about the depth of a cell
    let qc_sizes = if target_size == 1.0 {
        rebuilt_library_sizes(&file, file_format, &lib_sizes_raw)?
    } else {
        lib_sizes_raw.clone()
    };

    let file_quality = match file_format {
        CompressedSparseFormat::Csc => parse_h5_normalised_quality_csc(
            &h5_path,
            (no_cells, no_genes),
            &qc_sizes,
            &cell_quality,
            verbose,
        )?,
        CompressedSparseFormat::Csr => parse_h5_normalised_quality_csr(
            &h5_path,
            (no_cells, no_genes),
            &qc_sizes,
            &cell_quality,
            verbose,
        )?,
    };

    if verbose {
        println!("Step 3/4: QC results:");
        println!(
            "  Genes passing QC: {} / {}",
            file_quality.genes_to_keep.len().separate_with_underscores(),
            no_genes.separate_with_underscores()
        );
        println!(
            "  Cells passing QC: {} / {}",
            file_quality.cells_to_keep.len().separate_with_underscores(),
            no_cells.separate_with_underscores()
        );
        println!("Step 4/4: Reconstructing raw counts and writing to binary format...");
    }

    let mut cell_qc = match file_format {
        CompressedSparseFormat::Csc => reconstruct_and_write_csc(
            &h5_path,
            &bin_path,
            &file_quality,
            &lib_sizes_raw,
            target_size,
            &cell_quality,
            verbose,
        )?,
        CompressedSparseFormat::Csr => reconstruct_and_write_csr(
            &h5_path,
            &bin_path,
            &file_quality,
            &lib_sizes_raw,
            target_size,
            &cell_quality,
            verbose,
        )?,
    };

    cell_qc.set_cell_indices(&file_quality.cells_to_keep);
    cell_qc.set_gene_indices(&file_quality.genes_to_keep);

    Ok((
        file_quality.cells_to_keep.len(),
        file_quality.genes_to_keep.len(),
        cell_qc,
    ))
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h5::h5ad_multifile::{H5adFileTask, multi_h5ad_to_file};
    use hdf5::File;
    use tempfile::NamedTempFile;

    #[test]
    fn test_read_indptr_past_u32() {
        let path = NamedTempFile::with_suffix(".h5").unwrap().into_temp_path();
        let big = [0i64, 5_000_000_000, 5_000_000_007];
        {
            let file = File::create(&path).unwrap();
            file.new_dataset_builder()
                .with_data(&big)
                .create("indptr")
                .unwrap();
        }
        let got = AnnFile::open(&path).unwrap().indptr("indptr");
        assert_eq!(got.unwrap(), vec![0, 5_000_000_000, 5_000_000_007]);
    }

    #[test]
    fn test_raw_check_fewer_values_than_n_check() {
        let path = NamedTempFile::with_suffix(".h5").unwrap().into_temp_path();
        {
            let file = File::create(&path).unwrap();
            let x = file.create_group("X").unwrap();
            x.new_dataset_builder()
                .with_data(&[1.0f32, 2.0, 3.0])
                .create("data")
                .unwrap();
        }
        let file = AnnFile::open(&path).unwrap();
        let res = check_h5ad_is_raw(&file, &RawDataSlot::DataX, None);
        assert!(res.is_ok());
    }

    /// Cells in the CSC transpose fixture.
    const CSC_TEST_CELLS: usize = 300;
    /// Genes in the CSC transpose fixture.
    const CSC_TEST_GENES: usize = 40;

    /// Seeded dense count matrix, cells x genes, with sparse and empty cells.
    ///
    /// ### Returns
    ///
    /// `dense[cell][gene]` counts.
    fn csc_test_dense() -> Vec<Vec<u32>> {
        let mut state = 0x5EED_CAFEu64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) as u32
        };
        (0..CSC_TEST_CELLS)
            .map(|cell| {
                (0..CSC_TEST_GENES)
                    .map(|gene| {
                        if cell % 17 == 0 || gene % 13 == 0 || next() % 3 != 0 {
                            0
                        } else {
                            next() % 50 + 1
                        }
                    })
                    .collect()
            })
            .collect()
    }

    /// Write the dense matrix as a CSR or CSC `X` group.
    ///
    /// ### Params
    ///
    /// * `path` - Output file
    /// * `dense` - `dense[cell][gene]` counts
    /// * `csc` - Write CSC rather than CSR
    fn write_sparse_h5ad(path: &Path, dense: &[Vec<u32>], csc: bool) {
        let (outer, inner) = if csc {
            (CSC_TEST_GENES, CSC_TEST_CELLS)
        } else {
            (CSC_TEST_CELLS, CSC_TEST_GENES)
        };
        let mut data = Vec::new();
        let mut indices = Vec::new();
        let mut indptr = vec![0i32];
        for o in 0..outer {
            for i in 0..inner {
                let v = if csc { dense[i][o] } else { dense[o][i] };
                if v > 0 {
                    data.push(v as f32);
                    indices.push(i as i32);
                }
            }
            indptr.push(data.len() as i32);
        }
        let file = File::create(path).unwrap();
        let x = file.create_group("X").unwrap();
        x.new_dataset_builder()
            .with_data(&data)
            .create("data")
            .unwrap();
        x.new_dataset_builder()
            .with_data(&indices)
            .create("indices")
            .unwrap();
        x.new_dataset_builder()
            .with_data(&indptr)
            .create("indptr")
            .unwrap();
    }

    /// QC that drops some cells and genes of [`csc_test_dense`].
    ///
    /// ### Returns
    ///
    /// The thresholds.
    fn csc_test_qc() -> MinCellQuality {
        MinCellQuality {
            min_unique_genes: 2,
            min_lib_size: 10,
            min_cells: 3,
            target_size: 1e4,
        }
    }

    /// Stream the dense matrix through `stream_h5_counts` and return the
    /// cell file's bytes.
    ///
    /// ### Params
    ///
    /// * `csc` - Write the h5ad as CSC rather than CSR
    /// * `max_nnz` - Budget of the CSC transpose
    ///
    /// ### Returns
    ///
    /// The bytes of the written cell file.
    fn ingest_bytes(csc: bool, max_nnz: Option<usize>) -> Vec<u8> {
        let dir = tempfile::tempdir().unwrap();
        let h5 = dir.path().join("counts.h5ad");
        let bin = dir.path().join("counts.bin");
        write_sparse_h5ad(&h5, &csc_test_dense(), csc);
        let res = stream_h5_counts(
            &h5,
            &bin,
            if csc { "csc" } else { "csr" },
            CSC_TEST_CELLS,
            CSC_TEST_GENES,
            csc_test_qc(),
            RawDataSlot::DataX,
            max_nnz,
            false,
        );
        res.unwrap();
        std::fs::read(&bin).unwrap()
    }

    /// CSC input gives the same store bytes in one pass, in phases and as CSR.
    #[test]
    fn test_csc_transpose_phases_byte_identical() {
        let budget = 300;
        let h5 = NamedTempFile::with_suffix(".h5ad")
            .unwrap()
            .into_temp_path();
        write_sparse_h5ad(&h5, &csc_test_dense(), true);
        let quality = parse_h5_csc_quality(
            &h5,
            (CSC_TEST_CELLS, CSC_TEST_GENES),
            &RawDataSlot::DataX,
            &csc_test_qc(),
            false,
        );
        let quality = quality.unwrap();
        assert!(quality.cells_to_keep.len() < CSC_TEST_CELLS);
        assert!(quality.genes_to_keep.len() < CSC_TEST_GENES);
        assert!(plan_nnz_ranges(&quality.cell_nnz, Some(budget)).len() >= 3);

        let single = ingest_bytes(true, None);
        let phased = ingest_bytes(true, Some(budget));
        let csr = ingest_bytes(false, None);
        assert_eq!(single, phased);
        assert_eq!(single, csr);
    }

    /// `raw_count` accepts whole non-negative values and refuses the rest.
    #[test]
    fn test_raw_count_takes_only_whole_non_negative_numbers() {
        for (x, n) in [(0.0, 0), (-0.0, 0), (7.0, 7), (70_000.0, 70_000)] {
            assert_eq!(raw_count(x).unwrap(), n);
        }
        for x in [0.5, -1.0, f32::NAN, f32::INFINITY, 5e9] {
            assert!(
                matches!(raw_count(x), Err(ScDataErrors::NotRawCounts)),
                "{x}"
            );
        }
    }

    /// [`csc_test_dense`] as `f32`, with one value halved far past the sample
    /// the up-front raw check looks at.
    ///
    /// ### Params
    ///
    /// * `path` - Output file
    /// * `format` - `"csr"`, `"csc"` or `"dense_row"`
    fn write_fractional_h5ad(path: &Path, format: &str) {
        let dense = csc_test_dense();
        if format == "dense_row" {
            let mut x = Array2::<f32>::zeros((CSC_TEST_CELLS, CSC_TEST_GENES));
            for ((c, g), v) in x.indexed_iter_mut() {
                *v = dense[c][g] as f32;
            }
            let v = x.iter_mut().filter(|v| **v > 0.0).nth(500).unwrap();
            *v += 0.5;
            let file = File::create(path).unwrap();
            file.new_dataset_builder()
                .with_data(&x)
                .create("X")
                .unwrap();
        } else {
            write_sparse_h5ad(path, &dense, format == "csc");
            let file = File::open_rw(path).unwrap();
            let ds = file.dataset("X/data").unwrap();
            let mut data = ds.read_raw::<f32>().unwrap();
            data[500] += 0.5;
            ds.write(&data).unwrap();
        }
    }

    /// A fraction the up-front check misses is still refused, in every layout.
    #[test]
    fn test_fractional_count_past_the_sample_is_refused_on_every_h5ad_path() {
        let dir = tempfile::tempdir().unwrap();
        let bin = dir.path().join("counts.bin");
        for format in ["csr", "csc", "dense_row"] {
            let h5 = dir.path().join(format!("{format}.h5ad"));
            write_fractional_h5ad(&h5, format);
            let streamed = stream_h5_counts(
                &h5,
                &bin,
                format,
                CSC_TEST_CELLS,
                CSC_TEST_GENES,
                csc_test_qc(),
                RawDataSlot::DataX,
                None,
                false,
            );
            let loaded = write_h5_counts(
                &h5,
                &bin,
                format,
                CSC_TEST_CELLS,
                CSC_TEST_GENES,
                csc_test_qc(),
                RawDataSlot::DataX,
                false,
            );
            let task = H5adFileTask {
                exp_id: "a".into(),
                h5_path: h5.to_str().unwrap().into(),
                cs_type: parse_h5ad_format(format).unwrap(),
                no_cells: CSC_TEST_CELLS,
                no_genes: CSC_TEST_GENES,
                gene_local_to_universe: (0..CSC_TEST_GENES).map(Some).collect(),
                raw_slot: RawDataSlot::DataX,
            };
            let multi = multi_h5ad_to_file(&[task], &bin, CSC_TEST_GENES, &csc_test_qc(), false);
            for (path, err) in [
                ("stream", streamed.err()),
                ("in memory", loaded.err()),
                ("multi", multi.err()),
            ] {
                assert!(
                    matches!(err, Some(ScDataErrors::NotRawCounts)),
                    "{format} {path}: {err:?}"
                );
            }
        }
    }

    /// Write [`csc_test_dense`] log-normalised to `1e4` in `X`, with the
    /// library sizes in `obs/total` and the size factors in `obs/size_factor`.
    ///
    /// ### Params
    ///
    /// * `path` - Output file
    /// * `csc` - Write CSC rather than CSR
    fn write_norm_h5ad(path: &Path, csc: bool) {
        let dense = csc_test_dense();
        write_sparse_h5ad(path, &dense, csc);
        let lib: Vec<f32> = dense.iter().map(|c| c.iter().sum::<u32>() as f32).collect();
        let file = File::open_rw(path).unwrap();
        let ds = file.dataset("X/data").unwrap();
        let indices = file
            .dataset("X/indices")
            .unwrap()
            .read_raw::<i32>()
            .unwrap();
        let indptr = file.dataset("X/indptr").unwrap().read_raw::<i32>().unwrap();
        let mut data = ds.read_raw::<f32>().unwrap();
        for (o, w) in indptr.windows(2).enumerate() {
            for k in w[0] as usize..w[1] as usize {
                let cell = if csc { indices[k] as usize } else { o };
                data[k] = (data[k] / lib[cell] * 1e4).ln_1p();
            }
        }
        ds.write(&data).unwrap();
        let obs = file.create_group("obs").unwrap();
        obs.new_dataset_builder()
            .with_data(&lib)
            .create("total")
            .unwrap();
        // the same norms, read as `ln1p(x / size_factor)`
        let factors: Vec<f32> = lib.iter().map(|l| l / 1e4).collect();
        obs.new_dataset_builder()
            .with_data(&factors)
            .create("size_factor")
            .unwrap();
    }

    /// Every count below 100 survives a round trip through `f16` norms at
    /// usual library sizes, and larger ones are accepted at the nearest count.
    #[test]
    fn test_half_precision_norms_rebuild_their_counts() {
        for lib in [3_000.0_f32, 10_000.0, 40_000.0] {
            for count in 1..=1_000_u32 {
                let norm = (count as f32 / lib * 1e4).ln_1p();
                let stored = half::f16::from_f32(norm).to_f32();
                let rebuilt = reconstruct_raw_count(stored, lib, 1e4).unwrap();
                // the rounding error of a norm below 16 is 1/256 of the count
                let slack = if count < 100 { 0 } else { 1 + count / 256 };
                assert!(
                    rebuilt.abs_diff(count) <= slack,
                    "{count} of {lib}: {rebuilt}"
                );
                assert_eq!(reconstruct_raw_count(norm, lib, 1e4).unwrap(), count);
            }
        }
        // one count of a small cell at a wrong target size is still refused
        let stored = half::f16::from_f32((3.0_f32 / 5e3 * 1e4).ln_1p()).to_f32();
        assert!(reconstruct_raw_count(stored, 5e3, 1.5e4 * 1.1).is_err());
    }

    /// Size factors rebuild the counts, a wrong target size errors.
    #[test]
    fn test_normalised_load_takes_size_factors_and_refuses_a_wrong_target() {
        let dir = tempfile::tempdir().unwrap();
        let bin = dir.path().join("counts.bin");
        for (csc, cs_type) in [(false, "csr"), (true, "csc")] {
            let h5 = dir.path().join(format!("{cs_type}.h5ad"));
            write_norm_h5ad(&h5, csc);
            let load = |size_col: &str, target: f32| {
                write_h5_normalised_counts(
                    &h5,
                    &bin,
                    cs_type,
                    CSC_TEST_CELLS,
                    CSC_TEST_GENES,
                    size_col,
                    target,
                    csc_test_qc(),
                    false,
                )
            };
            let dense = csc_test_dense();
            for (size_col, target) in [("total", 1e4), ("size_factor", 1.0)] {
                let (_, _, qc) = load(size_col, target).unwrap();
                let total: usize = qc.lib_size.iter().sum();
                assert_eq!(total, dense.iter().flatten().sum::<u32>() as usize);
            }
            // too small by a power of ten gives whole numbers, and a far too
            // large one rounds every count to zero
            for (target, why) in [
                (1e3, "multiples of 10"),
                (0.1, "far too large"),
                (1.5e4, "whole"),
                (1e9, "whole"),
            ] {
                let err = load("total", target).err();
                assert!(
                    matches!(&err, Some(ScDataErrors::InvalidArgument(m)) if m.contains(why)),
                    "{cs_type} {target}: {err:?}"
                );
            }
        }
    }
}
