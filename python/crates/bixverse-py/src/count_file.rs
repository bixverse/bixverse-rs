//! A gene subset of a store as a small cell file of its own.
//!
//! Training reads a few thousand genes over and over. Out of the full store that
//! drags every other gene along; a file of just those genes is small enough to
//! stay in the page cache long after the store is not. It is an ordinary cell
//! file, so the loader reads it like any other.

use std::path::PathBuf;

use bixverse_sc_data::errors::ScDataErrors;
use bixverse_sc_data::store::reader::ParallelSparseReader;
use bixverse_sc_data::store::v5::{NormKind, set_store_metadata};
use bixverse_sc_data::store::writer::{CellGeneSparseWriter, write_cell_rows_flat};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::batch::{Layer, gene_subset};
use crate::reader::PyCellReader;
use py_common::convert::{CSlice, path_str};
use py_common::error::BvErr;

/// Cells read and encoded at a time. Not tuned.
const BLOCK_CELLS: usize = 8_192;

/// Target size in the header. The file has no norm, so nothing is scaled by it,
/// but the encoder keeps a verbatim norm when it is zero.
const TARGET_SIZE: f32 = 1e4;

/// Write the raw counts of some cells over some genes to a new cell file.
///
/// ### Params
///
/// * `reader` - The cell-major store.
/// * `cells` - Store cells, in the row order of the file.
/// * `genes` - Store genes, in the column order of the file.
/// * `path` - The file to write.
/// * `metadata` - `(key, value)` pairs to record in it.
///
/// ### Returns
///
/// The store cells without a count over `genes`.
fn write(
    reader: &ParallelSparseReader,
    cells: &[usize],
    genes: &[usize],
    path: &str,
    metadata: &[(&str, &str)],
) -> Result<Vec<u32>, ScDataErrors> {
    let mut writer = CellGeneSparseWriter::new(path, true, cells.len(), genes.len(), TARGET_SIZE)?
        .with_kinds(reader.feature_kind(), NormKind::None)?;
    let mut empty = Vec::new();
    for (block, chunk) in cells.chunks(BLOCK_CELLS).enumerate() {
        let csr = reader.read_cells_csr(chunk, Some(genes), &Layer::Raw.as_data_layer())?;
        let raw = csr.data_raw.expect("the raw layer was requested");
        let mut entries: Vec<(u32, u32)> = csr
            .indices
            .into_iter()
            .zip(raw.into_iter().map(|x| x as u32))
            .collect();
        let offsets: Vec<usize> = csr.indptr.iter().map(|&p| p as usize).collect();
        empty.extend(
            chunk
                .iter()
                .zip(offsets.windows(2))
                .filter(|(_, p)| p[0] == p[1])
                .map(|(&cell, _)| cell as u32),
        );
        write_cell_rows_flat(
            &mut entries,
            &offsets,
            block * BLOCK_CELLS,
            TARGET_SIZE,
            &mut writer,
        )?;
    }
    writer.finalise()?;
    set_store_metadata(&[path], metadata)?;
    Ok(empty)
}

/// Write the raw counts of some cells over some genes to a new cell file.
///
/// ### Params
///
/// * `reader` - An open cell-major [`PyCellReader`].
/// * `cells` - Store cell indices, in the row order of the file.
/// * `genes` - Store gene indices, in the column order of the file.
/// * `path` - The file to write. Overwritten if it exists.
/// * `metadata` - `(key, value)` pairs to record in it.
///
/// ### Returns
///
/// Store indices of the cells without a count over the genes.
#[pyfunction]
pub fn write_count_file<'py>(
    py: Python<'py>,
    reader: &PyCellReader,
    cells: PyReadonlyArray1<'_, u32>,
    genes: PyReadonlyArray1<'_, u32>,
    path: PathBuf,
    metadata: Vec<(String, String)>,
) -> PyResult<Bound<'py, PyArray1<u32>>> {
    let cells = reader.check_cells(cells.c_slice()?)?;
    let genes = gene_subset(genes.c_slice()?, reader.total_genes).map_err(PyValueError::new_err)?;
    let path = path_str(&path)?;
    let metadata: Vec<(&str, &str)> = metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let store = &reader.inner;
    let empty = py
        .detach(|| write(store, &cells, &genes, path, &metadata))
        .map_err(BvErr::from)?;
    Ok(empty.into_pyarray(py))
}
