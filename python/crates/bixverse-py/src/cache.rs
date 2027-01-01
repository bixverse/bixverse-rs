//! Raw counts of a gene subset held in memory.
//!
//! Training reads the same cells in a new random order every epoch. On a store
//! larger than the page cache each of those reads is a page fault or two. The
//! model only sees a few thousand genes though, and their counts fit in memory
//! long after the full store stops doing so. [`PyCountCache`] reads them once,
//! in file order, and serves the random batches from memory.

use std::sync::Arc;

use bixverse_sc_data::errors::ScDataErrors;
use bixverse_sc_data::store::reader::{CsrBatch, ParallelSparseReader, SingleCellReading};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::batch::{Layer, PreparedBatch, gene_subset};
use crate::reader::PyCellReader;
use py_common::convert::CSlice;
use py_common::error::BvErr;

///////////////
// Constants //
///////////////

/// Cells per block. Large enough that the fused reader runs at its parallel
/// rate and the block is one dense range on disk. Not tuned.
const BLOCK_CELLS: usize = 8_192;

/// Row of a cell that is not in the cache.
const NOT_CACHED: u32 = u32::MAX;

/////////////
// Storage //
/////////////

/// Counts of one block, in the narrowest type that holds them all.
enum Values {
    /// Every count in the block fits 16 bits.
    U16(Vec<u16>),
    /// At least one count does not.
    U32(Vec<u32>),
}

/// Up to [`BLOCK_CELLS`] consecutive cached rows.
struct Block {
    /// Counts, CSR-ordered.
    values: Values,
    /// Output column per count.
    indices: Vec<u16>,
    /// Row pointers, one more than the rows.
    indptr: Vec<u32>,
}

impl Block {
    /// Compact a raw CSR batch.
    ///
    /// ### Params
    ///
    /// * `batch` - A batch with a raw layer and at most `u16::MAX + 1` columns.
    ///
    /// ### Returns
    ///
    /// The block.
    fn new(batch: CsrBatch) -> Self {
        let raw = batch.data_raw.expect("the raw layer was requested");
        let values = if raw.iter().all(|&v| v <= f32::from(u16::MAX)) {
            Values::U16(raw.iter().map(|&v| v as u16).collect())
        } else {
            Values::U32(raw.iter().map(|&v| v as u32).collect())
        };
        Self {
            values,
            indices: batch.indices.iter().map(|&c| c as u16).collect(),
            indptr: batch.indptr.iter().map(|&p| p as u32).collect(),
        }
    }

    /// Bytes held.
    ///
    /// ### Returns
    ///
    /// The payload size, without the allocations' overhead.
    fn n_bytes(&self) -> usize {
        let values = match &self.values {
            Values::U16(v) => size_of_val(v.as_slice()),
            Values::U32(v) => size_of_val(v.as_slice()),
        };
        values + size_of_val(self.indices.as_slice()) + size_of_val(self.indptr.as_slice())
    }

    /// Write one row into a zeroed dense row.
    ///
    /// ### Params
    ///
    /// * `row` - Row within the block.
    /// * `out` - The dense row, one slot per column.
    fn scatter(&self, row: usize, out: &mut [f32]) {
        let span = self.indptr[row] as usize..self.indptr[row + 1] as usize;
        let cols = &self.indices[span.clone()];
        match &self.values {
            Values::U16(v) => {
                for (&c, &x) in cols.iter().zip(&v[span]) {
                    out[c as usize] = f32::from(x);
                }
            }
            Values::U32(v) => {
                for (&c, &x) in cols.iter().zip(&v[span]) {
                    out[c as usize] = x as f32;
                }
            }
        }
    }
}

/// The cached rows and where each store cell sits among them.
pub struct CountCache {
    /// The rows, [`BLOCK_CELLS`] to a block.
    blocks: Vec<Block>,
    /// Store cell to cached row, [`NOT_CACHED`] for the others.
    rows: Vec<u32>,
    /// Store genes, in column order.
    pub genes: Vec<usize>,
    /// Cells without a count over `genes`, ascending.
    empty: Vec<u32>,
    /// Payload bytes over all blocks.
    n_bytes: usize,
}

impl CountCache {
    /// Read the counts of some cells in file order.
    ///
    /// ### Params
    ///
    /// * `reader` - The cell-major store.
    /// * `cells` - Store cells to cache, in any order.
    /// * `genes` - Store genes, in column order. At most `u16::MAX + 1`.
    /// * `max_bytes` - Stop once the counts take more than this.
    ///
    /// ### Returns
    ///
    /// The cache, or `None` when it would not fit `max_bytes`.
    fn build(
        reader: &ParallelSparseReader,
        mut cells: Vec<usize>,
        genes: Vec<usize>,
        max_bytes: usize,
    ) -> Result<Option<Self>, ScDataErrors> {
        cells.sort_unstable();
        cells.dedup();

        let mut rows = vec![NOT_CACHED; reader.dims().total_cells];
        for (row, &cell) in cells.iter().enumerate() {
            rows[cell] = row as u32;
        }

        let (mut blocks, mut empty, mut n_bytes) = (Vec::new(), Vec::new(), 0);
        for chunk in cells.chunks(BLOCK_CELLS) {
            let batch = reader.read_cells_csr(chunk, Some(&genes), &Layer::Raw.as_data_layer())?;
            empty.extend(
                chunk
                    .iter()
                    .zip(batch.indptr.windows(2))
                    .filter(|(_, p)| p[0] == p[1])
                    .map(|(&cell, _)| cell as u32),
            );
            let block = Block::new(batch);
            n_bytes += block.n_bytes();
            if n_bytes > max_bytes {
                return Ok(None);
            }
            blocks.push(block);
        }
        Ok(Some(Self {
            blocks,
            rows,
            genes,
            empty,
            n_bytes,
        }))
    }

    /// Whether a store cell is cached.
    ///
    /// ### Params
    ///
    /// * `cell` - Store cell index.
    ///
    /// ### Returns
    ///
    /// `true` if [`Self::dense`] can serve it.
    pub fn contains(&self, cell: usize) -> bool {
        self.rows.get(cell).is_some_and(|&r| r != NOT_CACHED)
    }

    /// Build a dense raw batch.
    ///
    /// ### Params
    ///
    /// * `cells` - Cached store cells, in row order.
    ///
    /// ### Returns
    ///
    /// The batch.
    pub fn dense(&self, cells: &[usize]) -> PreparedBatch {
        let n_cols = self.genes.len();
        let mut raw = vec![0f32; cells.len() * n_cols];
        for (&cell, out) in cells.iter().zip(raw.chunks_exact_mut(n_cols.max(1))) {
            let row = self.rows[cell] as usize;
            self.blocks[row / BLOCK_CELLS].scatter(row % BLOCK_CELLS, out);
        }
        PreparedBatch {
            cell_ids: cells.iter().map(|&i| i as u32).collect(),
            raw: Some(raw),
            norm: None,
            indices: None,
            indptr: None,
            n_rows: cells.len(),
            n_cols,
        }
    }
}

//////////////////
// PyCountCache //
//////////////////

/// Raw counts of some cells over a gene subset, held in memory.
#[pyclass(module = "bixverse._bixverse", name = "CountCache", frozen)]
pub struct PyCountCache {
    /// The counts, shared with each feeder thread.
    pub(crate) inner: Arc<CountCache>,
}

#[pymethods]
impl PyCountCache {
    /// Read the counts, unless they need too much memory.
    ///
    /// ### Params
    ///
    /// * `reader` - An open cell-major [`PyCellReader`].
    /// * `cells` - Store cell indices as a contiguous `uint32` array.
    /// * `genes` - Store gene indices, in the column order wanted.
    /// * `max_bytes` - Memory the counts may take.
    ///
    /// ### Returns
    ///
    /// The cache, or `None` when the counts do not fit `max_bytes` or there
    /// are more genes than 16 bit column indices address.
    #[staticmethod]
    fn build(
        py: Python<'_>,
        reader: &PyCellReader,
        cells: PyReadonlyArray1<'_, u32>,
        genes: PyReadonlyArray1<'_, u32>,
        max_bytes: usize,
    ) -> PyResult<Option<Self>> {
        let cells = reader.check_cells(cells.c_slice()?)?;
        let genes =
            gene_subset(genes.c_slice()?, reader.total_genes).map_err(PyValueError::new_err)?;
        if genes.len() > usize::from(u16::MAX) + 1 {
            return Ok(None);
        }
        let store = Arc::clone(&reader.inner);
        let cache = py
            .detach(|| CountCache::build(&store, cells, genes, max_bytes))
            .map_err(BvErr::from)?;
        Ok(cache.map(|c| Self { inner: Arc::new(c) }))
    }

    /// Bytes the counts take.
    #[getter]
    fn n_bytes(&self) -> usize {
        self.inner.n_bytes
    }

    /// Store indices of the cells without a count over the genes, ascending.
    #[getter]
    fn empty_cells<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        self.inner.empty.clone().into_pyarray(py)
    }

    fn __repr__(&self) -> String {
        format!(
            "CountCache(n_genes={}, n_bytes={})",
            self.inner.genes.len(),
            self.inner.n_bytes
        )
    }
}
