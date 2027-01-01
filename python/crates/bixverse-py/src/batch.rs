//! Batch materialisation for the single-cell data loader.
//!
//! Takes the CSR batch the crate's fused reader builds and hands it on either
//! as it is (`data`, `indices`, `indptr`), or scattered into a dense row-major
//! `(n_rows, n_genes)` buffer.
//!
//! Sparse is the default and the cheap path. Dense costs a zero-fill and a
//! scatter over `n_rows * n_genes` floats regardless of how few non-zeros the
//! batch actually holds, which at typical droplet sparsity is roughly twenty
//! times the memory traffic for the same information.
//!
//! One read covers several batches, see [`cut_batches`]: a minibatch alone is too
//! little work to spread over the cores.

use bixverse_sc_data::store::{
    chunk::{DataLayerReturn, gene_subset_map},
    reader::CsrBatch,
};
use rayon::prelude::*;

//////////////////
// Layer select //
//////////////////

/// Which data layer(s) to materialise from each chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layer {
    /// Raw counts (u16 or u32 on disk), cast to f32.
    Raw,
    /// Normalised counts, stored as f16 on disk and expanded to f32.
    Norm,
    /// Both layers, sharing one sparsity pattern.
    Both,
}

impl Layer {
    /// Parse a layer from its string tag.
    ///
    /// ### Params
    ///
    /// * `s` - One of `"raw"`, `"norm"`, `"both"` (case-insensitive).
    ///
    /// ### Returns
    ///
    /// The matching [`Layer`], or an `Err` naming the accepted values.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "raw" => Ok(Layer::Raw),
            "norm" => Ok(Layer::Norm),
            "both" => Ok(Layer::Both),
            other => Err(format!(
                "unknown layer '{other}': expected one of 'raw', 'norm', 'both'"
            )),
        }
    }

    /// The crate's equivalent layer selector.
    ///
    /// ### Returns
    ///
    /// The matching [`DataLayerReturn`].
    pub fn as_data_layer(self) -> DataLayerReturn {
        match self {
            Layer::Raw => DataLayerReturn::Raw,
            Layer::Norm => DataLayerReturn::Norm,
            Layer::Both => DataLayerReturn::BothLayers,
        }
    }
}

///////////////////
// PreparedBatch //
///////////////////

/// Owned, numpy-ready representation of one materialised batch.
///
/// `raw` and `norm` are populated according to the requested [`Layer`]; at
/// least one of them is always `Some`. `indices` and `indptr` are `Some` on
/// the sparse path and `None` on the dense one, and are shared across both
/// layers because raw and norm have an identical sparsity pattern by
/// construction.
pub struct PreparedBatch {
    /// Store-level cell index of each row, in row order.
    pub cell_ids: Vec<u32>,
    /// Raw counts as f32, CSR-ordered or dense row-major.
    pub raw: Option<Vec<f32>>,
    /// Normalised values as f32, in the same layout as `raw`.
    pub norm: Option<Vec<f32>>,
    /// Column (gene) indices, one per non-zero. `None` when dense.
    pub indices: Option<Vec<u32>>,
    /// Row pointers of length `n_rows + 1`. `None` when dense.
    pub indptr: Option<Vec<u64>>,
    /// Number of cells in this batch.
    pub n_rows: usize,
    /// Number of genes, i.e. the CSR width or the dense column stride.
    pub n_cols: usize,
}

/////////////////
// Gene subset //
/////////////////

/// Check a gene subset.
///
/// ### Params
///
/// * `genes` - Store gene indices to keep, in the column order wanted.
/// * `n_genes` - Total genes in the store.
///
/// ### Returns
///
/// The genes as `usize`, or an `Err` naming the first out-of-range or repeated
/// gene index.
pub fn gene_subset(genes: &[u32], n_genes: usize) -> Result<Vec<usize>, String> {
    let genes: Vec<usize> = genes.iter().map(|&g| g as usize).collect();
    gene_subset_map(&genes, n_genes).map_err(|e| e.to_string())?;
    Ok(genes)
}

//////////////////
// Materialiser //
//////////////////

/// Adopt a [`CsrBatch`] the crate's fused reader already materialised.
///
/// Nothing is copied here: the reader wrote the buffers in the layout numpy
/// wants, so this only moves them into the shape the bindings return.
///
/// ### Params
///
/// * `batch` - The batch as built by `ParallelSparseReader::read_cells_csr`.
///
/// ### Returns
///
/// The equivalent [`PreparedBatch`].
pub fn adopt_csr(batch: CsrBatch) -> PreparedBatch {
    PreparedBatch {
        cell_ids: Vec::new(),
        raw: batch.data_raw,
        norm: batch.data_norm,
        indices: Some(batch.indices),
        indptr: Some(batch.indptr),
        n_rows: batch.shape.0,
        n_cols: batch.shape.1,
    }
}

/// Cut the cells of one read into batches, in parallel over the batches.
///
/// ### Params
///
/// * `read` - Consecutive batches, read in one go.
/// * `cells` - Store index of each row of `read`.
/// * `batch_size` - Rows per batch. The last one takes what is left.
/// * `sparse` - CSR batches when `true`, dense row-major ones when `false`.
///
/// ### Returns
///
/// The batches, in row order.
pub fn cut_batches(
    read: CsrBatch,
    cells: &[usize],
    batch_size: usize,
    sparse: bool,
) -> Vec<PreparedBatch> {
    let ids = |cells: &[usize]| cells.iter().map(|&i| i as u32).collect();
    if sparse && cells.len() <= batch_size {
        return vec![PreparedBatch {
            cell_ids: ids(cells),
            ..adopt_csr(read)
        }];
    }
    let n_cols = read.shape.1;
    cells
        .par_chunks(batch_size)
        .enumerate()
        .map(|(k, cells)| {
            let first = k * batch_size;
            let indptr = &read.indptr[first..=first + cells.len()];
            let span = indptr[0] as usize..indptr[cells.len()] as usize;
            let layer = |values: &Option<Vec<f32>>| {
                values.as_ref().map(|values| {
                    if sparse {
                        values[span.clone()].to_vec()
                    } else {
                        scatter(indptr, &read.indices, values, n_cols)
                    }
                })
            };
            PreparedBatch {
                cell_ids: ids(cells),
                raw: layer(&read.data_raw),
                norm: layer(&read.data_norm),
                indices: sparse.then(|| read.indices[span.clone()].to_vec()),
                indptr: sparse.then(|| indptr.iter().map(|&p| p - indptr[0]).collect()),
                n_rows: cells.len(),
                n_cols,
            }
        })
        .collect()
}

/// Scatter CSR rows into a zero-filled dense row-major buffer.
///
/// ### Params
///
/// * `indptr` - Row pointers of the rows, into `indices` and `values`.
/// * `indices` - Column indices.
/// * `values` - Values, one per column index.
/// * `n_cols` - Columns of the dense buffer.
///
/// ### Returns
///
/// The buffer, `n_cols` values per row.
fn scatter(indptr: &[u64], indices: &[u32], values: &[f32], n_cols: usize) -> Vec<f32> {
    let mut out = vec![0f32; (indptr.len() - 1) * n_cols];
    for (row, out) in indptr.windows(2).zip(out.chunks_exact_mut(n_cols.max(1))) {
        let span = row[0] as usize..row[1] as usize;
        for (&col, &value) in indices[span.clone()].iter().zip(&values[span]) {
            out[col as usize] = value;
        }
    }
    out
}
