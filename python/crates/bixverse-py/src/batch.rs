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
//! The work is sequential on purpose. The reader already parallelises
//! decompression across rayon workers; wrapping this pass in another rayon
//! call would oversubscribe the pool with no throughput win.

use bixverse_sc_data::store::{
    chunk::{DataLayerReturn, gene_subset_map},
    reader::CsrBatch,
};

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

/// Scatter a CSR batch into zero-filled dense row-major buffers.
///
/// ### Params
///
/// * `batch` - The batch as built by [`ParallelSparseReader::read_cells_csr`].
///
/// [`ParallelSparseReader::read_cells_csr`]: bixverse_sc_data::store::reader::ParallelSparseReader::read_cells_csr
///
/// ### Returns
///
/// A [`PreparedBatch`] with `indices` and `indptr` left `None`.
pub fn densify(batch: CsrBatch) -> PreparedBatch {
    let (n_rows, n_cols) = batch.shape;
    let scatter = |values: Vec<f32>| {
        let mut out = vec![0f32; n_rows * n_cols];
        for (row, span) in batch.indptr.windows(2).enumerate() {
            let span = span[0] as usize..span[1] as usize;
            let out_row = &mut out[row * n_cols..(row + 1) * n_cols];
            for (&col, &value) in batch.indices[span.clone()].iter().zip(&values[span]) {
                out_row[col as usize] = value;
            }
        }
        out
    };

    PreparedBatch {
        cell_ids: Vec::new(),
        raw: batch.data_raw.map(scatter),
        norm: batch.data_norm.map(scatter),
        indices: None,
        indptr: None,
        n_rows,
        n_cols,
    }
}
