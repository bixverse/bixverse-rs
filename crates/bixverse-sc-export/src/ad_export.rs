//! Writing a store, or an in-memory CSR matrix, to h5ad or AnnData Zarr.
//!
//! The counts stream out of a cell-based store batch by batch, so neither `X`
//! nor a layer sits in memory whole. Everything besides `X` ([`AdParts`]) and
//! the layer names are checked before the output is created, so bad input
//! fails before the counts are streamed, not after.
//!
//! The scx-core writers are driven through their `DatasetWriter` trait rather
//! than its builders, because the builders only take a layer as a whole
//! in-memory matrix. Each layer costs one more pass over the store: the
//! writers hold one open sparse matrix at a time.

use bixverse_sc_data::store::{
    chunk::{DataLayerReturn, gene_subset_map},
    reader::{ParallelSparseReader, SingleCellReading},
};
use futures::executor::block_on;
use scx_core::dtype::{DataType, TypedVec};
use scx_core::error::ScxError;
use scx_core::h5ad::H5AdWriter;
use scx_core::ir::{MatrixChunk, SparseMatrixCSR, SparseMatrixMeta};
use scx_core::sparse::sort_csr_indices;
use scx_core::stream::DatasetWriter;
#[cfg(feature = "zarr")]
use scx_core::zarr_ad::ZarrAdWriter;
use std::path::Path;

pub use scx_core::ir::{
    Column, ColumnData, DenseMatrix, Embeddings, LevelType, ObsTable, UnsTable, VarTable, Varm,
};
pub use sprs::CsMatI;

use crate::errors::ExportErrors;

///////////
// Types //
///////////

/// The output format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdFormat {
    /// An `.h5ad` file.
    H5ad {
        /// gzip level `0..=9` of the numeric datasets, `None` uncompressed.
        compression: Option<u8>,
    },
    /// An AnnData Zarr v3 store (a directory).
    #[cfg(feature = "zarr")]
    Zarr,
}

/// Everything an AnnData object holds besides `X`.
#[derive(Debug, Default)]
pub struct AdParts {
    /// Cell table, one row per written cell.
    pub obs: ObsTable,
    /// Gene table, one row per written gene.
    pub var: VarTable,
    /// Cell embeddings, one row per cell.
    pub obsm: Embeddings,
    /// Gene loadings, one row per gene.
    pub varm: Varm,
    /// Cell x cell graphs.
    pub obsp: Vec<(String, CsMatI<f32, u32>)>,
    /// Unstructured metadata.
    pub uns: UnsTable,
}

impl AdParts {
    /// Error unless every part fits an `n_obs x n_vars` matrix.
    ///
    /// ### Params
    ///
    /// * `n_obs` - Cells
    /// * `n_vars` - Genes
    ///
    /// ### Returns
    ///
    /// `Ok(())`, or [`ExportErrors::InvalidArgument`] naming the first part
    /// that does not fit.
    pub fn check(&self, n_obs: usize, n_vars: usize) -> Result<(), ExportErrors> {
        let fits = |what: String, got: usize, want: usize| {
            if got == want {
                Ok(())
            } else {
                Err(ExportErrors::InvalidArgument(format!(
                    "{what} has {got} rows, expected {want}"
                )))
            }
        };
        for (frame, index, cols, n) in [
            ("obs", &self.obs.index, &self.obs.columns, n_obs),
            ("var", &self.var.index, &self.var.columns, n_vars),
        ] {
            fits(format!("{frame} index"), index.len(), n)?;
            for c in cols {
                fits(format!("{frame} column '{}'", c.name), c.data.len(), n)?;
            }
        }
        for (slot, map, n) in [
            ("obsm", &self.obsm.map, n_obs),
            ("varm", &self.varm.map, n_vars),
        ] {
            for (name, m) in map {
                fits(format!("{slot} '{name}'"), m.shape.0, n)?;
                if m.data.len() != m.shape.0 * m.shape.1 {
                    return Err(ExportErrors::InvalidArgument(format!(
                        "{slot} '{name}' holds {} values for shape {:?}",
                        m.data.len(),
                        m.shape
                    )));
                }
            }
        }
        for (name, m) in &self.obsp {
            if m.shape() != (n_obs, n_obs) {
                return Err(ExportErrors::InvalidArgument(format!(
                    "obsp '{name}' is {:?}, expected ({n_obs}, {n_obs})",
                    m.shape()
                )));
            }
        }
        Ok(())
    }
}

/// Which counts of the store a matrix of the output holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CountLayer {
    /// The raw counts.
    Raw,
    /// The store's normalised layer.
    Norm,
}

/// What [`save_store_with`] writes besides [`AdParts`].
#[derive(Clone, Debug)]
pub struct SaveParams<'a> {
    /// 0-based cells to write, in output order.
    pub cells: &'a [usize],
    /// 0-based genes to write, in output order, or `None` for every gene in
    /// store order.
    pub genes: Option<&'a [usize]>,
    /// The counts that go to `X`.
    pub x: CountLayer,
    /// Further matrices for `layers/<name>`, in order. A name is non-empty,
    /// has no `/` and appears once; a layer equal to `X` is still written.
    pub layers: Vec<(String, CountLayer)>,
    /// Cells per streamed batch.
    pub chunk_size: usize,
}

/////////////
// Helpers //
/////////////

/// Create the output with `X` as an `n_obs x n_vars` f32 CSR matrix.
///
/// ### Params
///
/// * `path` - Output to create
/// * `format` - h5ad or Zarr
/// * `n_obs` - Cells
/// * `n_vars` - Genes
///
/// ### Returns
///
/// The writer, ready for obs, var and the matrices.
fn create_writer(
    path: &Path,
    format: AdFormat,
    n_obs: usize,
    n_vars: usize,
) -> Result<Box<dyn DatasetWriter>, ExportErrors> {
    Ok(match format {
        AdFormat::H5ad { compression } => Box::new(H5AdWriter::create_compressed(
            path,
            n_obs,
            n_vars,
            DataType::F32,
            compression,
        )?),
        #[cfg(feature = "zarr")]
        AdFormat::Zarr => Box::new(ZarrAdWriter::create(path, n_obs, n_vars, DataType::F32)?),
    })
}

/// A batch of CSR rows, of `X` or of a layer, as a writer chunk.
///
/// ### Params
///
/// * `row_offset` - First row of the batch in the output
/// * `n_vars` - Columns of the matrix
/// * `indptr` - Row pointers local to the batch
/// * `indices` - Column per non-zero
/// * `data` - Value per non-zero
///
/// ### Returns
///
/// The chunk, `nrows` taken from `indptr`.
fn csr_chunk(
    row_offset: usize,
    n_vars: usize,
    indptr: Vec<u64>,
    indices: Vec<u32>,
    data: Vec<f32>,
) -> MatrixChunk {
    let nrows = indptr.len().saturating_sub(1);
    MatrixChunk {
        row_offset,
        nrows,
        data: SparseMatrixCSR {
            shape: (nrows, n_vars),
            indptr,
            indices,
            data: TypedVec::F32(data),
        },
    }
}

/// Read the cells of `params` batch by batch and hand each batch to `sink`.
///
/// ### Params
///
/// * `reader` - Reader over the cell-based file
/// * `params` - Cells, genes and batch size
/// * `n_vars` - Columns of the output
/// * `layer` - The counts to read
/// * `sink` - Takes the batches in row order
///
/// ### Returns
///
/// `Ok(())`, or the first read or sink error.
fn for_each_chunk(
    reader: &ParallelSparseReader,
    params: &SaveParams,
    n_vars: usize,
    layer: CountLayer,
    mut sink: impl FnMut(MatrixChunk) -> Result<(), ScxError>,
) -> Result<(), ExportErrors> {
    let wanted = match layer {
        CountLayer::Raw => DataLayerReturn::Raw,
        CountLayer::Norm => DataLayerReturn::Norm,
    };
    for (i, batch) in params.cells.chunks(params.chunk_size).enumerate() {
        let csr = reader.read_cells_csr(batch, params.genes, &wanted)?;
        let data = match layer {
            CountLayer::Raw => csr.data_raw,
            CountLayer::Norm => csr.data_norm,
        }
        .expect("the requested layer is always materialised");
        sink(csr_chunk(
            i * params.chunk_size,
            n_vars,
            csr.indptr,
            csr.indices,
            data,
        ))?;
    }
    Ok(())
}

/// Stream `layers/<name>` from the store.
///
/// ### Params
///
/// * `w` - The output writer
/// * `reader` - Reader over the cell-based file
/// * `params` - Cells, genes and batch size
/// * `n_vars` - Columns of the output
/// * `name` - Layer name
/// * `layer` - The counts it holds
///
/// ### Returns
///
/// `Ok(())`, or the first read or writer error.
fn stream_layer(
    w: &mut dyn DatasetWriter,
    reader: &ParallelSparseReader,
    params: &SaveParams,
    n_vars: usize,
    name: &str,
    layer: CountLayer,
) -> Result<(), ExportErrors> {
    // scx-core's writers read only `shape` of the meta and accumulate the
    // row pointers from the chunks themselves, so `indptr` stays empty
    let meta = SparseMatrixMeta {
        name: name.to_string(),
        shape: (params.cells.len(), n_vars),
        indptr: Vec::new(),
    };
    block_on(w.begin_sparse("layers", name, &meta))?;
    for_each_chunk(reader, params, n_vars, layer, |c| {
        block_on(w.write_sparse_chunk(&c))
    })?;
    block_on(w.end_sparse())?;
    Ok(())
}

/// Write a cell x cell graph as `obsp/<name>`, in row batches.
///
/// ### Params
///
/// * `w` - The output writer
/// * `name` - Graph name
/// * `m` - Square CSR matrix over the written cells
/// * `chunk_size` - Rows per batch
///
/// ### Returns
///
/// `Ok(())`, or an error for a matrix that is not CSR or a failed write.
fn write_obsp(
    w: &mut dyn DatasetWriter,
    name: &str,
    m: &CsMatI<f32, u32>,
    chunk_size: usize,
) -> Result<(), ExportErrors> {
    if !m.is_csr() {
        return Err(ScxError::WrongOrientation.into());
    }
    let n = m.rows();
    let meta = SparseMatrixMeta {
        name: name.to_string(),
        shape: m.shape(),
        indptr: Vec::new(),
    };
    block_on(w.begin_sparse("obsp", name, &meta))?;
    let indptr = m.indptr();
    let ptr = indptr.raw_storage();
    for start in (0..n).step_by(chunk_size) {
        let end = (start + chunk_size).min(n);
        let nnz = ptr[start] as usize..ptr[end] as usize;
        let mut csr = SparseMatrixCSR {
            shape: (end - start, n),
            indptr: ptr[start..=end]
                .iter()
                .map(|&p| u64::from(p - ptr[start]))
                .collect(),
            indices: m.indices()[nnz.clone()].to_vec(),
            data: TypedVec::F32(m.data()[nnz].to_vec()),
        };
        sort_csr_indices(&mut csr);
        let chunk = MatrixChunk {
            row_offset: start,
            nrows: end - start,
            data: csr,
        };
        block_on(w.write_sparse_chunk(&chunk))?;
    }
    block_on(w.end_sparse())?;
    Ok(())
}

/// Write everything besides the matrices streamed so far, and close the
/// output.
///
/// ### Params
///
/// * `w` - The output writer, `X` and the layers already written
/// * `parts` - obs, var and the rest
/// * `chunk_size` - Rows per obsp batch
///
/// ### Returns
///
/// `Ok(())`, or the first writer error.
fn finish(
    mut w: Box<dyn DatasetWriter>,
    parts: AdParts,
    chunk_size: usize,
) -> Result<(), ExportErrors> {
    block_on(w.write_obs(&parts.obs))?;
    block_on(w.write_var(&parts.var))?;
    block_on(w.write_obsm(&parts.obsm))?;
    block_on(w.write_varm(&parts.varm))?;
    for (name, m) in &parts.obsp {
        write_obsp(&mut *w, name, m, chunk_size)?;
    }
    block_on(w.write_uns(&parts.uns))?;
    block_on(w.finalize())?;
    Ok(())
}

/// Error unless the layer names are usable as `layers/<name>`.
///
/// ### Params
///
/// * `layers` - The requested layers
///
/// ### Returns
///
/// `Ok(())`, or [`ExportErrors::InvalidArgument`] naming the first bad name.
fn check_layer_names(layers: &[(String, CountLayer)]) -> Result<(), ExportErrors> {
    for (i, (name, _)) in layers.iter().enumerate() {
        let problem = if name.is_empty() {
            "layer name is empty".to_string()
        } else if name.contains('/') {
            format!("layer name '{name}' contains '/'")
        } else if name == "." || name == ".." {
            format!("layer name '{name}' is not allowed")
        } else if layers[..i].iter().any(|(n, _)| n == name) {
            format!("layer name '{name}' is repeated")
        } else {
            continue;
        };
        return Err(ExportErrors::InvalidArgument(problem));
    }
    Ok(())
}

///////////////
// Functions //
///////////////

/// Write cells of a store to h5ad or AnnData Zarr, streaming the counts
///
/// `X` and every layer stream from the store batch by batch; each layer is one
/// more pass over the store. With no layers the output is `X` alone.
///
/// ### Params
///
/// * `reader` - Reader over the cell-based file
/// * `path` - Output to create
/// * `format` - h5ad or Zarr
/// * `params` - Cells, genes, the counts of `X` and of each layer, batch size
/// * `parts` - obs (one row per entry of `params.cells`), var (one row per
///   written gene) and the rest
///
/// ### Returns
///
/// `Ok(())`, or the first error. Nothing is created when the inputs or the
/// layer names do not fit together.
pub fn save_store_with(
    reader: &ParallelSparseReader,
    path: &Path,
    format: AdFormat,
    params: &SaveParams,
    parts: AdParts,
) -> Result<(), ExportErrors> {
    let dims = reader.dims();
    if !dims.cell_based {
        return Err(ExportErrors::InvalidArgument(
            "export reads the cell-based file, got the gene-based one".into(),
        ));
    }
    if let Some(&c) = params.cells.iter().find(|&&c| c >= dims.total_cells) {
        return Err(ExportErrors::InvalidArgument(format!(
            "cell {c} is outside the store's {} cells",
            dims.total_cells
        )));
    }
    if let Some(g) = params.genes {
        gene_subset_map(g, dims.total_genes)?;
    }
    let (n_obs, n_vars) = (
        params.cells.len(),
        params.genes.map_or(dims.total_genes, <[usize]>::len),
    );
    parts.check(n_obs, n_vars)?;
    check_layer_names(&params.layers)?;
    let params = SaveParams {
        chunk_size: params.chunk_size.max(1),
        ..params.clone()
    };

    let mut w = create_writer(path, format, n_obs, n_vars)?;
    for_each_chunk(reader, &params, n_vars, params.x, |c| {
        block_on(w.write_x_chunk(&c))
    })?;
    for (name, layer) in &params.layers {
        stream_layer(&mut *w, reader, &params, n_vars, name, *layer)?;
    }
    finish(w, parts, params.chunk_size)
}

/// Write cells of a store to h5ad or AnnData Zarr, with `X` and no layers
///
/// [`save_store_with`] with `X` raw or normalised and no layers.
///
/// ### Params
///
/// * `reader` - Reader over the cell-based file
/// * `path` - Output to create
/// * `format` - h5ad or Zarr
/// * `cells` - 0-based cells to write, in output order
/// * `genes` - 0-based genes to write, in output order, or `None` for every
///   gene in store order
/// * `norm` - Write the normalised instead of the raw counts
/// * `parts` - obs (one row per entry of `cells`), var (one row per written
///   gene) and the rest
/// * `chunk_size` - Cells per streamed batch
///
/// ### Returns
///
/// `Ok(())`, or the first error. Nothing is created when the inputs do not
/// fit together.
#[allow(clippy::too_many_arguments)]
pub fn save_store(
    reader: &ParallelSparseReader,
    path: &Path,
    format: AdFormat,
    cells: &[usize],
    genes: Option<&[usize]>,
    norm: bool,
    parts: AdParts,
    chunk_size: usize,
) -> Result<(), ExportErrors> {
    let params = SaveParams {
        cells,
        genes,
        x: if norm {
            CountLayer::Norm
        } else {
            CountLayer::Raw
        },
        layers: Vec::new(),
        chunk_size,
    };
    save_store_with(reader, path, format, &params, parts)
}

/// Write an in-memory cells x genes CSR matrix to h5ad or AnnData Zarr
///
/// ### Params
///
/// * `path` - Output to create
/// * `format` - h5ad or Zarr
/// * `indptr` - Row pointers over cells, `obs` rows + 1 long
/// * `indices` - 0-based gene per non-zero
/// * `data` - Values, one per non-zero
/// * `parts` - obs, var and the rest; their lengths set the shape
///
/// ### Returns
///
/// `Ok(())`, or an error for inconsistent input before anything is created.
pub fn write_csr(
    path: &Path,
    format: AdFormat,
    indptr: Vec<u64>,
    indices: Vec<u32>,
    data: Vec<f32>,
    parts: AdParts,
) -> Result<(), ExportErrors> {
    let (n_obs, n_vars) = (parts.obs.index.len(), parts.var.index.len());
    parts.check(n_obs, n_vars)?;
    if indptr.len() != n_obs + 1 {
        return Err(ExportErrors::InvalidArgument(format!(
            "indptr has length {}, expected {}",
            indptr.len(),
            n_obs + 1
        )));
    }
    let nnz = indptr.last().copied().unwrap_or(0) as usize;
    if indices.len() != nnz || data.len() != nnz {
        return Err(ExportErrors::InvalidArgument(format!(
            "indptr ends at {nnz} with {} indices and {} values",
            indices.len(),
            data.len()
        )));
    }
    if indices.iter().any(|&j| j as usize >= n_vars) {
        return Err(ExportErrors::InvalidArgument(
            "indices hold a column outside var".into(),
        ));
    }
    let mut w = create_writer(path, format, n_obs, n_vars)?;
    block_on(w.write_x_chunk(&csr_chunk(0, n_vars, indptr, indices, data)))?;
    finish(w, parts, n_obs.max(1))
}
