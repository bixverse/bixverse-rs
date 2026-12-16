//! The implicitly centred and scaled operator of the GPU sparse SVDs, held in
//! blocks of rows of each orientation.
//!
//! wgpu caps every kernel argument at the device's per-binding size (and the
//! kernels index with u32), so one array of values or indices has a limit. Both
//! products are row-wise over their own orientation and every output row
//! depends only on its own sparse row plus global per-column terms, so each
//! orientation is split by its rows: cells in CSR blocks, genes in CSC blocks.
//! Every block writes its own rows of the one output, with no accumulation.
//!
//! With one block per orientation this is the unblocked path. With several the
//! results are identical too: the forward rows never interact, and every CSC
//! block shares the whole matrix's split-K slice count, so the summation order
//! of each gene does not depend on the blocking.

use cubecl::prelude::Client;
use cubecl_utils_rs::prelude::*;
use std::ops::Range;

use crate::linalg::sparse_gpu::{GpuCompressedSparseData, csc_to_csr_gpu};
use crate::linalg::spmm::{
    launch_dense_column_sum, launch_dense_column_weighted_sum, launch_spmm_csc_transpose_chunks,
    launch_spmm_csr_forward_rows, spmm_transpose_chunks,
};
use crate::prelude::*;

/// Largest buffer one binding can actually be allocated at: the device's page
/// limit floored to the allocation alignment.
///
/// cubecl rounds every allocation up to the alignment, so a buffer of exactly
/// `max_page_size` bytes (4 GiB - 4 on wgpu) becomes 4 GiB and is never
/// allocated. The failure surfaces only on a later readback; a kernel that
/// writes the buffer in between leaves it unwritten and nothing errors.
///
/// ### Params
///
/// * `client` - CubeCL compute client
///
/// ### Returns
///
/// The usable bytes per binding.
fn usable_binding_bytes(client: &Client) -> usize {
    let memory = &client.properties().memory;
    let align = memory.alignment.max(1);
    (memory.max_page_size / align * align) as usize
}

/// Most non-zeros one block may hold: the largest value or index array that
/// fits one binding, and never more than a u32 `indptr` can address.
///
/// The u32 cap matters on Vulkan with 64-bit shader indexing, where cubecl
/// reports the whole heap as the page limit.
///
/// ### Params
///
/// * `client` - CubeCL compute client
///
/// ### Returns
///
/// The non-zeros per block.
pub(crate) fn binding_block_nnz<T>(client: &Client) -> usize {
    let elem = std::mem::size_of::<T>().max(std::mem::size_of::<u32>());
    (usable_binding_bytes(client) / elem).min(u32::MAX as usize)
}

/// Fail before any upload if a dense `[rows, width]` buffer of `T` will not
/// fit one binding.
///
/// ### Params
///
/// * `buffer` - Name of the buffer, for the error
/// * `rows` - Rows of the buffer
/// * `width` - Columns of the buffer
/// * `client` - CubeCL compute client
///
/// ### Returns
///
/// `Ok(())`, or `GpuBindingTooLarge` naming the buffer.
pub(crate) fn check_dense_binding<T>(
    buffer: &'static str,
    rows: usize,
    width: usize,
    client: &Client,
) -> Result<(), GpuErrors> {
    let limit = usable_binding_bytes(client);
    let bytes = rows * width * std::mem::size_of::<T>();
    if bytes > limit {
        return Err(GpuErrors::GpuBindingTooLarge {
            buffer,
            bytes,
            limit,
        });
    }
    Ok(())
}

/// Zero-filled device vector.
///
/// ### Params
///
/// * `len` - Length
/// * `client` - CubeCL compute client
///
/// ### Returns
///
/// The tensor, `[len]`.
pub(crate) fn zeros<T>(len: usize, client: &Client) -> Result<GpuTensor<T>, GpuErrors>
where
    T: cubecl::prelude::Float + cubecl::CubeElement + BixverseFloat,
{
    Ok(GpuTensor::<T>::from_slice(
        &vec![T::zero(); len],
        vec![len],
        client,
    )?)
}

/// Upload runs `runs` of a host compressed matrix's `data_2` layer, rebased.
///
/// Values and indices are uploaded straight from the host slices, with no
/// intermediate copy.
///
/// ### Params
///
/// * `src` - Host matrix
/// * `values` - Its `data_2` layer
/// * `runs` - Major runs to upload
/// * `shape` - Shape of the block
/// * `client` - CubeCL compute client
///
/// ### Returns
///
/// The block on the device, same format as `src`.
fn upload_runs<T>(
    src: &CompressedSparseData2<T, T>,
    values: &[T],
    runs: Range<usize>,
    shape: (usize, usize),
    client: &Client,
) -> Result<GpuCompressedSparseData<T>, GpuErrors>
where
    T: cubecl::prelude::Float + cubecl::CubeElement + BixverseFloat,
{
    let base = src.indptr[runs.start];
    let (lo, hi) = (base as usize, src.indptr[runs.end] as usize);
    let indptr: Vec<u64> = src.indptr[runs.start..=runs.end]
        .iter()
        .map(|&p| p - base)
        .collect();
    GpuCompressedSparseData::from_parts(
        &values[lo..hi],
        &src.indices[lo..hi],
        &indptr,
        src.cs_type,
        shape,
        client,
    )
}

/// Device-resident pieces of `Xc D^-1` with `Xc = A - 1 mu^T - r 1^T`, the
/// column-centred A minus the row offsets.
pub(crate) struct SparseOperatorGpu<T: cubecl::prelude::Float + cubecl::CubeElement> {
    /// CSR blocks of A, each with the first cell it holds
    csr: Vec<(usize, GpuCompressedSparseData<T>)>,
    /// CSC blocks of A, each with the first gene it holds
    csc: Vec<(usize, GpuCompressedSparseData<T>)>,
    /// Column means `[m]`
    mu: GpuTensor<T>,
    /// Row offsets `[n]`, zeros without CLR
    offsets: GpuTensor<T>,
    /// Whether the row offsets are in play
    use_clr: bool,
    /// Rows of A
    n: usize,
    /// Columns of A
    m: usize,
    /// Split-K slices of the transpose, from the whole matrix
    n_chunks: usize,
}

impl<T> SparseOperatorGpu<T>
where
    T: cubecl::prelude::Float + cubecl::CubeElement + BixverseFloat,
{
    /// Upload A in blocks of at most `block_nnz` non-zeros per orientation.
    ///
    /// The CSC blocks are contiguous runs of genes, uploaded as they are. With
    /// one block the CSR is built on the device from the uploaded CSC. With
    /// several, each block of cells is cut out of the host CSC as a band of
    /// rows (no host transpose), uploaded and turned into CSR on the device,
    /// so only one band is ever held twice.
    ///
    /// ### Params
    ///
    /// * `data` - CSC of A `(n, m)` with `data_2` populated
    /// * `col_means` - Column means `[m]`
    /// * `row_offsets` - Optional per-row offsets `[n]` (CLR)
    /// * `block_nnz` - Most non-zeros per block, see [`binding_block_nnz`]
    /// * `client` - CubeCL compute client
    ///
    /// ### Returns
    ///
    /// The operator.
    ///
    /// ### Errors
    ///
    /// * `Data2NotAvailable` if `data_2` is missing.
    /// * `MajorRunExceedsBlock` if one gene or cell alone is over `block_nnz`.
    /// * `CubeclUtils` if an upload or a CSR build busts a device limit.
    pub(crate) fn new(
        data: &CompressedSparseData2<T, T>,
        col_means: &[T],
        row_offsets: Option<&[T]>,
        block_nnz: usize,
        client: &Client,
    ) -> Result<Self, GpuErrors> {
        let (n, m) = data.shape;
        let values = data
            .data_2
            .as_deref()
            .ok_or(CoreErrors::Data2NotAvailable)?;

        let gene_blocks =
            plan_major_blocks(&data.indptr, block_nnz as u64).map_err(CoreErrors::from)?;
        let csc = gene_blocks
            .into_iter()
            .map(|g| {
                let block = upload_runs(data, values, g.clone(), (n, g.len()), client)?;
                Ok((g.start, block))
            })
            .collect::<Result<Vec<_>, GpuErrors>>()?;

        let csr = if csc.len() == 1 {
            vec![(
                0,
                csc_to_csr_gpu(&csc[0].1, &data.indptr, &data.indices, client)?,
            )]
        } else {
            data.plan_minor_blocks(block_nnz as u64)
                .map_err(CoreErrors::from)?
                .into_iter()
                .map(|c| {
                    let band = data.minor_band(c.clone(), true).map_err(CoreErrors::from)?;
                    let band_values = band.data_2.as_deref().expect("band keeps data_2");
                    let band_gpu = upload_runs(&band, band_values, 0..m, band.shape, client)?;
                    let block = csc_to_csr_gpu(&band_gpu, &band.indptr, &band.indices, client)?;
                    Ok((c.start, block))
                })
                .collect::<Result<Vec<_>, GpuErrors>>()?
        };

        Ok(Self {
            csr,
            csc,
            mu: GpuTensor::<T>::from_slice(col_means, vec![m], client)?,
            offsets: match row_offsets {
                Some(off) => GpuTensor::<T>::from_slice(off, vec![n], client)?,
                None => zeros::<T>(n, client)?,
            },
            use_clr: row_offsets.is_some(),
            n,
            m,
            n_chunks: spmm_transpose_chunks(data.get_nnz(), m),
        })
    }

    /// Number of CSR and CSC blocks.
    ///
    /// ### Returns
    ///
    /// `(csr_blocks, csc_blocks)`.
    #[cfg(test)]
    pub(crate) fn n_blocks(&self) -> (usize, usize) {
        (self.csr.len(), self.csc.len())
    }

    /// Forward product `Y = A X - 1 (mu^T X) - r (1^T X)`.
    ///
    /// ### Params
    ///
    /// * `x` - Dense `[m, width]`, already divided by sigma
    /// * `y` - Output `[n, width]`
    /// * `width` - Columns of `x`
    /// * `client` - CubeCL compute client
    ///
    /// ### Returns
    ///
    /// `Ok(())`, with `y` written.
    pub(crate) fn forward_into(
        &self,
        x: &GpuTensor<T>,
        y: &GpuTensor<T>,
        width: usize,
        client: &Client,
    ) -> Result<(), GpuErrors> {
        let c = GpuTensor::<T>::empty(vec![width], client)?;
        let x_sum = zeros::<T>(width, client)?;
        launch_dense_column_weighted_sum::<T>(&self.mu, x, &c, self.m, width, client)?;
        if self.use_clr {
            launch_dense_column_sum::<T>(x, &x_sum, self.m, width, client)?;
        }
        for (row_lo, block) in &self.csr {
            launch_spmm_csr_forward_rows::<T, T>(
                block,
                x,
                &c,
                &self.offsets,
                &x_sum,
                y,
                *row_lo,
                width,
                client,
            )?;
        }
        Ok(())
    }

    /// Transpose product `Z = (A^T Q - mu (1^T Q) - 1 (r^T Q)) / div`.
    ///
    /// ### Params
    ///
    /// * `q` - Dense `[n, width]`
    /// * `div` - Per-gene divisor `[m]`, `sigma` or `sigma^2`
    /// * `z` - Output `[m, width]`
    /// * `width` - Columns of `q`
    /// * `client` - CubeCL compute client
    ///
    /// ### Returns
    ///
    /// `Ok(())`, with `z` written.
    pub(crate) fn transpose_into(
        &self,
        q: &GpuTensor<T>,
        div: &GpuTensor<T>,
        z: &GpuTensor<T>,
        width: usize,
        client: &Client,
    ) -> Result<(), GpuErrors> {
        let q_sum = GpuTensor::<T>::empty(vec![width], client)?;
        let r_dot_q = zeros::<T>(width, client)?;
        launch_dense_column_sum::<T>(q, &q_sum, self.n, width, client)?;
        if self.use_clr {
            launch_dense_column_weighted_sum::<T>(
                &self.offsets,
                q,
                &r_dot_q,
                self.n,
                width,
                client,
            )?;
        }
        for (gene_lo, block) in &self.csc {
            launch_spmm_csc_transpose_chunks::<T, T>(
                block,
                q,
                &q_sum,
                &self.mu,
                div,
                &r_dot_q,
                z,
                *gene_lo,
                width,
                self.n_chunks,
                client,
            )?;
        }
        Ok(())
    }
}
