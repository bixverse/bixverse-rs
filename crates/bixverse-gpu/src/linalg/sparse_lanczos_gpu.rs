//! Exact truncated SVD of a sparse matrix on the GPU via block Lanczos.
//!
//! The operator is the gene-side Gram `D^-1 Xc^T Xc D^-1` (`m x m`), with
//! `Xc` the column-centred A (minus the row offsets under CLR) and `D` the
//! column standard deviations, all applied implicitly. The GPU does the two
//! SpMMs per block step; the Krylov basis (`m x` a few hundred) and
//! everything done to it stay on the host in f64 through
//! [`block_lanczos_thick_restart`], which Metal could not do anyway.
//!
//! ### Per block step
//!
//! 1. Host: `X = V / sigma`, upload (`m x b`).
//! 2. `Y = A X - 1 (mu^T X) - r (1^T X)` (`n x b`), the forward SpMM.
//! 3. `Z = (A^T Y - mu (1^T Y) - 1 (r^T Y)) / sigma` (`m x b`), the transpose
//!    SpMM.
//! 4. Read `Z` back.
//!
//! The finish is one more forward SpMM at width `n_components`:
//! `U = Xc D^-1 V / S`.

use cubecl::Device;
use cubecl::prelude::Client;
use cubecl_utils_rs::prelude::*;
use faer::{Mat, MatRef};
use std::time::Instant;

use crate::linalg::sparse_operator_gpu::{
    SparseOperatorGpu, binding_block_nnz, check_dense_binding,
};
use crate::prelude::*;
use bixverse_core::core::math::pca_svd::SvdResults;
use bixverse_core::core::math::sparse::{BlockLanczosParams, block_lanczos_thick_restart};

/////////////
// Helpers //
/////////////

/// Upload `V / sigma` row-major.
///
/// ### Params
///
/// * `v` - Host block `m x width`
/// * `sigma` - Column standard deviations `[m]`
/// * `client` - CubeCL compute client
///
/// ### Returns
///
/// The scaled block, `[m, width]` on the device.
fn upload_scaled<T>(
    v: MatRef<f64>,
    sigma: &[f64],
    client: &Client,
) -> Result<GpuTensor<T>, GpuErrors>
where
    T: cubecl::prelude::Float + cubecl::CubeElement + BixverseFloat,
{
    let (m, width) = v.shape();
    let host: Vec<T> = (0..m * width)
        .map(|k| {
            let (j, c) = (k / width, k % width);
            T::from_f64(v[(j, c)] / sigma[j]).expect("f64 casts to the device float")
        })
        .collect();
    Ok(GpuTensor::<T>::from_slice(&host, vec![m, width], client)?)
}

//////////
// Main //
//////////

/// Exact truncated SVD of a sparse matrix on the GPU, with implicit mean
/// centring, column scaling and optional row offsets.
///
/// Block Lanczos on the gene-side Gram, see the module docs. The device float
/// sets the operator's precision; the solver itself runs in f64 on the host.
///
/// ### Params
///
/// * `data` - CSC of A `(n, m)`, with `data_2` containing the values to
///   factorise
/// * `col_means` - Column means `[m]`
/// * `col_stds` - Column standard deviations `[m]`, floored > 0
/// * `row_offsets` - Optional per-row offsets `[n]` (CLR)
/// * `n_components` - Number of leading singular triples to return
/// * `params` - Optional [`BlockLanczosParams`], defaulted when `None`
/// * `seed` - Seed for the starting block
/// * `device` - CubeCL runtime device
/// * `verbose` - If `0` -> silent or `1` for normal verbosity, `2` for detailed
///   verbosity.
///
/// ### Returns
///
/// `SvdResults<T>` with `u` `[n, k]`, `s` of length `k` and `v` `[m, k]`,
/// where `k <= n_components` (fewer only if the Krylov space closed early or
/// trailing eigenvalues of the Gram came out non-positive). Signs
/// fixed by `SvdResults::flip_signs`, as the CPU Lanczos fixes them.
///
/// ### Errors
///
/// * `SparseLayoutMismatch` if `data` is not CSC.
/// * `DimensionMisMatchSparse` if a vector has the wrong length.
/// * `GpuBindingTooLarge` if a dense `[n, width]` block busts the per-binding
///   size limit, checked before anything is uploaded. The sparse matrix is
///   split into blocks under that limit instead.
/// * `MajorRunExceedsBlock` if one gene or cell alone is over that limit.
/// * `CubeclUtils` if a dispatch grid or a buffer busts a device limit.
#[allow(clippy::too_many_arguments)]
pub fn sparse_svd_lanczos_gpu<T>(
    data: CompressedSparseData2<T, T>,
    col_means: &[T],
    col_stds: &[T],
    row_offsets: Option<&[T]>,
    n_components: usize,
    params: Option<BlockLanczosParams>,
    seed: u64,
    device: Device,
    verbose: usize,
) -> Result<SvdResults<T>, GpuErrors>
where
    T: cubecl::prelude::Float + cubecl::CubeElement + BixverseFloat,
{
    let client = device.client();
    let block_nnz = binding_block_nnz::<T>(&client);
    lanczos_blocked(
        data,
        col_means,
        col_stds,
        row_offsets,
        n_components,
        params,
        seed,
        &client,
        block_nnz,
        verbose,
    )
}

/// [`sparse_svd_lanczos_gpu`] with an explicit block size, so the tests can
/// force several blocks on small inputs.
///
/// ### Params
///
/// * `data` - CSC of A `(n, m)` with `data_2` populated
/// * `col_means` - Column means `[m]`
/// * `col_stds` - Column standard deviations `[m]`, floored > 0
/// * `row_offsets` - Optional per-row offsets `[n]` (CLR)
/// * `n_components` - Number of leading singular triples to return
/// * `params` - Optional [`BlockLanczosParams`]
/// * `seed` - Seed for the starting block
/// * `client` - CubeCL compute client
/// * `block_nnz` - Most non-zeros per sparse block
/// * `verbose` - Verbosity level, as [`sparse_svd_lanczos_gpu`]
///
/// ### Returns
///
/// As [`sparse_svd_lanczos_gpu`].
#[allow(clippy::too_many_arguments)]
fn lanczos_blocked<T>(
    data: CompressedSparseData2<T, T>,
    col_means: &[T],
    col_stds: &[T],
    row_offsets: Option<&[T]>,
    n_components: usize,
    params: Option<BlockLanczosParams>,
    seed: u64,
    client: &Client,
    block_nnz: usize,
    verbose: usize,
) -> Result<SvdResults<T>, GpuErrors>
where
    T: cubecl::prelude::Float + cubecl::CubeElement + BixverseFloat,
{
    let verbosity = parse_verbosity_level(verbose);
    let start = Instant::now();
    let params = params.unwrap_or_default();

    if !data.cs_type.is_csc() {
        return Err(CoreErrors::SparseLayoutMismatch {
            expected: CompressedSparseFormat::Csc,
            got: data.cs_type,
        }
        .into());
    }
    let (n, m) = data.shape;
    if col_means.len() != m || col_stds.len() != m {
        return Err(CoreErrors::DimensionMisMatchSparse {
            indices_len: col_means.len(),
            data_len: m,
        }
        .into());
    }
    if let Some(off) = row_offsets
        && off.len() != n
    {
        return Err(CoreErrors::DimensionMisMatchSparse {
            indices_len: off.len(),
            data_len: n,
        }
        .into());
    }

    // widest operator call: a Lanczos block or the finishing product
    check_dense_binding::<T>(
        "Lanczos block [n, width]",
        n,
        params.block_size.max(n_components),
        client,
    )?;
    let op = SparseOperatorGpu::new(&data, col_means, row_offsets, block_nnz, client)?;
    drop(data);
    let sigma_gpu = GpuTensor::<T>::from_slice(col_stds, vec![m], client)?;
    let sigma: Vec<f64> = col_stds
        .iter()
        .map(|x| x.to_f64().expect("float casts to f64"))
        .collect();

    let mut n_calls = 0usize;
    let ritz = block_lanczos_thick_restart::<GpuErrors, _>(m, n_components, seed, params, |v| {
        n_calls += 1;
        let width = v.ncols();
        let x = upload_scaled::<T>(v, &sigma, client)?;
        let y = GpuTensor::<T>::empty(vec![n, width], client)?;
        op.forward_into(&x, &y, width, client)?;
        let z = GpuTensor::<T>::empty(vec![m, width], client)?;
        op.transpose_into(&y, &sigma_gpu, &z, width, client)?;
        let z = z.read(client)?;
        Ok(Mat::from_fn(m, width, |j, c| {
            z[j * width + c].to_f64().expect("float casts to f64")
        }))
    })?;

    if verbosity.detailed_verbosity() {
        println!(
            "    Block Lanczos: {} restarts, {} block steps, residual {:.3e} of ||A|| {:.3e} (converged: {}): {:.2?}",
            ritz.restarts,
            n_calls,
            ritz.residual,
            ritz.norm_estimate,
            ritz.converged,
            start.elapsed()
        );
    }

    // A Gram eigenvalue at or below zero is round-off on a rank-deficient
    // matrix, not a singular value.
    let k = ritz.values.iter().take_while(|&&x| x > 0.0).count();
    let s: Vec<f64> = ritz.values[..k].iter().map(|x| x.sqrt()).collect();
    let v = MatRef::from_column_major_slice(&ritz.vectors[..k * m], m, k);

    let x = upload_scaled::<T>(v, &sigma, client)?;
    let u = GpuTensor::<T>::empty(vec![n, k], client)?;
    op.forward_into(&x, &u, k, client)?;
    let u_host = u.read(client)?;

    let from = |x: f64| T::from_f64(x).expect("f64 casts to the device float");
    let mut res = SvdResults {
        u: Mat::from_fn(n, k, |i, c| {
            from(u_host[i * k + c].to_f64().expect("float casts to f64") / s[c])
        }),
        s: s.iter().map(|&x| from(x)).collect(),
        v: Mat::from_fn(m, k, |j, c| from(v[(j, c)])),
    };
    res.flip_signs();

    if verbosity.normal_verbosity() {
        println!(
            "  Finished Lanczos sparse SVD (GPU) in {:.2?}",
            start.elapsed()
        );
    }

    Ok(res)
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::sparse_operator_gpu::SparseOperatorGpu;
    use bixverse_core::core::math::sparse::sparse_svd_lanczos;
    #[cfg(feature = "large-test")]
    use cubecl::prelude::*;
    use cubecl::wgpu::WgpuDevice;

    fn try_device() -> Option<WgpuDevice> {
        let device = WgpuDevice::default();
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            cubecl::Device::from(device.clone()).client();
        }))
        .ok()
        .map(|_| device)
    }

    /// Deterministic sparse `n x m` matrix with a decaying column scale, so the
    /// spectrum is spread and the leading components are well separated.
    fn build_csc(n: usize, m: usize) -> CompressedSparseData2<f32, f32> {
        let mut values = Vec::new();
        let mut indices = Vec::new();
        let mut indptr = vec![0u64];
        let mut state = 12345u64;
        for j in 0..m {
            for i in 0..n {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = (state >> 33) as f32 / (1u64 << 31) as f32;
                if u < 0.15 {
                    values.push((1.0 + 3.0 * u) * (1.0 + (j % 7) as f32) + (i % 5) as f32);
                    indices.push(i as u32);
                }
            }
            indptr.push(values.len() as u64);
        }
        CompressedSparseData2::<f32, f32>::new_csc(
            &values,
            &indices,
            &indptr,
            Some(&values),
            (n, m),
        )
    }

    /// Column means and standard deviations of the `data_2` layer.
    fn col_stats(csc: &CompressedSparseData2<f32, f32>) -> (Vec<f32>, Vec<f32>) {
        let (n, m) = csc.shape;
        let vals = csc.data_2.as_ref().unwrap();
        (0..m)
            .map(|j| {
                let seg = &vals[csc.indptr[j] as usize..csc.indptr[j + 1] as usize];
                let mean = seg.iter().map(|&x| x as f64).sum::<f64>() / n as f64;
                let sq = seg.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>()
                    + (n - seg.len()) as f64 * mean * mean;
                (mean as f32, ((sq / (n - 1) as f64).sqrt() as f32).max(1e-6))
            })
            .unzip()
    }

    /// Smallest `|cos|` between matching columns of two loading matrices.
    fn worst_alignment(a: &Mat<f32>, b: &Mat<f64>, k: usize) -> f64 {
        (0..k)
            .map(|c| {
                let dot: f64 = (0..a.nrows()).map(|j| a[(j, c)] as f64 * b[(j, c)]).sum();
                let na: f64 = (0..a.nrows())
                    .map(|j| (a[(j, c)] as f64).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let nb: f64 = (0..b.nrows())
                    .map(|j| b[(j, c)].powi(2))
                    .sum::<f64>()
                    .sqrt();
                (dot / (na * nb)).abs()
            })
            .fold(1.0, f64::min)
    }

    /// The GPU solve matches the CPU f64 Lanczos, with and without row offsets.
    #[test]
    fn test_sparse_svd_lanczos_gpu_matches_cpu() {
        let Some(device) = try_device() else {
            return;
        };
        let (n, m, k) = (600usize, 80usize, 6usize);
        let csc = build_csc(n, m);
        let (mu, sd) = col_stats(&csc);
        let offsets: Vec<f32> = (0..n).map(|i| 0.01 * (i % 13) as f32).collect();

        for off in [None, Some(offsets.as_slice())] {
            let mu64: Vec<f64> = mu.iter().map(|&x| x as f64).collect();
            let sd64: Vec<f64> = sd.iter().map(|&x| x as f64).collect();
            let off64: Option<Vec<f64>> = off.map(|o| o.iter().map(|&x| x as f64).collect());
            let want = sparse_svd_lanczos::<f32, f32, f64>(
                &csc,
                k,
                7,
                true,
                Some(&mu64),
                Some(&sd64),
                off64.as_deref(),
            )
            .unwrap();

            let params = BlockLanczosParams {
                block_size: 4,
                ..BlockLanczosParams::new()
            };
            let got = sparse_svd_lanczos_gpu::<f32>(
                csc.clone(),
                &mu,
                &sd,
                off,
                k,
                Some(params),
                7,
                device.clone().into(),
                0,
            )
            .unwrap();

            assert_eq!(got.s.len(), k);
            for c in 0..k {
                let rel = (got.s[c] as f64 - want.s[c]).abs() / want.s[c];
                assert!(
                    rel < 1e-4,
                    "offsets {}: s[{c}] off by {rel:e}",
                    off.is_some()
                );
            }
            let align = worst_alignment(&got.v, &want.v, k);
            assert!(
                align > 0.999,
                "offsets {}: worst |cos| {align}",
                off.is_some()
            );

            // U = Xc D^-1 V / S has unit columns when V does.
            for c in 0..k {
                let norm: f64 = (0..n)
                    .map(|i| (got.u[(i, c)] as f64).powi(2))
                    .sum::<f64>()
                    .sqrt();
                assert!((norm - 1.0).abs() < 1e-3, "u column {c} has norm {norm}");
            }
        }
    }

    /// A CSR input is rejected before anything reaches the device.
    #[test]
    fn test_sparse_svd_lanczos_gpu_csr_input_rejected() {
        let Some(device) = try_device() else {
            return;
        };
        let csr = build_csc(20, 6).transform();
        let res = sparse_svd_lanczos_gpu::<f32>(
            csr,
            &[0.0; 6],
            &[1.0; 6],
            None,
            2,
            None,
            1,
            device.into(),
            0,
        );
        assert!(matches!(
            res,
            Err(GpuErrors::Core(CoreErrors::SparseLayoutMismatch { .. }))
        ));
    }

    /// Bit patterns of every value of an SVD.
    fn svd_bits(r: &SvdResults<f32>) -> Vec<u32> {
        let mat = |m: &Mat<f32>| {
            (0..m.ncols())
                .flat_map(|c| (0..m.nrows()).map(move |i| m[(i, c)].to_bits()))
                .collect::<Vec<_>>()
        };
        let mut bits = mat(&r.u);
        bits.extend(r.s.iter().map(|x| x.to_bits()));
        bits.extend(mat(&r.v));
        bits
    }

    /// Block budgets forcing several uneven blocks per orientation: a third of
    /// the matrix, and the densest gene, which puts some genes in blocks of
    /// their own.
    fn small_budgets(csc: &CompressedSparseData2<f32, f32>) -> [usize; 2] {
        let densest = csc
            .indptr
            .windows(2)
            .map(|w| (w[1] - w[0]) as usize)
            .max()
            .unwrap();
        [csc.get_nnz() / 3 + 1, densest]
    }

    /// The operator splits both orientations under a small budget (a third of
    /// the non-zeros packs greedily into three or four blocks), keeps one
    /// block each under a large one, and refuses a gene over the budget.
    #[test]
    fn test_sparse_operator_gpu_block_counts() {
        let Some(device) = try_device() else {
            return;
        };
        let client = cubecl::Device::from(device).client();
        let csc = build_csc(200, 30);
        let (mu, _) = col_stats(&csc);
        let [third, densest] = small_budgets(&csc);

        let whole = SparseOperatorGpu::new(&csc, &mu, None, csc.get_nnz(), &client).unwrap();
        assert_eq!(whole.n_blocks(), (1, 1));
        let split = SparseOperatorGpu::new(&csc, &mu, None, third, &client).unwrap();
        let (r, c) = split.n_blocks();
        assert!(
            (3..=4).contains(&r) && (3..=4).contains(&c),
            "{r} x {c} blocks"
        );
        let fine = SparseOperatorGpu::new(&csc, &mu, None, densest, &client).unwrap();
        assert!(fine.n_blocks().0 > 3 && fine.n_blocks().1 > 3);

        assert!(matches!(
            SparseOperatorGpu::new(&csc, &mu, None, densest - 1, &client),
            Err(GpuErrors::Core(CoreErrors::MajorRunExceedsBlock { .. }))
        ));
    }

    /// Both solvers give bit-identical results whether A is uploaded in one
    /// block per orientation or several, with and without row offsets.
    #[test]
    fn test_sparse_svd_gpu_blocked_matches_unblocked() {
        let Some(device) = try_device() else {
            return;
        };
        let client = cubecl::Device::from(device).client();
        let (n, m, k) = (600usize, 80usize, 5usize);
        let csc = build_csc(n, m);
        let (mu, sd) = col_stats(&csc);
        let offsets: Vec<f32> = (0..n).map(|i| 0.1 * (i % 7) as f32).collect();

        for off in [None, Some(offsets.as_slice())] {
            let lanczos = |block_nnz| {
                lanczos_blocked::<f32>(
                    csc.clone(),
                    &mu,
                    &sd,
                    off,
                    k,
                    None,
                    7,
                    &client,
                    block_nnz,
                    0,
                )
                .unwrap()
            };
            let rand = |block_nnz| {
                crate::linalg::sparse_rand_svd_gpu::rand_svd_blocked::<f32, f32>(
                    csc.clone(),
                    &mu,
                    &sd,
                    off,
                    k,
                    None,
                    7,
                    &client,
                    block_nnz,
                    0,
                )
                .unwrap()
            };
            let (want_l, want_r) = (svd_bits(&lanczos(usize::MAX)), svd_bits(&rand(usize::MAX)));
            for budget in small_budgets(&csc) {
                assert!(
                    svd_bits(&lanczos(budget)) == want_l,
                    "Lanczos, budget {budget}, offsets {}",
                    off.is_some()
                );
                assert!(
                    svd_bits(&rand(budget)) == want_r,
                    "randomised, budget {budget}, offsets {}",
                    off.is_some()
                );
            }
        }
    }

    /// The block budget is a whole number of allocation units, so cubecl's
    /// round-up never takes a block past the page limit.
    #[test]
    fn test_binding_block_nnz_respects_alignment() {
        let Some(device) = try_device() else {
            return;
        };
        let client = cubecl::Device::from(device).client();
        let memory = client.properties().memory.clone();
        let bytes = binding_block_nnz::<f32>(&client) * std::mem::size_of::<f32>();
        assert_eq!(bytes as u64 % memory.alignment.max(1), 0);
        assert!(bytes as u64 <= memory.max_page_size);
        assert!(bytes as u64 + memory.alignment > memory.max_page_size);
    }

    /// Write each element's index, for the round-trip test below.
    ///
    /// ### Params
    ///
    /// * `out` - Output `[len]`
    /// * `len` - Elements to write
    #[cfg(feature = "large-test")]
    #[cube(launch_unchecked)]
    fn fill_index(out: &mut Tensor<u32>, len: u32) {
        let t = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X;
        if t < len {
            out[t as usize] = t;
        }
    }

    /// A buffer of exactly the block budget allocates, takes a write to every
    /// element and reads back.
    #[test]
    #[cfg(feature = "large-test")] // one ~4 GiB u32 buffer
    fn test_binding_block_nnz_buffer_round_trips() {
        let Some(device) = try_device() else {
            return;
        };
        let client = cubecl::Device::from(device).client();
        let limits = GpuLimits::from_client(&client);
        let len = binding_block_nnz::<u32>(&client);
        let out = GpuTensor::<u32>::empty(vec![len], &client).unwrap();
        let (gx, gy) = grid_2d((len as u32).div_ceil(256), &limits).unwrap();
        unsafe {
            fill_index::launch_unchecked(
                &client,
                CubeCount::Static(gx, gy, 1),
                CubeDim::new_1d(256),
                out.clone().into_tensor_arg(),
                len as u32,
            );
        }
        let host = out.read(&client).unwrap();
        assert!(host.iter().enumerate().all(|(i, &v)| v == i as u32));
    }
}
