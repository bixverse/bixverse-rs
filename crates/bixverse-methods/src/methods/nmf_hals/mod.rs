//! Implementation of NMF, dense and sparse paths. This version implements
//! HALS with random or NNDSVD initialisation.

use bixverse_core::utils::gemm::gram;
use faer::linalg::matmul::triangular::BlockStructure;
use faer::prelude::{Reborrow, ReborrowMut};
use faer::{Accum, Mat, MatRef, Par};
use num_traits::Float;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};
use rayon::prelude::*;
use serde::Deserialize;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::prelude::*;
use bixverse_core::core::math::pca_svd::SvdResults;
use bixverse_core::utils::faer_parallelism;

pub mod consensus;
pub mod dense;
pub mod nmf_preprocessing;
pub mod refit;
pub mod sparse;

/// Columns of H per task in the row sweep.
const HALS_COL_CHUNK: usize = 64;

/// Rows of W per task in the column sweep.
const HALS_ROW_TILE: usize = 256;

/// Why a column of a tile of a column-major matrix can be read as a slice.
const CONTIGUOUS: &str = "columns of a column-major matrix are contiguous";

/// Multiply-adds (long side times `k^2`) from which a `k x k` Gram runs in
/// parallel. Below it, waking the pool can cost more than the product; above
/// it, a sequential product holds up the parallel sweeps. A cautious guess, not
/// tuned.
const GRAM_PAR_MIN_OPS: usize = 50_000_000;

/// Total usage, relative to the largest one of the fit, below which a cell uses
/// no programme. The solver floors every usage at a small positive value, so a
/// cell without counts in the fitted genes never reaches zero. Far above that
/// floor and far below any cell with counts; not tuned.
const MIN_USAGE_FRACTION: f64 = 1e-6;

////////////////////
// Initialisation //
////////////////////

#[derive(Clone, Debug, Copy, Default)]
/// Initialisation strategy for HALS.
pub enum NmfInit {
    /// Boutsidis-Gallopoulos NNDSVD from the top-k truncated SVD.
    /// Deterministic.
    #[default]
    Nndsvd,
    /// Random non-negative draws. Used for restart diversity in consensus.
    Random {
        /// Random seed
        seed: u64,
    },
}

/// Parse the NMF initialisation
///
/// ### Params
///
/// * `s` - String to parse. One of `"nndsvd"`, `"svd"` or `"random"`.
/// * `seed` - Seed for the random initialisation
///
/// ### Returns
///
/// The option of [NmfInit]
pub fn parse_nmf_init(s: &str, seed: usize) -> Option<NmfInit> {
    match s.to_lowercase().as_str() {
        "nndsvd" | "svd" => Some(NmfInit::Nndsvd),
        "random" => Some(NmfInit::Random { seed: seed as u64 }),
        _ => None,
    }
}

/// Random initialisation
///
/// ### Params
///
/// * `m` - Number of rows of V, the samples (e.g. cells)
/// * `n` - Number of columns of V, the features (e.g. genes)
/// * `k` - Number of components to return
/// * `sq_frob` - The squared Frobenius norm for scaling
/// * `seed` - Seed for reproducibility
///
/// ### Returns
///
/// Tuple of `(w, h)` matrix
pub fn random_init<F: BixverseFloat>(
    m: usize,
    n: usize,
    k: usize,
    sq_frob: F,
    seed: u64,
) -> (Mat<F>, Mat<F>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, 1.0).unwrap();

    let mn_k = F::from_usize(m * n * k).unwrap();
    let denom = if mn_k > F::zero() { mn_k } else { F::one() };
    let scale = (sq_frob / denom).sqrt();

    let w = Mat::<F>::from_fn(m, k, |_, _| {
        let v: f64 = normal.sample(&mut rng).abs();
        F::from_f64(v).unwrap() * scale
    });
    let h = Mat::<F>::from_fn(k, n, |_, _| {
        let v: f64 = normal.sample(&mut rng).abs();
        F::from_f64(v).unwrap() * scale
    });

    (w, h)
}

/// Boutsidis-Gallopoulos NNDSVD from a top-k truncated SVD.
///
/// ### Params
///
/// * `svd` - The Singular Value Decomposition results to use for
///   initialisation.
/// * `k` - Number of components to return
/// * `m` - Number of rows of V, the samples (e.g. cells)
/// * `n` - Number of columns of V, the features (e.g. genes)
///
/// ### Returns
///
/// Tuple of `(w, h)` matrix
pub fn nndsvd_from_svd<F: BixverseFloat>(
    svd: &SvdResults<F>,
    k: usize,
    m: usize,
    n: usize,
) -> Result<(Mat<F>, Mat<F>), MethodsErrors> {
    let avail = svd.s.len();
    if avail < k {
        return Err(MethodsErrors::NmfRankTooLarge {
            requested: k,
            available: avail,
        });
    }

    let mut w = Mat::<F>::zeros(m, k);
    let mut h = Mat::<F>::zeros(k, n);

    let s0_sqrt = svd.s[0].sqrt();
    for i in 0..m {
        w[(i, 0)] = svd.u[(i, 0)].abs() * s0_sqrt;
    }
    for j in 0..n {
        h[(0, j)] = svd.v[(j, 0)].abs() * s0_sqrt;
    }

    for r in 1..k {
        let mut up = vec![F::zero(); m];
        let mut un = vec![F::zero(); m];
        let mut vp = vec![F::zero(); n];
        let mut vn = vec![F::zero(); n];
        // f64 accumulators, for the same reason as in `normalise_w_cols`: these
        // run over the sample and feature counts, and they set the scale of the
        // whole initialisation.
        let mut up_sq = 0f64;
        let mut un_sq = 0f64;
        let mut vp_sq = 0f64;
        let mut vn_sq = 0f64;

        for i in 0..m {
            let x = svd.u[(i, r)];
            let d = x.to_f64().unwrap();
            if x > F::zero() {
                up[i] = x;
                up_sq += d * d;
            } else if x < F::zero() {
                un[i] = -x;
                un_sq += d * d;
            }
        }
        for j in 0..n {
            let y = svd.v[(j, r)];
            let d = y.to_f64().unwrap();
            if y > F::zero() {
                vp[j] = y;
                vp_sq += d * d;
            } else if y < F::zero() {
                vn[j] = -y;
                vn_sq += d * d;
            }
        }

        let up_norm = F::from_f64(up_sq.sqrt()).unwrap();
        let un_norm = F::from_f64(un_sq.sqrt()).unwrap();
        let vp_norm = F::from_f64(vp_sq.sqrt()).unwrap();
        let vn_norm = F::from_f64(vn_sq.sqrt()).unwrap();
        let m_pos = up_norm * vp_norm;
        let m_neg = un_norm * vn_norm;

        let (chosen_u, chosen_v, u_norm, v_norm, m_chosen) = if m_pos >= m_neg {
            (&up, &vp, up_norm, vp_norm, m_pos)
        } else {
            (&un, &vn, un_norm, vn_norm, m_neg)
        };

        if u_norm <= F::zero() || v_norm <= F::zero() {
            continue;
        }
        let factor = (svd.s[r] * m_chosen).sqrt();
        let scale_u = factor / u_norm;
        let scale_v = factor / v_norm;
        for i in 0..m {
            w[(i, r)] = chosen_u[i] * scale_u;
        }
        for j in 0..n {
            h[(r, j)] = chosen_v[j] * scale_v;
        }
    }

    Ok((w, h))
}

////////////
// Params //
////////////

/// HALS solver options.
#[derive(Clone, Debug)]
pub struct HalsOpts<F: BixverseFloat> {
    /// Maximum number of outer iterations.
    pub max_iter: usize,
    /// Convergence tolerance. Every `check_every` iterations (from the second
    /// check on) the solver stops if `|loss_prev - loss| / max(||V||_F^2, 1)` is
    /// below it: the change in the objective as a fraction of the energy of V,
    /// not of the objective itself.
    pub tol: F,
    /// Floor applied to W and H entries on every sweep.
    pub eps: F,
    /// Cadence (in iterations) for evaluating the Frobenius objective.
    pub check_every: usize,
    /// How W and H are initialised.
    pub init: NmfInit,
}

impl<F: BixverseFloat> HalsOpts<F> {
    /// Generate a new instance of [HalsOpts]
    ///
    /// ### Params
    ///
    /// * `max_iter` - Maximum iterations to run the algorithm for
    /// * `tol` - Tolerance for early stopping
    /// * `eps` - Floor applied to W and H entries on every sweep.
    /// * `check_every` - Cadence (in iters) for evaluating the Frobenius
    ///   objective.
    /// * `init` - How the W and H matrices are initialised, see [NmfInit].
    ///
    /// ### Returns
    ///
    /// The initialised [HalsOpts].
    pub fn new(max_iter: usize, tol: F, eps: F, check_every: usize, init: NmfInit) -> Self {
        Self {
            max_iter,
            tol,
            eps,
            check_every,
            init,
        }
    }
}

impl<T> Default for HalsOpts<T>
where
    T: BixverseFloat,
{
    /// The default [`HalsOpts`].
    ///
    /// ### Returns
    ///
    /// The defaults.
    fn default() -> Self {
        Self {
            max_iter: 250,
            tol: T::from_f64(1e-4).unwrap(),
            eps: T::from_f64(1e-10).unwrap(),
            check_every: 10,
            init: NmfInit::Nndsvd,
        }
    }
}

/// The keys of the R `params_nmf_hals()` list a [HalsOpts] is built from.
///
/// The random initialisation needs the run seed, which arrives separately, so
/// this deserialises first and [HalsOptsSpec::into_opts] finishes the job.
/// Missing keys take the [HalsOpts] defaults.
#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct HalsOptsSpec {
    /// Maximum number of outer iterations
    pub max_iter: usize,
    /// Convergence tolerance on `|loss_prev - loss| / max(||V||_F^2, 1)`, see
    /// [HalsOpts::tol]
    pub tol: f64,
    /// Floor applied to W and H entries on every sweep
    pub eps: f64,
    /// Cadence (in iterations) for evaluating the objective
    pub check_every: usize,
    /// `"nndsvd"`, `"svd"` or `"random"`, see [parse_nmf_init]
    pub nmf_init: String,
}

impl Default for HalsOptsSpec {
    /// The default [`HalsOptsSpec`].
    ///
    /// ### Returns
    ///
    /// The defaults.
    fn default() -> Self {
        let d = HalsOpts::<f64>::default();
        Self {
            max_iter: d.max_iter,
            tol: d.tol,
            eps: d.eps,
            check_every: d.check_every,
            nmf_init: "nndsvd".to_string(),
        }
    }
}

impl HalsOptsSpec {
    /// Resolve the keys into solver options.
    ///
    /// Unlike the R binding, an unrecognised `nmf_init` is an error rather
    /// than a silent fall back to NNDSVD.
    ///
    /// ### Params
    ///
    /// * `seed` - Seed for the random initialisation
    ///
    /// ### Returns
    ///
    /// The [HalsOpts], or an error naming an unrecognised `nmf_init`.
    pub fn into_opts<F: BixverseFloat>(self, seed: usize) -> Result<HalsOpts<F>, MethodsErrors> {
        let init = parse_nmf_init(&self.nmf_init, seed).ok_or_else(|| {
            CoreErrors::InvalidArgument(format!(
                "nmf_init must be 'nndsvd', 'svd' or 'random', got '{}'",
                self.nmf_init
            ))
        })?;
        Ok(HalsOpts::new(
            self.max_iter,
            F::from_f64(self.tol).unwrap(),
            F::from_f64(self.eps).unwrap(),
            self.check_every,
            init,
        ))
    }
}

/////////////
// Results //
/////////////

/// Result of a single NMF run.
pub struct NmfResult<F: BixverseFloat> {
    /// Left factor (m x k).
    pub w: Mat<F>,
    /// Right factor (k x n).
    pub h: Mat<F>,
    /// Frobenius squared error at the last evaluated point.
    pub final_loss: F,
    /// Number of outer iterations actually performed.
    pub n_iter: usize,
    /// True if `|loss_prev - loss| / max(||V||_F^2, 1) < tol` at an objective
    /// check before `max_iter`. The objective is evaluated every `check_every`
    /// iterations and compared with the previous check, so it needs at least two
    /// checks; `false` if `max_iter` ran out first.
    pub converged: bool,
}

//////////////
// NmfInput //
//////////////

/// Backend-agnostic view of V for HALS NMF. Implementations write the two
/// data-touching products into caller-owned buffers.
pub trait NmfInput<F: BixverseFloat> {
    /// Returns the shape
    ///
    /// ### Returns
    ///
    /// `(m, n)`.
    fn shape(&self) -> (usize, usize);

    /// The squared Frobenius norm `||V||_F^2`,
    ///
    /// Computed once at construction.
    ///
    /// ### Returns
    ///
    /// The squared Frobenius norm.
    fn sq_frob(&self) -> F;

    /// Compute W^T V.
    ///
    /// Writes the product `W^T V` into a caller-owned buffer.
    ///
    /// ### Params
    ///
    /// * `w` - Left factor, shape `m x k`.
    /// * `out` - Output buffer `k x n`. Overwritten on return.
    fn wt_v(&self, w: MatRef<F>, out: &mut Mat<F>);

    /// Compute V H^T.
    ///
    /// Writes the product `V H^T` into a caller-owned buffer.
    ///
    /// ### Params
    ///
    /// * `h` - Right factor, shape `k x n`.
    /// * `out` - Output buffer `m x k`. Overwritten on return.
    fn v_ht(&self, h: MatRef<F>, out: &mut Mat<F>);

    /// Restarts at rank `k` that should share their passes over V.
    ///
    /// One by default, for backends that gain nothing from sharing.
    ///
    /// ### Params
    ///
    /// * `k` - Number of components per restart, at least 1.
    ///
    /// ### Returns
    ///
    /// The number of restarts, at least 1.
    fn runs_per_pass(&self, _k: usize) -> usize {
        1
    }

    /// [`Self::wt_v`] for several left factors.
    ///
    /// Has to give the bits of one call per factor.
    ///
    /// ### Params
    ///
    /// * `ws` - Left factors, `m x k` each.
    /// * `outs` - Output buffers `k x n`, one per factor. Overwritten on
    ///   return.
    fn wt_v_many(&self, ws: &[MatRef<F>], outs: &mut [&mut Mat<F>]) {
        for (w, out) in ws.iter().zip(outs) {
            self.wt_v(*w, out);
        }
    }

    /// [`Self::v_ht`] for several right factors.
    ///
    /// Has to give the bits of one call per factor.
    ///
    /// ### Params
    ///
    /// * `hs` - Right factors, `k x n` each.
    /// * `outs` - Output buffers `m x k`, one per factor. Overwritten on
    ///   return.
    fn v_ht_many(&self, hs: &[MatRef<F>], outs: &mut [&mut Mat<F>]) {
        for (h, out) in hs.iter().zip(outs) {
            self.v_ht(*h, out);
        }
    }

    /// Top-k truncated SVD of V.
    ///
    /// Used to seed NNDSVD initialisation.
    ///
    /// ### Params
    ///
    /// * `k` - Number of singular triplets to compute.
    ///
    /// ### Returns
    ///
    /// The top-k [`SvdResults`], or a [`MethodsErrors`] if the decomposition
    /// fails.
    fn top_k_svd(&self, k: usize) -> Result<SvdResults<F>, MethodsErrors>;
}

/////////////
// Helpers //
/////////////

/// Parallelism of a `k x k` Gram, see [GRAM_PAR_MIN_OPS].
///
/// ### Params
///
/// * `long` - Length of the summed dimension.
/// * `k` - Number of components.
///
/// ### Returns
///
/// [`Par::Seq`] below the threshold, the hardware threads from it on.
fn gram_parallelism(long: usize, k: usize) -> Par {
    if long.saturating_mul(k * k) < GRAM_PAR_MIN_OPS {
        Par::Seq
    } else {
        faer_parallelism()
    }
}

/// Total usage of every cell, the denominator of its programme shares.
///
/// ### Params
///
/// * `usage` - Finite, non-negative usages, `k x n_cells`.
///
/// ### Returns
///
/// One total per cell, zero for a cell that uses no programme beyond the
/// solver's floor.
pub fn usage_totals(usage: MatRef<f64>) -> Vec<f64> {
    let mut totals: Vec<f64> = (0..usage.ncols())
        .map(|i| usage.col(i).iter().sum())
        .collect();
    let floor = MIN_USAGE_FRACTION * totals.iter().copied().fold(0.0, f64::max);
    for total in &mut totals {
        if *total < floor {
            *total = 0.0;
        }
    }
    totals
}

/// Gram matrix W^T W.
///
/// Computes the lower triangle via `gram`, then mirrors it into the upper half.
/// Sequential on short factors, parallel on long ones.
///
/// ### Params
///
/// * `w` - Left factor, shape `m x k`.
/// * `out` - Output buffer `k x k`. Overwritten on return.
pub fn gram_wt_w<F: BixverseFloat>(w: MatRef<F>, out: &mut Mat<F>) {
    let k = w.ncols();
    gram(
        out.as_mut(),
        BlockStructure::TriangularLower,
        Accum::Replace,
        w.transpose(),
        w,
        F::one(),
        gram_parallelism(w.nrows(), k),
    );
    for j in 0..k {
        for i in 0..j {
            out[(i, j)] = out[(j, i)];
        }
    }
}

/// Gram matrix H H^T.
///
/// Computes the lower triangle via `gram`, then mirrors it into the upper half.
/// Sequential on short factors, parallel on long ones.
///
/// ### Params
///
/// * `h` - Right factor, shape `k x n`.
/// * `out` - Output buffer `k x k`. Overwritten on return.
pub fn gram_h_ht<F: BixverseFloat>(h: MatRef<F>, out: &mut Mat<F>) {
    let k = h.nrows();
    gram(
        out.as_mut(),
        BlockStructure::TriangularLower,
        Accum::Replace,
        h,
        h.transpose(),
        F::one(),
        gram_parallelism(h.ncols(), k),
    );
    for j in 0..k {
        for i in 0..j {
            out[(i, j)] = out[(j, i)];
        }
    }
}

/// HALS row sweep for H.
///
/// For each rank component `r`, updates row `r` of `H` in-place:
///
/// `H[r,j] = max(eps, H[r,j] + (A[r,j] - (BH)[r,j]) / B[r,r])`.
///
/// ### Params
///
/// * `h` - Right factor `k x n`, updated in-place.
/// * `b` - Gram matrix `W^T W`, shape `k x k`.
/// * `a` - Product `W^T V`, shape `k x n`.
/// * `eps` - Non-negativity floor.
pub fn hals_sweep_rows<F>(h: &mut Mat<F>, b: MatRef<F>, a: MatRef<F>, eps: F)
where
    F: BixverseFloat + Send + Sync,
{
    let k = h.nrows();

    // Column j of H only reads and writes column j, so the whole r sweep runs
    // inside one pass over the columns.
    let b_rows: Vec<F> = (0..k)
        .flat_map(|r| (0..k).map(move |s| (r, s)))
        .map(|(r, s)| b[(r, s)])
        .collect();

    h.par_col_iter_mut()
        .with_min_len(HALS_COL_CHUNK)
        .enumerate()
        .for_each(|(j, col)| {
            let col = col.try_as_col_major_mut().unwrap().as_slice_mut();
            let a_col = a.col(j);
            for r in 0..k {
                let brr = b_rows[r * k + r];
                if brr <= F::zero() {
                    // A dead component (zero W column) would stay at 0 for every
                    // sweep if skipped; the floor lets the next W sweep see it.
                    col[r] = eps;
                    continue;
                }
                let inv_brr = F::one() / brr;
                let mut bh_rj = F::zero();
                for (&b_rs, &h_sj) in b_rows[r * k..(r + 1) * k].iter().zip(col.iter()) {
                    bh_rj += b_rs * h_sj;
                }
                let new_val = col[r] + (a_col[r] - bh_rj) * inv_brr;
                col[r] = if new_val > eps { new_val } else { eps };
            }
        });
}

/// HALS column sweep for W.
///
/// For each rank component `c`, updates column `c` of `W` in-place:
///
/// `W[i,c] = max(eps, W[i,c] + (C[i,c] - (WD)[i,c]) / D[c,c])`.
///
/// ### Params
///
/// * `w` - Left factor `m x k`, updated in-place.
/// * `d` - Gram matrix `H H^T`, shape `k x k`.
/// * `c_mat` - Product `V H^T`, shape `m x k`, with contiguous columns (a view
///   of a [`Mat`], not a transposed or strided one).
/// * `eps` - Non-negativity floor.
///
/// ### Panics
///
/// If the columns of `c_mat` are not contiguous.
pub fn hals_sweep_cols<F>(w: &mut Mat<F>, d: MatRef<F>, c_mat: MatRef<F>, eps: F)
where
    F: BixverseFloat + Send + Sync,
{
    let k = w.ncols();

    // Row i of W only reads and writes row i, so tiles of rows are processed
    // independently. Within a tile the sum over the components runs down whole
    // column pieces, which vectorises over the rows and keeps the order per
    // row.
    w.as_mut()
        .par_row_chunks_mut(HALS_ROW_TILE)
        .zip(c_mat.par_row_chunks(HALS_ROW_TILE))
        .for_each(|(mut tile, c_tile)| {
            let rows = tile.nrows();
            let mut wd = [F::zero(); HALS_ROW_TILE];
            for c in 0..k {
                let dcc = d[(c, c)];
                if dcc <= F::zero() {
                    // Same as in the row sweep: revive instead of skipping.
                    tile.rb_mut().col_mut(c).fill(eps);
                    continue;
                }
                let inv_dcc = F::one() / dcc;

                let wd = &mut wd[..rows];
                wd.fill(F::zero());
                for s in 0..k {
                    let d_sc = d[(s, c)];
                    let w_s = tile.rb().col(s).try_as_col_major().expect(CONTIGUOUS);
                    let w_s = w_s.as_slice();
                    for (sum, &w_is) in wd.iter_mut().zip(w_s) {
                        *sum += w_is * d_sc;
                    }
                }

                let w_c = tile
                    .rb_mut()
                    .col_mut(c)
                    .try_as_col_major_mut()
                    .expect(CONTIGUOUS);
                let c_c = c_tile
                    .col(c)
                    .try_as_col_major()
                    .expect(CONTIGUOUS)
                    .as_slice();
                for ((w_ic, &c_ic), &wd_ic) in w_c.as_slice_mut().iter_mut().zip(c_c).zip(&*wd) {
                    let new_val = *w_ic + (c_ic - wd_ic) * inv_dcc;
                    *w_ic = if new_val > eps { new_val } else { eps };
                }
            }
        });
}

/// Normalise columns of W to unit L2 norm.
///
/// Absorbs each column's norm into the corresponding row of H, keeping
/// the product W H invariant.
///
/// ### Params
///
/// * `w` - Left factor `m x k`, columns normalised in-place.
/// * `h` - Right factor `k x n`, rows rescaled in-place.
pub fn normalise_w_cols<F: BixverseFloat>(w: &mut Mat<F>, h: &mut Mat<F>) {
    let m = w.nrows();
    let k = w.ncols();
    let n = h.ncols();
    for c in 0..k {
        // f64 accumulator: `m` is the sample count, so on single-cell inputs this
        // is a sum over hundreds of thousands of positive terms. In `F = f32` the
        // norm drifts, and since it is the scale pushed into H it decides whether
        // W's columns really are unit length, which the consensus clustering
        // assumes.
        let mut sq_norm = 0f64;
        for i in 0..m {
            let x = w[(i, c)].to_f64().unwrap();
            sq_norm += x * x;
        }
        let norm = F::from_f64(sq_norm.sqrt()).unwrap();
        if norm <= F::zero() {
            continue;
        }
        let inv_norm = F::one() / norm;
        for i in 0..m {
            w[(i, c)] *= inv_norm;
        }
        for j in 0..n {
            h[(c, j)] *= norm;
        }
    }
}

/// Frobenius squared reconstruction error.
///
/// Evaluates `||V - WH||_F^2` via the expansion
/// `||V||_F^2 - 2<W^T V, H> + <W^T W, H H^T>`,
/// avoiding materialising W H. Always in `f64` to avoid issues with
/// catastrophic cancellation.
///
/// ### Params
///
/// * `sq_frob_v` - Precomputed `||V||_F^2`.
/// * `h` - Right factor `k x n`.
/// * `a` - Product `W^T V`, shape `k x n`.
/// * `b` - Gram matrix `W^T W`, shape `k x k`.
/// * `d` - Gram matrix `H H^T`, shape `k x k`.
///
/// ### Returns
///
/// The scalar reconstruction error.
pub fn compute_objective<F: BixverseFloat + Send + Sync>(
    sq_frob_v: F,
    h: MatRef<F>,
    a: MatRef<F>,
    b: MatRef<F>,
    d: MatRef<F>,
) -> F {
    let k = h.nrows();
    let n = h.ncols();

    let inner_ha: f64 = (0..n)
        .into_par_iter()
        .with_min_len(64)
        .map(|j| {
            let mut acc = 0f64;
            for r in 0..k {
                acc += h[(r, j)].to_f64().unwrap() * a[(r, j)].to_f64().unwrap();
            }
            acc
        })
        .reduce(|| 0f64, |x, y| x + y);

    let mut inner_bd = 0f64;
    for j in 0..k {
        for i in 0..k {
            inner_bd += b[(i, j)].to_f64().unwrap() * d[(i, j)].to_f64().unwrap();
        }
    }

    let result = sq_frob_v.to_f64().unwrap() - 2.0 * inner_ha + inner_bd;
    F::from_f64(result.max(0.0)).unwrap()
}

//////////
// Main //
//////////

/// Reject arguments the solver cannot honour.
///
/// ### Params
///
/// * `shape` - `(m, n)` of V.
/// * `k` - Number of components.
/// * `max_iter` - Maximum number of iterations.
/// * `check_every` - Cadence of the objective evaluation.
///
/// ### Returns
///
/// `Ok(())`, or [`CoreErrors::InvalidArgument`] naming the first bad argument.
pub fn check_solver_args(
    shape: (usize, usize),
    k: usize,
    max_iter: usize,
    check_every: usize,
) -> Result<(), MethodsErrors> {
    let max_k = shape.0.min(shape.1);
    let problem = if k == 0 || k > max_k {
        format!("NMF: k must be between 1 and min(m, n) = {max_k}, got {k}")
    } else if max_iter == 0 {
        "NMF: max_iter must be at least 1".to_string()
    } else if check_every == 0 {
        "NMF: check_every must be at least 1".to_string()
    } else {
        return Ok(());
    };
    Err(CoreErrors::InvalidArgument(problem).into())
}

/// Frobenius HALS NMF.
///
/// Runs HALS on any backend implementing [`NmfInput`]. Initialises W and H via
/// the strategy in `opts.init`, then alternates row and column HALS sweeps
/// until convergence or `max_iter` is reached. W columns are normalised after
/// each sweep.
///
/// ### Params
///
/// * `v` - Input matrix backend.
/// * `k` - Number of components.
/// * `opts` - Solver options; see [`HalsOpts`].
/// * `verbose` - If `0` -> silent or `1` for normal verbosity, `2` for detailed
///   verbosity.
///
/// ### Returns
///
/// An [`NmfResult`] containing W, H, the final reconstruction loss, the iter
/// count, and whether the loss change between two consecutive checks (every
/// `check_every` iterations), divided by `max(||V||_F^2, 1)`, fell below `tol`.
/// [`CoreErrors::InvalidArgument`] (wrapped in [`MethodsErrors::Core`]) if `k`
/// is 0 or above `min(m, n)`, or if `max_iter` or `check_every` is 0.
pub fn nmf_hals<F, In>(
    v: &In,
    k: usize,
    opts: &HalsOpts<F>,
    verbose: usize,
) -> Result<NmfResult<F>, MethodsErrors>
where
    F: BixverseFloat + Send + Sync,
    In: NmfInput<F> + Sync,
{
    let (m, n) = v.shape();
    check_solver_args((m, n), k, opts.max_iter, opts.check_every)?;

    let init = match &opts.init {
        NmfInit::Nndsvd => {
            let svd = v.top_k_svd(k)?;
            nndsvd_from_svd(&svd, k, m, n)?
        }
        NmfInit::Random { seed } => random_init(m, n, k, v.sq_frob(), *seed),
    };

    let mut init = Some(init);
    let mut result = None;
    hals_lockstep(
        v,
        opts,
        1,
        verbose,
        || init.take().map(|factors| (0, factors)),
        |_, res| result = Some(res),
    );
    Ok(result.expect("the one run handed in finishes"))
}

/// One HALS run in flight in [`hals_lockstep`].
struct HalsRun<F: BixverseFloat> {
    /// Number the caller gave the run.
    id: usize,
    /// Left factor (m x k).
    w: Mat<F>,
    /// Right factor (k x n).
    h: Mat<F>,
    /// `W^T V`.
    wtv: Mat<F>,
    /// `V H^T`.
    vht: Mat<F>,
    /// `W^T W`.
    wtw: Mat<F>,
    /// `H H^T`.
    hht: Mat<F>,
    /// Objective at the last check.
    last_loss: F,
    /// Outer iterations done.
    n_iter: usize,
    /// Whether the last two checks were within the tolerance.
    converged: bool,
}

impl<F: BixverseFloat + Send + Sync> HalsRun<F> {
    /// A run at its initial factors.
    ///
    /// ### Params
    ///
    /// * `id` - Number of the run.
    /// * `w` - Initial left factor, `m x k`.
    /// * `h` - Initial right factor, `k x n`.
    ///
    /// ### Returns
    ///
    /// The run, with all products still to be computed.
    fn new(id: usize, w: Mat<F>, h: Mat<F>) -> Self {
        let (m, n, k) = (w.nrows(), h.ncols(), w.ncols());
        Self {
            id,
            w,
            h,
            wtv: Mat::zeros(k, n),
            vht: Mat::zeros(m, k),
            wtw: Mat::zeros(k, k),
            hht: Mat::zeros(k, k),
            last_loss: F::infinity(),
            n_iter: 0,
            converged: false,
        }
    }

    /// Evaluate the objective if it is due, and decide whether to stop.
    ///
    /// It is due every `check_every` iterations and after the last one. Expects
    /// `W^T W` and `W^T V` of the current W.
    ///
    /// ### Params
    ///
    /// * `sq_frob` - Precomputed `||V||_F^2`.
    /// * `opts` - Solver options.
    /// * `verbosity` - Whether to report the objective.
    ///
    /// ### Returns
    ///
    /// `true` if the run is finished.
    fn check(&mut self, sq_frob: F, opts: &HalsOpts<F>, verbosity: Verbosity) -> bool {
        let scheduled = self.n_iter.is_multiple_of(opts.check_every);
        let last = self.n_iter == opts.max_iter;
        if self.n_iter == 0 || !(scheduled || last) {
            return false;
        }

        gram_h_ht(self.h.as_ref(), &mut self.hht);
        let loss = compute_objective(
            sq_frob,
            self.h.as_ref(),
            self.wtv.as_ref(),
            self.wtw.as_ref(),
            self.hht.as_ref(),
        );

        if scheduled && self.n_iter > opts.check_every {
            if verbosity.normal_verbosity() {
                println!(
                    "  NMF: Iteration {} out of {} - current loss: {:.2?}",
                    self.n_iter, opts.max_iter, loss
                );
            }
            let denom = if sq_frob > F::one() {
                sq_frob
            } else {
                F::one()
            };
            self.converged = (self.last_loss - loss).abs() / denom < opts.tol;
            if self.converged && verbosity.normal_verbosity() {
                println!("  NMF converged successfully after {} iters", self.n_iter)
            }
        }
        self.last_loss = loss;
        self.converged || last
    }
}

/// Run HALS on several initialisations at once, with shared passes over V.
///
/// Nearly all of the time goes into `W^T V` and `V H^T`, and a pass over V
/// costs little more for several runs than for one. The runs do not influence
/// each other: each gets the bits it would get alone. One that finishes makes
/// room for the next, so the passes stay full until the runs are used up.
///
/// ### Params
///
/// * `v` - Input matrix backend.
/// * `opts` - Solver options. The `init` field is ignored.
/// * `width` - Runs in flight, at least 1.
/// * `verbose` - Verbosity, see [`nmf_hals`].
/// * `next` - Hands out the number and the initial `(W, H)` of the next run.
/// * `done` - Receives the number and the result of every finished run.
fn hals_lockstep<F, In>(
    v: &In,
    opts: &HalsOpts<F>,
    width: usize,
    verbose: usize,
    mut next: impl FnMut() -> Option<(usize, (Mat<F>, Mat<F>))>,
    mut done: impl FnMut(usize, NmfResult<F>),
) where
    F: BixverseFloat + Send + Sync,
    In: NmfInput<F> + Sync,
{
    let sq_frob = v.sq_frob();
    let verbosity = parse_verbosity_level(verbose);
    let mut runs: Vec<HalsRun<F>> = Vec::with_capacity(width);

    loop {
        while runs.len() < width
            && let Some((id, (w, h))) = next()
        {
            runs.push(HalsRun::new(id, w, h));
        }
        if runs.is_empty() {
            return;
        }

        let (ws, mut outs): (Vec<_>, Vec<_>) =
            runs.iter_mut().map(|r| (r.w.as_ref(), &mut r.wtv)).unzip();
        v.wt_v_many(&ws, &mut outs);
        let finished: Vec<bool> = runs
            .par_iter_mut()
            .map(|r| {
                gram_wt_w(r.w.as_ref(), &mut r.wtw);
                if r.check(sq_frob, opts, verbosity) {
                    return true;
                }
                hals_sweep_rows(&mut r.h, r.wtw.as_ref(), r.wtv.as_ref(), opts.eps);
                gram_h_ht(r.h.as_ref(), &mut r.hht);
                false
            })
            .collect();
        for i in (0..runs.len()).rev().filter(|&i| finished[i]) {
            let run = runs.remove(i);
            done(
                run.id,
                NmfResult {
                    w: run.w,
                    h: run.h,
                    final_loss: run.last_loss,
                    n_iter: run.n_iter,
                    converged: run.converged,
                },
            );
        }
        if runs.is_empty() {
            continue;
        }

        let (hs, mut outs): (Vec<_>, Vec<_>) =
            runs.iter_mut().map(|r| (r.h.as_ref(), &mut r.vht)).unzip();
        v.v_ht_many(&hs, &mut outs);
        runs.par_iter_mut().for_each(|r| {
            hals_sweep_cols(&mut r.w, r.hht.as_ref(), r.vht.as_ref(), opts.eps);
            normalise_w_cols(&mut r.w, &mut r.h);
            r.n_iter += 1;
        });
    }
}

//////////////////////////
// Multiple run version //
//////////////////////////

/// Result of stabilised NMF across random restarts.
pub struct StabilisedNmfResult<F: BixverseFloat> {
    /// Column-bound W matrices across all runs, shape `m x (k * n_runs)`.
    /// Columns `i*k..(i+1)*k` are run `i`'s components.
    pub w_all: Mat<F>,
    /// Per-run H matrices, each `k x n`.
    pub h_per_run: Vec<Mat<F>>,
    /// Final reconstruction loss for each run.
    pub losses: Vec<F>,
    /// Convergence flag for each run.
    pub converged: Vec<bool>,
    /// Index of the run with the lowest final loss.
    pub best_idx: usize,
}

/// Stabilised NMF via random restarts.
///
/// Runs `nmf_hals` `n_runs` times with random initialisations seeded by
/// `base_seed + i` and column-binds the resulting `W` matrices for downstream
/// consensus clustering. Restarts share their passes over V where the backend
/// gains from it ([`NmfInput::runs_per_pass`]), which changes no bit of any of
/// them. The restarts run in the caller's rayon pool, with no pool of their
/// own: the restart level and the inner HALS products share the same threads
/// and work stealing divides them, so a caller that limits its pool limits
/// this function too. Up to `runs_per_pass` fits per thread can be in memory at
/// once, and never more than `n_runs`.
/// The sweeps do not depend on the pool size, but the loss is a parallel float
/// sum, so a fit right at `tol` can stop at another check.
/// The `init` field of `opts` is ignored; random init is always used.
///
/// ### Params
///
/// * `v` - Input matrix backend.
/// * `k` - Number of components per run.
/// * `n_runs` - Number of random restarts. Must be >= 1.
/// * `base_seed` - Seed offset; run `i` uses `base_seed + i`.
/// * `opts` - HALS options (init field ignored).
/// * `verbose` - If `0` -> silent or `1` for normal verbosity, `2` for detailed
///   verbosity.
///
/// ### Returns
///
/// A [`StabilisedNmfResult`] with column-bound `W`, per-run `H`, per-run
/// losses and convergence flags, and the index of the best run. The same
/// [`CoreErrors::InvalidArgument`] as [`nmf_hals`] for a bad `k`, `max_iter` or
/// `check_every`, and for `n_runs == 0`.
pub fn stabilised_nmf<F, In>(
    v: &In,
    k: usize,
    n_runs: usize,
    base_seed: u64,
    opts: &HalsOpts<F>,
    verbose: usize,
) -> Result<StabilisedNmfResult<F>, MethodsErrors>
where
    F: BixverseFloat + Send + Sync,
    In: NmfInput<F> + Sync,
{
    if n_runs == 0 {
        return Err(CoreErrors::InvalidArgument("NMF: n_runs must be at least 1".into()).into());
    }
    check_solver_args(v.shape(), k, opts.max_iter, opts.check_every)?;

    let verbosity = parse_verbosity_level(verbose);

    let (m, n) = v.shape();
    let width = v.runs_per_pass(k);
    let n_groups = n_runs.div_ceil(width).min(rayon::current_num_threads());
    let queue = AtomicUsize::new(0);
    let mut runs: Vec<(usize, NmfResult<F>)> = (0..n_groups)
        .into_par_iter()
        .flat_map_iter(|_| {
            let mut finished = Vec::new();
            hals_lockstep(
                v,
                opts,
                width,
                verbose.saturating_sub(1),
                || {
                    let i = queue.fetch_add(1, Ordering::Relaxed);
                    let seed = base_seed.wrapping_add(i as u64);
                    (i < n_runs).then(|| (i, random_init(m, n, k, v.sq_frob(), seed)))
                },
                |i, res| {
                    if verbosity.normal_verbosity() {
                        println!(" Finished stabilised NMF run: {}", i + 1);
                    }
                    finished.push((i, res));
                },
            );
            finished
        })
        .collect();
    runs.sort_unstable_by_key(|&(i, _)| i);
    let runs: Vec<NmfResult<F>> = runs.into_iter().map(|(_, res)| res).collect();

    let w_all = Mat::<F>::from_fn(m, k * n_runs, |row, col| {
        let run_idx = col / k;
        let comp_idx = col % k;
        runs[run_idx].w[(row, comp_idx)]
    });

    let losses: Vec<F> = runs.iter().map(|r| r.final_loss).collect();
    let converged: Vec<bool> = runs.iter().map(|r| r.converged).collect();
    let h_per_run: Vec<Mat<F>> = runs.into_iter().map(|r| r.h).collect();

    let best_idx = losses
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);

    Ok(StabilisedNmfResult {
        w_all,
        h_per_run,
        losses,
        converged,
        best_idx,
    })
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::methods::nmf_hals::dense::DenseInput;
    use crate::methods::nmf_hals::sparse::SparseInput;
    use faer::Mat;

    /// A cell at the solver's floor has no usage, a merely small one keeps its.
    #[test]
    fn usage_totals_drop_cells_at_the_solver_floor() {
        let usage = faer::mat![[3.0, 1e-10, 1e-3], [1.0, 1e-10, 0.0]];
        assert_eq!(usage_totals(usage.as_ref()), [4.0, 0.0, 1e-3]);
        assert_eq!(usage_totals(Mat::zeros(2, 2).as_ref()), [0.0, 0.0]);
    }

    /// The triangular matmul fills only the lower half, so the mirror step must
    /// complete W^T W.
    #[test]
    fn gram_wt_w_full_symmetric() {
        let (m, k) = (5, 3);
        let w: Mat<f64> = Mat::from_fn(m, k, |i, j| (i + j + 1) as f64);
        let mut out = Mat::<f64>::zeros(k, k);
        gram_wt_w(w.as_ref(), &mut out);
        for r in 0..k {
            for c in 0..k {
                let expected: f64 = (0..m).map(|i| w[(i, r)] * w[(i, c)]).sum();
                assert!((out[(r, c)] - expected).abs() < 1e-9);
            }
        }
    }

    /// Same mirror step for H H^T: both triangles must match the direct dot products.
    #[test]
    fn gram_h_ht_full_symmetric() {
        let (k, n) = (3, 5);
        let h: Mat<f64> = Mat::from_fn(k, n, |i, j| (i + j + 1) as f64);
        let mut out = Mat::<f64>::zeros(k, k);
        gram_h_ht(h.as_ref(), &mut out);
        for r in 0..k {
            for c in 0..k {
                let expected: f64 = (0..n).map(|j| h[(r, j)] * h[(c, j)]).sum();
                assert!((out[(r, c)] - expected).abs() < 1e-9);
            }
        }
    }

    /// The expanded Frobenius objective equals a direct `||V - WH||_F^2` without materialising WH.
    #[test]
    fn objective_matches_direct() {
        let (m, n, k) = (4, 3, 2);
        let v_mat: Mat<f64> = Mat::from_fn(m, n, |i, j| (i + j + 1) as f64);
        let w: Mat<f64> = Mat::from_fn(m, k, |i, j| (i + j + 1) as f64 * 0.1);
        let h: Mat<f64> = Mat::from_fn(k, n, |i, j| (i + j + 1) as f64 * 0.2);

        let mut sq_frob = 0.0;
        for i in 0..m {
            for j in 0..n {
                sq_frob += v_mat[(i, j)].powi(2);
            }
        }

        let mut direct = 0.0;
        for i in 0..m {
            for j in 0..n {
                let mut wh = 0.0;
                for r in 0..k {
                    wh += w[(i, r)] * h[(r, j)];
                }
                direct += (v_mat[(i, j)] - wh).powi(2);
            }
        }

        let input = DenseInput::new(v_mat.as_ref()).unwrap();
        let mut wtv = Mat::<f64>::zeros(k, n);
        let mut wtw = Mat::<f64>::zeros(k, k);
        let mut hht = Mat::<f64>::zeros(k, k);
        input.wt_v(w.as_ref(), &mut wtv);
        gram_wt_w(w.as_ref(), &mut wtw);
        gram_h_ht(h.as_ref(), &mut hht);

        let via = compute_objective(
            sq_frob,
            h.as_ref(),
            wtv.as_ref(),
            wtw.as_ref(),
            hht.as_ref(),
        );
        assert!((direct - via).abs() < 1e-8);
    }

    /// Column normalisation leaves W H invariant while driving every W column to unit L2 norm.
    #[test]
    fn normalise_preserves_product_and_unit_norms() {
        let (m, n, k) = (4, 3, 2);
        let mut w: Mat<f64> = Mat::from_fn(m, k, |i, j| (i + j + 1) as f64);
        let mut h: Mat<f64> = Mat::from_fn(k, n, |i, j| (i + j + 1) as f64);

        let mut before = Vec::with_capacity(m * n);
        for i in 0..m {
            for j in 0..n {
                let mut prod = 0.0;
                for r in 0..k {
                    prod += w[(i, r)] * h[(r, j)];
                }
                before.push(prod);
            }
        }

        normalise_w_cols(&mut w, &mut h);

        for c in 0..k {
            let mut sq = 0.0;
            for i in 0..m {
                sq += w[(i, c)].powi(2);
            }
            assert!((sq.sqrt() - 1.0).abs() < 1e-9);
        }

        let mut after = Vec::with_capacity(m * n);
        for i in 0..m {
            for j in 0..n {
                let mut prod = 0.0;
                for r in 0..k {
                    prod += w[(i, r)] * h[(r, j)];
                }
                after.push(prod);
            }
        }
        for (a, b) in after.iter().zip(before.iter()) {
            assert!((a - b).abs() < 1e-9);
        }
    }

    /// HALS recovers an exactly rank-k dense product with near-zero loss and non-negative factors.
    #[test]
    fn hals_recovers_rank_k_dense() {
        let (m, n, k) = (30, 20, 3);
        let w_true: Mat<f64> = Mat::from_fn(m, k, |i, j| ((i * 7 + j * 3) % 5 + 1) as f64);
        let h_true: Mat<f64> = Mat::from_fn(k, n, |i, j| ((i * 5 + j * 2) % 4 + 1) as f64);
        let v_mat: Mat<f64> = Mat::from_fn(m, n, |i, j| {
            let mut s = 0.0;
            for r in 0..k {
                s += w_true[(i, r)] * h_true[(r, j)];
            }
            s
        });

        let mut sq_frob_v = 0.0;
        for i in 0..m {
            for j in 0..n {
                sq_frob_v += v_mat[(i, j)].powi(2);
            }
        }

        let input = DenseInput::new(v_mat.as_ref()).unwrap();
        let opts = HalsOpts::<f64>::new(400, 1e-9, 1e-12, 5, NmfInit::Nndsvd);
        let res = nmf_hals(&input, k, &opts, 0).unwrap();

        let rel = res.final_loss / sq_frob_v;
        assert!(rel < 1e-3, "rel loss {rel}");

        for i in 0..m {
            for r in 0..k {
                assert!(res.w[(i, r)] >= 0.0);
            }
        }
        for r in 0..k {
            for j in 0..n {
                assert!(res.h[(r, j)] >= 0.0);
            }
        }
    }

    /// The sparse backend reaches the same low relative loss as the dense path on a rank-k product.
    #[test]
    fn hals_sparse_recovers_rank_k() {
        let (m, n, k) = (20, 15, 2);
        let w_true: Mat<f64> = Mat::from_fn(m, k, |i, j| {
            if (i + j) % 3 == 0 {
                (i + 1) as f64
            } else {
                0.0
            }
        });
        let h_true: Mat<f64> = Mat::from_fn(k, n, |i, j| ((i * 3 + j) % 4 + 1) as f64);
        let v_dense: Mat<f64> = Mat::from_fn(m, n, |i, j| {
            let mut s = 0.0;
            for r in 0..k {
                s += w_true[(i, r)] * h_true[(r, j)];
            }
            s
        });

        let mut sq_frob_v = 0.0;
        for i in 0..m {
            for j in 0..n {
                sq_frob_v += v_dense[(i, j)].powi(2);
            }
        }

        let csr = CompressedSparseData2::<f64, f64>::from_dense_matrix(
            v_dense.as_ref(),
            CompressedSparseFormat::Csr,
        );
        let sparse_in: SparseInput<f64, f64> = SparseInput::from_primary(&csr).unwrap();

        let opts = HalsOpts::<f64>::new(400, 1e-9, 1e-12, 10, NmfInit::Nndsvd);
        let res = nmf_hals(&sparse_in, k, &opts, 0).unwrap();

        let rel = res.final_loss / sq_frob_v;
        assert!(rel < 1e-2, "rel loss {rel}");
    }

    /// The converged flag is set, and iteration stops early, once the relative tolerance is met.
    #[test]
    fn hals_converged_flag_set_when_tol_met() {
        let (m, n, k) = (15, 10, 2);
        let w_true: Mat<f64> = Mat::from_fn(m, k, |i, j| ((i + 2 * j) % 4 + 1) as f64);
        let h_true: Mat<f64> = Mat::from_fn(k, n, |i, j| ((2 * i + j) % 3 + 1) as f64);
        let v_mat: Mat<f64> = Mat::from_fn(m, n, |i, j| {
            (0..k).map(|r| w_true[(i, r)] * h_true[(r, j)]).sum()
        });
        let input = DenseInput::new(v_mat.as_ref()).unwrap();
        let opts = HalsOpts::<f64>::new(1000, 1e-6, 1e-12, 5, NmfInit::Nndsvd);
        let res = nmf_hals(&input, k, &opts, 0).unwrap();
        assert!(res.converged);
        assert!(res.n_iter < 1000);
    }

    /// `best_idx` points at the run with the lowest final loss, not merely the first run.
    #[test]
    fn stabilised_nmf_best_idx_is_min_loss() {
        let (m, n, k) = (10, 8, 2);
        let n_runs = 5;
        let v_mat: Mat<f64> = Mat::from_fn(m, n, |i, j| (i * 2 + j + 1) as f64);
        let input = DenseInput::new(v_mat.as_ref()).unwrap();
        let opts = HalsOpts::<f64>::new(100, 1e-8, 1e-12, 10, NmfInit::Nndsvd);

        let res = stabilised_nmf(&input, k, n_runs, 0, &opts, 0).unwrap();

        let best_loss = res.losses[res.best_idx];
        for &loss in &res.losses {
            assert!(loss >= best_loss - 1e-12);
        }
    }

    /// The same base seed reproduces identical losses and W blocks, whatever order the restarts run in.
    #[test]
    fn stabilised_nmf_deterministic_with_same_seed() {
        let (m, n, k) = (10, 8, 2);
        let v_mat: Mat<f64> = Mat::from_fn(m, n, |i, j| (i + j + 1) as f64);
        let input = DenseInput::new(v_mat.as_ref()).unwrap();
        let opts = HalsOpts::<f64>::new(50, 1e-6, 1e-12, 10, NmfInit::Nndsvd);

        let res_a = stabilised_nmf(&input, k, 3, 123, &opts, 0).unwrap();
        let res_b = stabilised_nmf(&input, k, 3, 123, &opts, 0).unwrap();

        assert_eq!(res_a.losses.len(), res_b.losses.len());
        for run in 0..res_a.losses.len() {
            assert!((res_a.losses[run] - res_b.losses[run]).abs() < 1e-9);
        }
        for col in 0..res_a.w_all.ncols() {
            for row in 0..res_a.w_all.nrows() {
                assert!((res_a.w_all[(row, col)] - res_b.w_all[(row, col)]).abs() < 1e-9);
            }
        }
    }

    /// The best of several random restarts still recovers an exactly rank-k product.
    #[test]
    fn stabilised_nmf_recovers_rank_k() {
        let (m, n, k) = (25, 18, 2);
        let w_true: Mat<f64> = Mat::from_fn(m, k, |i, j| ((i * 3 + j) % 4 + 1) as f64);
        let h_true: Mat<f64> = Mat::from_fn(k, n, |i, j| ((i * 2 + j) % 3 + 1) as f64);
        let v_mat: Mat<f64> = Mat::from_fn(m, n, |i, j| {
            let mut s = 0.0;
            for r in 0..k {
                s += w_true[(i, r)] * h_true[(r, j)];
            }
            s
        });

        let mut sq_frob_v = 0.0;
        for i in 0..m {
            for j in 0..n {
                sq_frob_v += v_mat[(i, j)].powi(2);
            }
        }

        let input = DenseInput::new(v_mat.as_ref()).unwrap();
        let opts = HalsOpts::<f64>::new(300, 1e-8, 1e-12, 10, NmfInit::Nndsvd);

        let res = stabilised_nmf(&input, k, 5, 0, &opts, 0).unwrap();

        let rel = res.losses[res.best_idx] / sq_frob_v;
        assert!(rel < 1e-2, "best rel loss {rel}");
    }

    /// The `init` field is ignored: every restart uses random init, so the per-run W blocks differ.
    #[test]
    fn stabilised_nmf_ignores_init_field() {
        // Passing NmfInit::Nndsvd in opts should not produce identical W columns
        // across runs: random init must override.
        let (m, n, k) = (10, 8, 2);
        let v_mat: Mat<f64> = Mat::from_fn(m, n, |i, j| (i + j + 1) as f64);
        let input = DenseInput::new(v_mat.as_ref()).unwrap();
        let opts = HalsOpts::<f64>::new(20, 1e-3, 1e-12, 10, NmfInit::Nndsvd);

        let res = stabilised_nmf(&input, k, 3, 0, &opts, 0).unwrap();

        // Runs 0 and 1 use different seeds, so their W blocks should differ.
        let mut max_diff = 0.0_f64;
        for col in 0..k {
            for row in 0..m {
                let a = res.w_all[(row, col)];
                let b = res.w_all[(row, col + k)];
                let d = (a - b).abs();
                if d > max_diff {
                    max_diff = d;
                }
            }
        }
        assert!(max_diff > 1e-6, "init field was not overridden to Random");
    }

    /// Random-init fits are bitwise identical for any pool size, dense and
    /// sparse, for a single fit and for the restart loop.
    #[test]
    fn random_init_results_are_bitwise_independent_of_thread_count() {
        let v = Mat::<f64>::from_fn(300, 200, |i, j| {
            ((i * 31 + j * 17 + (i * j) % 7) % 13) as f64 / 3.0 + 0.1
        });
        let dense = DenseInput::new(v.as_ref()).unwrap();
        let csr = CompressedSparseData2::<f64, f64>::from_dense_matrix(
            v.as_ref(),
            CompressedSparseFormat::Csr,
        );
        let sparse: SparseInput<f64, f64> = SparseInput::from_primary(&csr).unwrap();
        let opts = HalsOpts::<f64>::new(30, 1e-9, 1e-12, 5, NmfInit::Random { seed: 5 });

        fn fingerprint<In: NmfInput<f64> + Sync>(
            input: &In,
            opts: &HalsOpts<f64>,
            threads: usize,
        ) -> (Vec<u64>, Vec<u64>) {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let one = nmf_hals(input, 4, opts, 0).unwrap();
                let many = stabilised_nmf(input, 4, 6, 9, opts, 0).unwrap();
                let bits = |m: &Mat<f64>| {
                    (0..m.ncols())
                        .flat_map(|j| (0..m.nrows()).map(move |i| (i, j)))
                        .map(|(i, j)| m[(i, j)].to_bits())
                        .collect::<Vec<u64>>()
                };
                (bits(&one.w), bits(&many.w_all))
            })
        }

        let ref_dense = fingerprint(&dense, &opts, 1);
        let ref_sparse = fingerprint(&sparse, &opts, 1);
        for t in [2, 4, 16] {
            assert!(fingerprint(&dense, &opts, t) == ref_dense, "dense t={t}");
            assert!(fingerprint(&sparse, &opts, t) == ref_sparse, "sparse t={t}");
        }
    }

    /// Restarts that share their passes over V end with the bits, the loss and
    /// the iteration count each has alone, whether they stop early or not.
    #[test]
    fn shared_passes_leave_every_restart_unchanged() {
        let v = Mat::<f32>::from_fn(300, 200, |i, j| {
            let x = (i * 31 + j * 17 + (i * j) % 7) % 13;
            if x < 6 { x as f32 / 3.0 } else { 0.0 }
        });
        let csr = CompressedSparseData2::<f32, f32>::from_dense_matrix(
            v.as_ref(),
            CompressedSparseFormat::Csr,
        );
        let input: SparseInput<f32, f32> = SparseInput::from_primary(&csr).unwrap();
        let (n_runs, seed) = (11, 9);

        let mut stops = Vec::new();
        for (k, max_iter) in [(4, 200), (7, 33), (30, 6)] {
            let opts = HalsOpts::<f32>::new(max_iter, 1e-4, 1e-10, 5, NmfInit::Nndsvd);
            let many = stabilised_nmf(&input, k, n_runs, seed, &opts, 0).unwrap();
            for i in 0..n_runs {
                let init = NmfInit::Random {
                    seed: seed + i as u64,
                };
                let one = nmf_hals(
                    &input,
                    k,
                    &HalsOpts {
                        init,
                        ..opts.clone()
                    },
                    0,
                )
                .unwrap();
                assert_eq!(many.w_all.subcols(i * k, k), one.w, "k={k} run {i}");
                assert_eq!(many.h_per_run[i], one.h, "k={k} run {i}");
                assert_eq!(many.losses[i], one.final_loss, "k={k} run {i}");
                assert_eq!(many.converged[i], one.converged, "k={k} run {i}");
                stops.push(one.n_iter);
            }
        }
        assert!(input.runs_per_pass(4) > 1 && input.runs_per_pass(30) == 1);
        stops.truncate(n_runs);
        assert!(
            stops.iter().any(|&n| n != stops[0]),
            "all runs stopped together, so no slot was refilled: {stops:?}"
        );
    }

    /// The tiled W sweep gives the bits of the row by row formula, over a full
    /// and a partial tile and with a dead component.
    #[test]
    fn sweep_cols_is_bit_identical_to_the_plain_loop() {
        let (m, k, eps) = (HALS_ROW_TILE + 37, 5, 1e-6_f32);
        let entry = |a: usize, b: usize| ((a * 31 + b * 17) % 97) as f32 / 7.0;
        let c_mat = Mat::from_fn(m, k, |i, r| entry(i, r + 3) * 9.0);
        let d = Mat::from_fn(k, k, |a, b| if a == 2 { 0.0 } else { entry(a + b, a * b) });

        let mut got = Mat::from_fn(m, k, entry);
        let mut want = got.clone();
        hals_sweep_cols(&mut got, d.as_ref(), c_mat.as_ref(), eps);
        for i in 0..m {
            for c in 0..k {
                if d[(c, c)] <= 0.0 {
                    want[(i, c)] = eps;
                    continue;
                }
                let mut wd = 0.0_f32;
                for s in 0..k {
                    wd += want[(i, s)] * d[(s, c)];
                }
                want[(i, c)] = (want[(i, c)] + (c_mat[(i, c)] - wd) * (1.0 / d[(c, c)])).max(eps);
            }
        }
        assert_eq!(got, want);
    }

    /// Grams on both sides of the parallel threshold are bitwise identical for
    /// any pool size. `k = 12` and `k = 20` take different faer kernels.
    #[test]
    fn grams_are_bitwise_independent_of_thread_count() {
        for k in [12usize, 20] {
            let cut = GRAM_PAR_MIN_OPS.div_ceil(k * k);
            assert!(matches!(gram_parallelism(cut - 1, k), Par::Seq));
            assert!(matches!(gram_parallelism(cut, k), Par::Rayon(_)));
            for long in [cut - 1, cut] {
                let w =
                    Mat::<f32>::from_fn(long, k, |i, j| ((i * 31 + j * 17) % 101) as f32 / 101.0);
                let h = w.transpose().to_owned();
                let bits = |threads: usize| {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    let mut b = Mat::<f32>::zeros(k, k);
                    let mut d = Mat::<f32>::zeros(k, k);
                    pool.install(|| {
                        gram_wt_w(w.as_ref(), &mut b);
                        gram_h_ht(h.as_ref(), &mut d);
                    });
                    (0..k)
                        .flat_map(|j| (0..k).map(move |i| (i, j)))
                        .flat_map(|ij| [b[ij].to_bits(), d[ij].to_bits()])
                        .collect::<Vec<u32>>()
                };
                let reference = bits(1);
                for threads in [2, 4, 16] {
                    assert!(bits(threads) == reference, "k={k} long={long} t={threads}");
                }
            }
        }
    }

    /// Fixed, deterministic, full-rank 40 x 30 input for the golden snapshot.
    fn golden_input() -> Mat<f64> {
        Mat::from_fn(40, 30, |i, j| {
            ((i * 31 + j * 17 + (i * j) % 7) % 13) as f64 / 3.0 + 0.1
        })
    }

    /// Snapshot of the solver's exact output on [golden_input]. It pins `nmf_hals`
    /// (NNDSVD), `stabilised_nmf` and `nmf_consensus` bit for bit, so any change
    /// to results shows up as a diff here rather than going unnoticed.
    #[test]
    fn golden_snapshot() {
        use crate::methods::nmf_hals::consensus::nmf_consensus;

        let v = golden_input();
        let input = DenseInput::new(v.as_ref()).unwrap();
        let opts = HalsOpts::<f64>::new(60, 1e-6, 1e-12, 5, NmfInit::Nndsvd);

        let single = nmf_hals(&input, 4, &opts, 0).unwrap();
        assert_rel(single.final_loss, f64::from_bits(4651834230142658904));
        assert_eq!(single.n_iter, 60);

        let restarts = stabilised_nmf(&input, 4, 4, 7, &opts, 0).unwrap();
        let expected = [
            4652037636924052272u64,
            4651841454221381416,
            4651991992039065600,
            4651940332472103712,
        ];
        assert_eq!(restarts.losses.len(), expected.len());
        for (l, b) in restarts.losses.iter().zip(expected) {
            assert_rel(*l, f64::from_bits(b));
        }

        let cons = nmf_consensus(&input, 3, 6, 11, &opts, None, 0).unwrap();
        let labels: Vec<usize> = cons.clusters.labels.iter().map(|l| l.unwrap()).collect();
        assert_eq!(
            labels,
            [2, 0, 1, 2, 1, 0, 0, 1, 2, 0, 2, 1, 1, 0, 2, 2, 0, 1]
        );
        assert_rel(cons.clusters.stability, f64::from_bits(4605187366728236789));
        assert_rel(cons.error, f64::from_bits(4594769138845319200));
    }

    /// Relative 1e-6: loose enough for BLAS / FMA / SIMD-width drift across
    /// machines (the values were bit-identical through every PR 0 commit on
    /// x86), tight enough that any real behaviour change fails.
    fn assert_rel(got: f64, want: f64) {
        assert!(
            (got - want).abs() <= 1e-6 * want.abs(),
            "golden drift: got {got:e}, want {want:e}"
        );
    }

    /// A dense backend whose SVD reports exactly zero singular values past
    /// `rank`, the way NNDSVD meets a k above the numerical rank. The dense SVD
    /// itself returns tiny non-zero values there, which would not exercise the
    /// dead-component path.
    struct ZeroTailInput<'a> {
        inner: DenseInput<'a, f64>,
        rank: usize,
    }

    impl NmfInput<f64> for ZeroTailInput<'_> {
        fn shape(&self) -> (usize, usize) {
            self.inner.shape()
        }
        fn sq_frob(&self) -> f64 {
            self.inner.sq_frob()
        }
        fn wt_v(&self, w: MatRef<f64>, out: &mut Mat<f64>) {
            self.inner.wt_v(w, out)
        }
        fn v_ht(&self, h: MatRef<f64>, out: &mut Mat<f64>) {
            self.inner.v_ht(h, out)
        }
        fn top_k_svd(&self, k: usize) -> Result<SvdResults<f64>, MethodsErrors> {
            let mut svd = self.inner.top_k_svd(k)?;
            for s in svd.s.iter_mut().skip(self.rank) {
                *s = 0.0;
            }
            Ok(svd)
        }
    }

    /// A component NNDSVD leaves at exactly zero (k above the rank) must be
    /// revived by the sweeps rather than stay dead for the whole fit.
    #[test]
    fn nndsvd_dead_components_are_revived() {
        let (m, n, k, rank) = (12, 10, 4, 2);
        let w_true: Mat<f64> = Mat::from_fn(m, rank, |i, j| ((i * 3 + j) % 4 + 1) as f64);
        let h_true: Mat<f64> = Mat::from_fn(rank, n, |i, j| ((i * 2 + j) % 3 + 1) as f64);
        let v_mat: Mat<f64> = Mat::from_fn(m, n, |i, j| {
            (0..rank).map(|r| w_true[(i, r)] * h_true[(r, j)]).sum()
        });
        let input = ZeroTailInput {
            inner: DenseInput::new(v_mat.as_ref()).unwrap(),
            rank,
        };
        let opts = HalsOpts::<f64>::new(50, 1e-9, 1e-10, 5, NmfInit::Nndsvd);

        let res = nmf_hals(&input, k, &opts, 0).unwrap();

        for c in 0..k {
            assert!(
                (0..m).any(|i| res.w[(i, c)] > 0.0),
                "W column {c} is all zero"
            );
            assert!((0..n).any(|j| res.h[(c, j)] > 0.0), "H row {c} is all zero");
        }
        assert!(res.final_loss.is_finite());
    }

    /// Arguments the solver cannot honour are an `Err`, not a panic, an
    /// infinite loss or a silently disabled convergence check.
    #[test]
    fn solver_rejects_invalid_arguments() {
        let v_mat: Mat<f64> = Mat::from_fn(10, 8, |i, j| (i + 2 * j + 1) as f64);
        let input = DenseInput::new(v_mat.as_ref()).unwrap();
        let ok = HalsOpts::<f64>::new(20, 1e-6, 1e-12, 5, NmfInit::Nndsvd);
        let random = HalsOpts::<f64>::new(20, 1e-6, 1e-12, 5, NmfInit::Random { seed: 1 });
        let invalid = |r: Result<_, MethodsErrors>| {
            matches!(r, Err(MethodsErrors::Core(CoreErrors::InvalidArgument(_))))
        };

        // k = 0 and k above min(m, n), for both initialisations (random init
        // used to run on a k above the rank without complaint).
        assert!(invalid(nmf_hals(&input, 0, &ok, 0).map(|_| ())));
        assert!(invalid(nmf_hals(&input, 9, &ok, 0).map(|_| ())));
        assert!(invalid(nmf_hals(&input, 9, &random, 0).map(|_| ())));
        let mut opts = ok.clone();
        opts.max_iter = 0;
        assert!(invalid(nmf_hals(&input, 2, &opts, 0).map(|_| ())));
        let mut opts = ok.clone();
        opts.check_every = 0;
        assert!(invalid(nmf_hals(&input, 2, &opts, 0).map(|_| ())));
        // k = min(m, n) is still allowed.
        assert!(nmf_hals(&input, 8, &random, 0).is_ok());

        assert!(invalid(stabilised_nmf(&input, 2, 0, 0, &ok, 0).map(|_| ())));
        assert!(invalid(stabilised_nmf(&input, 0, 2, 0, &ok, 0).map(|_| ())));
        assert!(invalid(stabilised_nmf(&input, 9, 2, 0, &ok, 0).map(|_| ())));
        let mut opts = ok.clone();
        opts.max_iter = 0;
        assert!(invalid(
            stabilised_nmf(&input, 2, 2, 0, &opts, 0).map(|_| ())
        ));
    }
}
