//! Sparse backend for NMF. Holds the chosen layer of V as CSC and CSR with
//! storage type `S`; widens to compute type `F` per element inside the
//! spMM kernel behind both products.

use faer::{ColRef, Mat, MatMut, MatRef};
use num_traits::{Float, ToPrimitive};
use rayon::prelude::*;

use super::NmfInput;
use crate::prelude::*;
use bixverse_core::core::math::pca_svd::SvdResults;
use bixverse_core::core::math::sparse::{RowBlock, accumulate_rows, sparse_svd_lanczos};
use bixverse_core::core::math::vector_helpers::sum_sq_f64;

////////////
// Consts //
////////////

/// Rows of the dense factors copied to row-major at once. The tile stays in the
/// L1 cache, so every column is read and every row written in one stretch
const PACK_ROW_TILE: usize = 256;

/// Lines of V per task. Their sums are staged row-major and written out column
/// by column, one cache line of `f32` each
const LINE_TILE: usize = 16;

/// Columns of dense factors one pass over V serves, summed over the restarts
/// that share it. More of them share the cost of reading V, but stretch the
/// rows of W over more cache lines. The optimum is flat, so the value is not
/// tuned finely
const PASS_COLUMNS: usize = 24;

/////////////
// Helpers //
/////////////

/// Squared Frobenius norm of a flat data buffer.
///
/// Accumulates in `f64` via [`sum_sq_f64`] and casts once, rather than summing
/// in `F`: summing in `f32` loses several per cent at large nnz, and that error
/// lands directly in every relative loss the solver reports.
///
/// ### Params
///
/// * `data` - Flat non-zero value buffer.
///
/// ### Returns
///
/// The scalar `||V||_F^2`.
fn compute_sq_frob<S, F>(data: &[S]) -> F
where
    S: BixverseNumeric + ToPrimitive,
    F: BixverseFloat,
{
    F::from_f64(sum_sq_f64(data)).unwrap()
}

/// Sparse times several dense factors, parallel over the compressed axis of V.
///
/// `out[(i, r)] = sum over the entries of line i of V of v * x[(minor, r)]`,
/// for every pair of `xs` and `outs`. The CSC of V with `W` gives `(W^T V)^T`,
/// the CSR of V with `H^T` gives `V H^T`. All factors share one pass over V, as
/// reading an entry costs more than another vector of multiply-adds.
///
/// ### Params
///
/// * `v` - V compressed along the rows of `outs`.
/// * `xs` - Dense factors, `n_minor x k` each.
/// * `outs` - Outputs, `n_major x k` each. Overwritten on return.
fn spmm<S, F>(v: &CompressedSparseData2<S>, xs: &[MatRef<F>], outs: Vec<MatMut<F>>)
where
    S: BixverseNumeric + Into<F> + Sync,
    F: BixverseFloat + Send + Sync,
{
    // row-major, so the entries picked by a non-zero are contiguous
    let columns: Vec<ColRef<F>> = xs.iter().flat_map(|x| x.col_iter()).collect();
    let mut rows = RowBlock::<F>::zeros(xs[0].nrows(), columns.len());
    let width = rows.width();
    rows.as_mut_slice()
        .par_chunks_mut(PACK_ROW_TILE * width)
        .enumerate()
        .for_each(|(t, tile)| {
            let n_rows = tile.len() / width;
            for (r, col) in columns.iter().enumerate() {
                let col = col.subrows(t * PACK_ROW_TILE, n_rows);
                for (row, &x) in tile.chunks_exact_mut(width).zip(col.iter()) {
                    row[r] = x;
                }
            }
        });

    // the piece of every output that belongs to a tile of lines
    let n_tiles = outs[0].nrows().div_ceil(LINE_TILE);
    let mut pieces: Vec<Vec<MatMut<F>>> = (0..n_tiles).map(|_| Vec::new()).collect();
    for out in outs {
        pieces
            .par_iter_mut()
            .zip(out.par_row_chunks_mut(LINE_TILE))
            .for_each(|(tile, piece)| tile.push(piece));
    }

    pieces.into_par_iter().enumerate().for_each_init(
        || vec![F::zero(); LINE_TILE * width],
        |sums, (t, tile)| {
            let n_lines = tile[0].nrows();
            for (line, acc) in sums.chunks_exact_mut(width).take(n_lines).enumerate() {
                let i = t * LINE_TILE + line;
                let start = v.indptr[i] as usize;
                let end = v.indptr[i + 1] as usize;
                accumulate_rows(&v.indices[start..end], &v.data[start..end], &rows, acc);
            }
            let columns = tile.into_iter().flat_map(|piece| piece.col_iter_mut());
            for (r, col) in columns.enumerate() {
                for (slot, acc) in col.iter_mut().zip(sums.chunks_exact(width)) {
                    *slot = acc[r];
                }
            }
        },
    );
}

//////////
// Main //
//////////

/// Sparse NMF input backed by a matched (CSR, CSC) pair.
///
/// Validates non-negativity and finiteness once at construction, then computes
/// and caches `||V||_F^2`.
#[derive(Debug)]
pub struct SparseInput<S, F>
where
    S: BixverseNumeric + Into<F> + Float,
    F: BixverseFloat,
{
    /// CSR layout of V, used for `V H^T`.
    csr: CompressedSparseData2<S>,
    /// CSC layout of V, used for `W^T V`.
    csc: CompressedSparseData2<S>,
    /// Cached `||V||_F^2`.
    sq_frob: F,
    /// Logical shape `(m, n)` of V.
    shape: (usize, usize),
}

impl<S, F> SparseInput<S, F>
where
    S: BixverseNumeric + BixverseSimd + Into<F> + Float + Clone,
    F: BixverseFloat + BixverseSimd + std::iter::Sum,
{
    /// Construct a [`SparseInput`] from the primary data layer of `matrix`.
    ///
    /// Casts and validates a copy of `data`, derives the transpose, and builds
    /// the matched (CSR, CSC) pair.
    ///
    /// ### Params
    ///
    /// * `matrix` - Source sparse matrix whose `data` field is used.
    ///
    /// ### Returns
    ///
    /// A [`SparseInput`], or [`MethodsErrors::NmfNonFinite`] /
    /// [`MethodsErrors::NmfNonNegativeViolated`] if validation fails.
    pub fn from_primary<T, U>(matrix: &CompressedSparseData2<T, U>) -> Result<Self, MethodsErrors>
    where
        T: BixverseNumeric + Into<S>,
        U: BixverseNumeric,
    {
        Self::from_values(
            matrix.data.iter().map(|&v| v.into()).collect(),
            matrix.indices.clone(),
            matrix.indptr.clone(),
            matrix.cs_type,
            matrix.shape,
        )
    }

    /// Construct a [`SparseInput`] from the secondary data layer of `matrix`.
    ///
    /// Casts and validates `data_2`, derives the transpose, and builds the
    /// matched (CSR, CSC) pair. Intended for the log1p-normalised layer in the
    /// single-cell case.
    ///
    /// ### Params
    ///
    /// * `matrix` - Source sparse matrix whose `data_2` field is used.
    ///
    /// ### Returns
    ///
    /// A [`SparseInput`], or [`CoreErrors::Data2NotAvailable`] if
    /// `data_2` is absent, or [`MethodsErrors::NmfNonFinite`] /
    /// [`MethodsErrors::NmfNonNegativeViolated`] if validation fails.
    pub fn from_secondary<T, U>(matrix: &CompressedSparseData2<T, U>) -> Result<Self, MethodsErrors>
    where
        T: BixverseNumeric,
        U: BixverseNumeric + Into<S>,
    {
        let values = matrix
            .data_2
            .as_ref()
            .ok_or(CoreErrors::Data2NotAvailable)?;
        Self::from_values(
            values.iter().map(|&v| v.into()).collect(),
            matrix.indices.clone(),
            matrix.indptr.clone(),
            matrix.cs_type,
            matrix.shape,
        )
    }

    /// Construct a [`SparseInput`] from a matrix nobody else needs.
    ///
    /// Keeps the buffers as one of the two layouts, so the peak is the matched
    /// pair itself.
    ///
    /// ### Params
    ///
    /// * `matrix` - Source sparse matrix, either layout. Consumed.
    /// * `use_second_layer` - Factorise `data_2` rather than `data`.
    ///
    /// ### Returns
    ///
    /// The [`SparseInput`], or the errors of [`Self::from_primary`] and
    /// [`Self::from_secondary`].
    pub fn from_owned(
        matrix: CompressedSparseData2<S>,
        use_second_layer: bool,
    ) -> Result<Self, MethodsErrors> {
        let values = if use_second_layer {
            matrix.data_2.ok_or(CoreErrors::Data2NotAvailable)?
        } else {
            matrix.data
        };
        Self::from_values(
            values,
            matrix.indices,
            matrix.indptr,
            matrix.cs_type,
            matrix.shape,
        )
    }

    /// Validate the values, derive the transpose and cache the norm.
    ///
    /// ### Params
    ///
    /// * `data` - Non-zero values.
    /// * `indices` - Minor index of every value.
    /// * `indptr` - Offsets of the major axis.
    /// * `cs_type` - Layout of the three.
    /// * `shape` - Logical shape `(m, n)` of V.
    ///
    /// ### Returns
    ///
    /// A [`SparseInput`], or [`MethodsErrors::NmfNonFinite`] /
    /// [`MethodsErrors::NmfNonNegativeViolated`] if validation fails.
    fn from_values(
        data: Vec<S>,
        indices: Vec<u32>,
        indptr: Vec<u64>,
        cs_type: CompressedSparseFormat,
        shape: (usize, usize),
    ) -> Result<Self, MethodsErrors> {
        for v in &data {
            if !v.is_finite() {
                return Err(MethodsErrors::NmfNonFinite);
            }
            if *v < S::zero() {
                return Err(MethodsErrors::NmfNonNegativeViolated);
            }
        }

        let source = CompressedSparseData2 {
            data,
            indices,
            indptr,
            cs_type,
            data_2: None,
            shape,
        };
        let other = source.transform_single_layer(false)?;
        let (csr, csc) = if source.cs_type.is_csr() {
            (source, other)
        } else {
            (other, source)
        };
        let sq_frob = compute_sq_frob::<S, F>(&csr.data);

        Ok(Self {
            csr,
            csc,
            sq_frob,
            shape,
        })
    }

    /// The CSR layout of V, used for `V H^T`.
    ///
    /// Exposed so a GPU backend can upload the already-validated matched pair
    /// rather than rebuilding and revalidating it.
    ///
    /// ### Returns
    ///
    /// A reference to the CSR layer.
    pub fn csr(&self) -> &CompressedSparseData2<S> {
        &self.csr
    }

    /// The CSC layout of V, used for `W^T V`.
    ///
    /// Exposed for the same reason as [`Self::csr`].
    ///
    /// ### Returns
    ///
    /// A reference to the CSC layer.
    pub fn csc(&self) -> &CompressedSparseData2<S> {
        &self.csc
    }
}

/// NmfInput trait implementation for [SparseInput]
impl<S, F> NmfInput<F> for SparseInput<S, F>
where
    S: BixverseNumeric + BixverseSimd + Into<F> + Float + Clone + Sync,
    F: BixverseFloat + BixverseSimd + Send + Sync + std::iter::Sum,
{
    fn shape(&self) -> (usize, usize) {
        self.shape
    }

    fn sq_frob(&self) -> F {
        self.sq_frob
    }

    fn wt_v(&self, w: MatRef<F>, out: &mut Mat<F>) {
        self.wt_v_many(&[w], &mut [out]);
    }

    fn v_ht(&self, h: MatRef<F>, out: &mut Mat<F>) {
        self.v_ht_many(&[h], &mut [out]);
    }

    /// Restarts of rank `k` that share one pass over V, at least one.
    fn runs_per_pass(&self, k: usize) -> usize {
        (PASS_COLUMNS / k).max(1)
    }

    /// `W^T V` for every `W` in one pass over the CSC copy of V.
    fn wt_v_many(&self, ws: &[MatRef<F>], outs: &mut [&mut Mat<F>]) {
        let outs = outs.iter_mut().map(|o| o.as_mut().transpose_mut());
        spmm::<S, F>(&self.csc, ws, outs.collect());
    }

    /// `V H^T` for every `H` in one pass over the CSR copy of V.
    fn v_ht_many(&self, hs: &[MatRef<F>], outs: &mut [&mut Mat<F>]) {
        let hs: Vec<MatRef<F>> = hs.iter().map(|h| h.transpose()).collect();
        spmm::<S, F>(
            &self.csr,
            &hs,
            outs.iter_mut().map(|o| o.as_mut()).collect(),
        );
    }

    fn top_k_svd(&self, k: usize) -> Result<SvdResults<F>, MethodsErrors> {
        sparse_svd_lanczos::<S, S, F>(&self.csr, k, 42, false, None, None, None).map_err(Into::into)
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::methods::nmf_hals::dense::DenseInput;
    use faer::Mat;

    /// One 3x4 matrix in both CSR and dense form, for sparse against dense parity checks.
    fn fixture_csr() -> (CompressedSparseData2<f64, f64>, Mat<f64>) {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let indices: Vec<u32> = vec![0, 2, 1, 3, 0, 3];
        let indptr: Vec<u64> = vec![0, 2, 4, 6];
        let csr =
            CompressedSparseData2::<f64, f64>::new_csr(&data, &indices, &indptr, None, (3, 4));
        let dense = Mat::from_fn(3, 4, |i, j| match (i, j) {
            (0, 0) => 1.0,
            (0, 2) => 2.0,
            (1, 1) => 3.0,
            (1, 3) => 4.0,
            (2, 0) => 5.0,
            (2, 3) => 6.0,
            _ => 0.0,
        });
        (csr, dense)
    }

    /// `||V||_F^2` over the non-zeros has to be accurate on data where summing
    /// in `F` visibly is not. Sparse is the path where this bites hardest,
    /// because the term count is the non-zero count.
    #[test]
    fn sq_frob_survives_a_swamped_accumulator() {
        // One leading non-zero squaring to 1e8, then a million ones. At 1e8 the
        // f32 spacing is 8, so a running f32 total swallows every one of them.
        let n_ones = 1_000_000usize;
        let mut data = vec![1e4f32];
        data.extend(std::iter::repeat_n(1.0f32, n_ones));
        let nnz = data.len();
        let indices: Vec<u32> = (0..nnz as u32).collect();
        let indptr: Vec<u64> = vec![0, nnz as u64];
        let csr =
            CompressedSparseData2::<f32, f32>::new_csr(&data, &indices, &indptr, None, (1, nnz));

        let sparse_in: SparseInput<f32, f32> = SparseInput::from_primary(&csr).unwrap();
        let exact = 1e8 + n_ones as f64;
        let got = sparse_in.sq_frob() as f64;
        assert!(
            (got - exact).abs() <= 1e-5 * exact,
            "sq_frob is off: got {got}, exact {exact}"
        );

        let naive = data.iter().fold(0f32, |acc, &v| acc + v * v) as f64;
        assert!(
            (naive - exact).abs() > 0.005 * exact,
            "the f32 reference was supposed to be visibly wrong, so this test proves nothing"
        );
    }

    /// The sparse backend reports the same shape and squared Frobenius norm as the dense one.
    #[test]
    fn shape_and_sq_frob_match_dense() {
        let (csr, dense) = fixture_csr();
        let sparse_in: SparseInput<f64, f64> = SparseInput::from_primary(&csr).unwrap();
        let dense_in = DenseInput::new(dense.as_ref()).unwrap();
        assert_eq!(sparse_in.shape(), dense_in.shape());
        assert!((sparse_in.sq_frob() - dense_in.sq_frob()).abs() < 1e-12);
    }

    /// A negative non-zero is refused at construction rather than silently factorised.
    #[test]
    fn rejects_negative() {
        let data = vec![1.0, -2.0];
        let indices: Vec<u32> = vec![0, 1];
        let indptr: Vec<u64> = vec![0, 2];
        let csr =
            CompressedSparseData2::<f64, f64>::new_csr(&data, &indices, &indptr, None, (1, 2));
        let err = SparseInput::<f64, f64>::from_primary(&csr).unwrap_err();
        assert!(matches!(err, MethodsErrors::NmfNonNegativeViolated));
    }

    /// A NaN non-zero is refused at construction.
    #[test]
    fn rejects_non_finite() {
        let data = vec![1.0, f64::NAN];
        let indices: Vec<u32> = vec![0, 1];
        let indptr: Vec<u64> = vec![0, 2];
        let csr =
            CompressedSparseData2::<f64, f64>::new_csr(&data, &indices, &indptr, None, (1, 2));
        let err = SparseInput::<f64, f64>::from_primary(&csr).unwrap_err();
        assert!(matches!(err, MethodsErrors::NmfNonFinite));
    }

    /// The CSC `W^T V` product agrees with the dense faer matmul.
    #[test]
    fn wt_v_matches_dense() {
        let (csr, dense) = fixture_csr();
        let k = 2;
        let w: Mat<f64> = Mat::from_fn(3, k, |i, j| (i + j + 1) as f64);
        let sparse_in: SparseInput<f64, f64> = SparseInput::from_primary(&csr).unwrap();
        let dense_in = DenseInput::new(dense.as_ref()).unwrap();
        let mut out_s = Mat::<f64>::zeros(k, 4);
        let mut out_d = Mat::<f64>::zeros(k, 4);
        sparse_in.wt_v(w.as_ref(), &mut out_s);
        dense_in.wt_v(w.as_ref(), &mut out_d);
        for r in 0..k {
            for j in 0..4 {
                assert!((out_s[(r, j)] - out_d[(r, j)]).abs() < 1e-9);
            }
        }
    }

    /// The CSR `V H^T` product agrees with the dense faer matmul.
    #[test]
    fn v_ht_matches_dense() {
        let (csr, dense) = fixture_csr();
        let k = 2;
        let h: Mat<f64> = Mat::from_fn(k, 4, |i, j| (i + j + 1) as f64);
        let sparse_in: SparseInput<f64, f64> = SparseInput::from_primary(&csr).unwrap();
        let dense_in = DenseInput::new(dense.as_ref()).unwrap();
        let mut out_s = Mat::<f64>::zeros(3, k);
        let mut out_d = Mat::<f64>::zeros(3, k);
        sparse_in.v_ht(h.as_ref(), &mut out_s);
        dense_in.v_ht(h.as_ref(), &mut out_d);
        for i in 0..3 {
            for r in 0..k {
                assert!((out_s[(i, r)] - out_d[(i, r)]).abs() < 1e-9);
            }
        }
    }

    /// A CSC source yields the same products as a CSR one.
    #[test]
    fn csc_input_produces_same_products() {
        // Same logical matrix but constructed as CSC.
        let data = vec![1.0, 5.0, 3.0, 2.0, 4.0, 6.0];
        let indices: Vec<u32> = vec![0, 2, 1, 0, 1, 2];
        let indptr: Vec<u64> = vec![0, 2, 3, 4, 6];
        let csc =
            CompressedSparseData2::<f64, f64>::new_csc(&data, &indices, &indptr, None, (3, 4));
        let dense = Mat::from_fn(3, 4, |i, j| match (i, j) {
            (0, 0) => 1.0,
            (0, 2) => 2.0,
            (1, 1) => 3.0,
            (1, 3) => 4.0,
            (2, 0) => 5.0,
            (2, 3) => 6.0,
            _ => 0.0,
        });

        let sparse_in: SparseInput<f64, f64> = SparseInput::from_primary(&csc).unwrap();
        let dense_in = DenseInput::new(dense.as_ref()).unwrap();

        let k = 2;
        let w: Mat<f64> = Mat::from_fn(3, k, |i, j| (i + j + 1) as f64);
        let mut out_s = Mat::<f64>::zeros(k, 4);
        let mut out_d = Mat::<f64>::zeros(k, 4);
        sparse_in.wt_v(w.as_ref(), &mut out_s);
        dense_in.wt_v(w.as_ref(), &mut out_d);
        for r in 0..k {
            for j in 0..4 {
                assert!((out_s[(r, j)] - out_d[(r, j)]).abs() < 1e-9);
            }
        }
    }

    /// Both products against the plain loop, bit for bit, over factor widths on
    /// either side of the lane sizes and with an empty column and row in V.
    fn check_products_against_plain_loop<F>()
    where
        F: BixverseFloat + BixverseSimd + std::iter::Sum,
    {
        let (m, n) = (41usize, 13usize);
        let float = |x: f64| F::from_f64(x).unwrap();
        let (mut data, mut indices, mut indptr) = (Vec::new(), Vec::new(), vec![0u64]);
        for i in 0..m {
            for j in 0..n {
                if i != 7 && j != 5 && (i * 7 + j * 3) % 4 < 2 {
                    data.push(float(1.0 / (1.0 + i as f64 + 0.3 * j as f64)));
                    indices.push(j as u32);
                }
            }
            indptr.push(data.len() as u64);
        }
        let csr = CompressedSparseData2::<F, F>::new_csr(&data, &indices, &indptr, None, (m, n));
        let csc = csr.transform_single_layer(false).unwrap();
        let input: SparseInput<F, F> = SparseInput::from_primary(&csr).unwrap();
        let entry = |a: usize, b: usize| float(((a * 31 + b * 17) % 97) as f64 / 7.0);
        let entries = |x: &CompressedSparseData2<F, F>, major: usize| {
            x.indptr[major] as usize..x.indptr[major + 1] as usize
        };

        for k in [1usize, 4, 7, 9, 13, 17, 21, 25, 32, 33, 50] {
            let w = Mat::from_fn(m, k, entry);
            let mut wtv = Mat::from_fn(k, n, |_, _| float(-1.0));
            input.wt_v(w.as_ref(), &mut wtv);
            for j in 0..n {
                for r in 0..k {
                    let mut acc = F::zero();
                    for p in entries(&csc, j) {
                        acc += csc.data[p] * w[(csc.indices[p] as usize, r)];
                    }
                    assert_eq!(wtv[(r, j)], acc, "wt_v k={k} r={r} j={j}");
                }
            }

            let h = Mat::from_fn(k, n, entry);
            let mut vht = Mat::from_fn(m, k, |_, _| float(-1.0));
            input.v_ht(h.as_ref(), &mut vht);
            for i in 0..m {
                for r in 0..k {
                    let mut acc = F::zero();
                    for p in entries(&csr, i) {
                        acc += csr.data[p] * h[(r, csr.indices[p] as usize)];
                    }
                    assert_eq!(vht[(i, r)], acc, "v_ht k={k} i={i} r={r}");
                }
            }
        }
    }

    /// The padded fixed-width kernel adds in the same order as the plain loop.
    #[test]
    fn products_are_bit_identical_to_plain_loop() {
        check_products_against_plain_loop::<f32>();
        check_products_against_plain_loop::<f64>();
    }

    /// `from_secondary` reads the `data_2` layer, so the cached norm comes from
    /// it, not `data`.
    #[test]
    fn from_secondary_uses_data_2() {
        let data = vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
        let data_2 = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let indices: Vec<u32> = vec![0, 2, 1, 3, 0, 3];
        let indptr: Vec<u64> = vec![0, 2, 4, 6];
        let csr = CompressedSparseData2::<f64, f64>::new_csr(
            &data,
            &indices,
            &indptr,
            Some(&data_2),
            (3, 4),
        );

        let sparse_in: SparseInput<f64, f64> = SparseInput::from_secondary(&csr).unwrap();
        // sq_frob is from data_2, not data
        let expected: f64 = data_2.iter().map(|v| v * v).sum();
        assert!((sparse_in.sq_frob() - expected).abs() < 1e-12);
    }

    /// An owned matrix gives the layers and norm of the borrowed constructors,
    /// from either layout and either layer.
    #[test]
    fn from_owned_matches_the_borrowed_constructors() {
        let (csr, _) = fixture_csr();
        let csr = CompressedSparseData2 {
            data_2: Some(csr.data.iter().map(|v| v * 0.1).collect()),
            ..csr
        };
        for matrix in [csr.transform(), csr] {
            for second in [false, true] {
                let want: SparseInput<f64, f64> = if second {
                    SparseInput::from_secondary(&matrix).unwrap()
                } else {
                    SparseInput::from_primary(&matrix).unwrap()
                };
                let got: SparseInput<f64, f64> =
                    SparseInput::from_owned(matrix.clone(), second).unwrap();
                assert_eq!(got.sq_frob, want.sq_frob);
                assert_eq!(got.csr.data, want.csr.data);
                assert_eq!(got.csr.indices, want.csr.indices);
                assert_eq!(got.csc.data, want.csc.data);
                assert_eq!(got.csc.indices, want.csc.indices);
                assert_eq!(got.csc.indptr, want.csc.indptr);
            }
        }

        let (single, _) = fixture_csr();
        assert!(SparseInput::<f64, f64>::from_owned(single, true).is_err());
    }

    /// The Lanczos SVD returns k triplets of the right shape, in descending
    /// singular value order.
    #[test]
    fn top_k_svd_shapes() {
        let (csr, _) = fixture_csr();
        let sparse_in: SparseInput<f64, f64> = SparseInput::from_primary(&csr).unwrap();
        let svd = sparse_in.top_k_svd(2).unwrap();
        assert_eq!(svd.u.shape(), (3, 2));
        assert_eq!(svd.v.shape(), (4, 2));
        assert_eq!(svd.s.len(), 2);
        assert!(svd.s[0] >= svd.s[1]);
    }
}
