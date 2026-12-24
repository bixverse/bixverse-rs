//! Shared infrastructure for histogram-based tree ensembles.
//!
//! Provides quantised feature storage, histogram accumulation, split
//! evaluation, sample partitioning, and early stopping -- the building
//! blocks used by both the SCENIC regression GBM and the scDblFinder
//! logistic GBM.

use faer::MatRef;
use rand::RngExt;
use rand::rngs::SmallRng;
use std::sync::OnceLock;

use crate::prelude::*;

/////////////////////
// Quantised store //
/////////////////////

/// Dense column-major store of quantised (u8) feature values.
///
/// Each feature column is independently scaled to `[0, 255]`. The
/// layout is `data[feature_idx * n_samples + sample_idx]`, giving
/// cache-friendly access when iterating samples within a single
/// feature column -- the hot path for histogram construction.
///
/// Per-feature `feature_min` and `feature_range` are stored for
/// optional reconstruction of original values but are not required
/// by the tree-building machinery.
pub struct QuantisedStore {
    /// Flat quantised data in column-major order.
    pub data: Vec<u8>,
    /// Number of samples (rows).
    pub n_samples: usize,
    /// Number of features (columns).
    pub n_features: usize,
    /// Per-feature minimum value prior to quantisation.
    pub feature_min: Vec<f32>,
    /// Per-feature range (`max - min`) prior to quantisation.
    pub feature_range: Vec<f32>,
    /// Non-zero cells of every feature, built on first use.
    non_zero: OnceLock<NonZeroBins>,
}

/// The non-zero entries of a [`QuantisedStore`], feature by feature.
struct NonZeroBins {
    /// Start of each feature in `cells` and `bins`.
    offsets: Vec<usize>,
    /// Cells with a non-zero bin, ascending within a feature.
    cells: Vec<u32>,
    /// Their bins.
    bins: Vec<u8>,
}

impl QuantisedStore {
    /// Build from a CSC sparse matrix.
    ///
    /// Each feature column is independently scaled to `[0, 255]` using
    /// its observed min and max. Implicit zeros in the sparse structure
    /// are handled correctly provided all values are non-negative
    /// (the minimum is initialised to `0.0`). Features with range
    /// <= 1e-10 (effectively constant) are left at zero.
    ///
    /// ### Params
    ///
    /// * `mat` - Sparse CSC feature matrix (features as columns).
    /// * `n_samples` - Total number of samples (rows) in the matrix.
    ///
    /// ### Returns
    ///
    /// A fully populated `QuantisedStore`.
    pub fn from_csc(
        mat: &CompressedSparseData2<u16, f32>,
        n_samples: usize,
    ) -> Result<Self, ScErrors> {
        let n_features = mat.indptr.len() - 1;
        let mut data = vec![0u8; n_features * n_samples];
        let mut mins = Vec::with_capacity(n_features);
        let mut ranges = Vec::with_capacity(n_features);
        let vals = mat.data_2.as_ref().ok_or(CoreErrors::Data2NotAvailable)?;

        for j in 0..n_features {
            let s = mat.indptr[j] as usize;
            let e = mat.indptr[j + 1] as usize;
            let col_indices = &mat.indices[s..e];
            let col_vals = &vals[s..e];

            let mut min_v = 0_f32;
            let mut max_v = 0_f32;
            for &v in col_vals {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            let range = max_v - min_v;
            mins.push(min_v);
            ranges.push(range);

            let offset = j * n_samples;
            if range > 1e-10 {
                let scale = 255.0 / range;
                for i in 0..col_indices.len() {
                    let cell_idx = col_indices[i] as usize;
                    let val = col_vals[i];
                    data[offset + cell_idx] = ((val - min_v) * scale).round() as u8;
                }
            }
        }

        Ok(Self {
            data,
            n_samples,
            n_features,
            feature_min: mins,
            feature_range: ranges,
            non_zero: OnceLock::new(),
        })
    }

    /// Build from per-feature column vectors.
    ///
    /// Each inner `Vec<f32>` must have length `n_samples`. Columns are
    /// independently scaled to `[0, 255]`.
    ///
    /// ### Params
    ///
    /// * `columns` - One `Vec<f32>` per feature, each of length `n_samples`.
    ///
    /// ### Returns
    ///
    /// A fully populated `QuantisedStore`.
    ///
    /// ### Panics
    ///
    /// Panics if `columns` is empty or if any column has a different
    /// length to the first.
    pub fn from_columns(columns: &[Vec<f32>]) -> Self {
        let n_features = columns.len();
        assert!(!columns.is_empty(), "need at least one feature");
        let n_samples = columns[0].len();
        let mut data = vec![0u8; n_features * n_samples];
        let mut mins = Vec::with_capacity(n_features);
        let mut ranges = Vec::with_capacity(n_features);

        for (j, col) in columns.iter().enumerate() {
            assert_eq!(col.len(), n_samples);
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for &v in col {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            let range = max_v - min_v;
            mins.push(min_v);
            ranges.push(range);

            let offset = j * n_samples;
            if range > 1e-10 {
                let scale = 255.0 / range;
                for (i, &v) in col.iter().enumerate() {
                    data[offset + i] = ((v - min_v) * scale).round().min(255.0) as u8;
                }
            }
        }

        Self {
            data,
            n_samples,
            n_features,
            feature_min: mins,
            feature_range: ranges,
            non_zero: OnceLock::new(),
        }
    }

    /// Build from a flat row-major `f32` slice.
    ///
    /// Transposes internally to column-major layout, then quantises
    /// each column independently.
    ///
    /// ### Params
    ///
    /// * `flat` - Row-major data of length `n_samples * n_features`.
    /// * `n_samples` - Number of rows (samples).
    /// * `n_features` - Number of columns (features).
    ///
    /// ### Returns
    ///
    /// A fully populated `QuantisedStore`.
    pub fn from_row_major(flat: &[f32], n_samples: usize, n_features: usize) -> Self {
        let mut columns: Vec<Vec<f32>> = vec![Vec::with_capacity(n_samples); n_features];
        for i in 0..n_samples {
            for j in 0..n_features {
                columns[j].push(flat[i * n_features + j]);
            }
        }
        Self::from_columns(&columns)
    }

    /// Build from a dense `faer::MatRef<f32>`.
    ///
    /// Each matrix column is independently scaled to `[0, 255]`.
    ///
    /// ### Params
    ///
    /// * `features` - Dense feature matrix, shape `(n_samples, n_features)`.
    ///
    /// ### Returns
    ///
    /// A fully populated `QuantisedStore`.
    pub fn from_mat(features: MatRef<f32>) -> Self {
        let n_samples = features.nrows();
        let n_features = features.ncols();
        let mut data = vec![0u8; n_features * n_samples];
        let mut mins = Vec::with_capacity(n_features);
        let mut ranges = Vec::with_capacity(n_features);

        for j in 0..n_features {
            let mut min_v = f32::MAX;
            let mut max_v = f32::MIN;
            for i in 0..n_samples {
                let v = *features.get(i, j);
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            let range = max_v - min_v;
            mins.push(min_v);
            ranges.push(range);

            let offset = j * n_samples;
            if range > 1e-10 {
                let scale = 255.0 / range;
                for i in 0..n_samples {
                    let v = *features.get(i, j);
                    data[offset + i] = ((v - min_v) * scale).round() as u8;
                }
            }
        }

        Self {
            data,
            n_samples,
            n_features,
            feature_min: mins,
            feature_range: ranges,
            non_zero: OnceLock::new(),
        }
    }

    /// Build directly from pre-quantised data.
    ///
    /// Used by tests and any caller that already holds u8-quantised
    /// data in column-major layout.
    ///
    /// ### Params
    ///
    /// * `data` - Pre-quantised column-major data.
    /// * `n_samples` - Number of samples.
    /// * `n_features` - Number of features.
    ///
    /// ### Returns
    ///
    /// A `QuantisedStore` with zeroed `feature_min` and `feature_range`
    /// (reconstruction metadata is unavailable for pre-quantised data).
    pub fn from_raw(data: Vec<u8>, n_samples: usize, n_features: usize) -> Self {
        assert_eq!(data.len(), n_samples * n_features);
        Self {
            data,
            n_samples,
            n_features,
            feature_min: vec![0.0; n_features],
            feature_range: vec![0.0; n_features],
            non_zero: OnceLock::new(),
        }
    }

    /// Return the quantised values for a single feature column.
    ///
    /// ### Params
    ///
    /// * `feature` - Feature (column) index.
    ///
    /// ### Returns
    ///
    /// Slice of length `n_samples` containing u8-quantised values.
    #[inline(always)]
    pub fn get_col(&self, feature: usize) -> &[u8] {
        let start = feature * self.n_samples;
        &self.data[start..start + self.n_samples]
    }

    /// Return the non-zero entries of a feature column.
    ///
    /// The first call builds the lists for every feature.
    ///
    /// ### Params
    ///
    /// * `feature` - Feature (column) index.
    ///
    /// ### Returns
    ///
    /// The cells with a non-zero bin, ascending, and their bins.
    #[inline]
    pub fn non_zero(&self, feature: usize) -> (&[u32], &[u8]) {
        let nz = self.non_zero.get_or_init(|| {
            let mut offsets = Vec::with_capacity(self.n_features + 1);
            offsets.push(0);
            let n_entries = self.data.iter().filter(|&&b| b != 0).count();
            let mut cells = Vec::with_capacity(n_entries);
            let mut bins = Vec::with_capacity(n_entries);
            for f in 0..self.n_features {
                for (cell, &bin) in self.get_col(f).iter().enumerate() {
                    if bin != 0 {
                        cells.push(cell as u32);
                        bins.push(bin);
                    }
                }
                offsets.push(cells.len());
            }
            NonZeroBins {
                offsets,
                cells,
                bins,
            }
        });
        let range = nz.offsets[feature]..nz.offsets[feature + 1];
        (&nz.cells[range.clone()], &nz.bins[range])
    }
}

////////////
// Helper //
////////////

/// Compute the variance of a node from sufficient statistics.
///
/// Uses the identity `var = E[X^2] - E[X]^2`, clamped to zero to
/// guard against floating-point underflow.
///
/// ### Params
///
/// * `sum` - Sum of values in the node.
/// * `sum_sq` - Sum of squared values in the node.
/// * `n` - Number of samples in the node.
///
/// ### Returns
///
/// The variance, clamped to `0.0`. Returns `0.0` for nodes with
/// fewer than 2 samples.
#[inline]
pub fn node_variance(sum: f32, sum_sq: f32, n: usize) -> f32 {
    if n < 2 {
        return 0.0;
    }
    let nf = n as f32;
    f32::max(0.0, sum_sq / nf - (sum / nf) * (sum / nf))
}

/// Sum and sum of squares of a slice.
///
/// ### Params
///
/// * `values` - The values.
///
/// ### Returns
///
/// `(sum, sum of squares)`, accumulated in `f64`.
pub fn sum_and_squares(values: &[f32]) -> (f32, f32) {
    let (sum, sum_sq) = values.iter().fold((0.0f64, 0.0f64), |(s, q), &v| {
        (s + v as f64, q + v as f64 * v as f64)
    });
    (sum as f32, sum_sq as f32)
}

/// Split eligible sample indices into a training set and an
/// out-of-bag (OOB) set via partial Fisher-Yates shuffle.
///
/// After the call, `buf[..n_train]` contains the training indices
/// and `buf[n_train..]` contains the OOB indices. Both slices are
/// unordered.
///
/// ### Params
///
/// * `buf` - Mutable buffer of eligible sample indices. Modified
///   in place; on return it is partitioned into train and OOB.
/// * `n_train` - Number of training samples to select. Clamped to
///   `buf.len()` if larger.
/// * `rng` - Random number generator.
///
/// ### Returns
///
/// The actual number of training samples (may be less than
/// `n_train` if `buf` is shorter).
pub fn train_oob_split(buf: &mut [u32], n_train: usize, rng: &mut SmallRng) -> usize {
    let n = buf.len();
    let n_train = n_train.min(n);
    for i in 0..n_train {
        let j = rng.random_range(i..n);
        buf.swap(i, j);
    }
    n_train
}

/// Reset a buffer to the identity permutation `[0, 1, ..., n-1]`
/// then split into train/OOB.
///
/// Convenience wrapper that combines index initialisation with
/// `train_oob_split`.
///
/// ### Params
///
/// * `buf` - Buffer of length >= `n`. Will be overwritten with
///   `0..n` then partitioned.
/// * `n` - Total number of samples.
/// * `n_train` - Number of training samples.
/// * `rng` - Random number generator.
///
/// ### Returns
///
/// The actual number of training samples.
pub fn init_and_split(buf: &mut [u32], n: usize, n_train: usize, rng: &mut SmallRng) -> usize {
    for i in 0..n {
        buf[i] = i as u32;
    }
    train_oob_split(&mut buf[..n], n_train, rng)
}

/// Draws the cells of one tree, in ascending order.
///
/// Ascending indices keep every later gather over cells a forward walk through
/// memory, and a stable partition preserves them down the tree.
pub struct SampleSplitter {
    /// Permutation buffer of the draw.
    perm: Vec<u32>,
    /// Marks the drawn cells.
    drawn: Vec<bool>,
    /// Training cells of the current tree.
    pub train: Vec<u32>,
    /// Remaining cells of the current tree.
    pub oob: Vec<u32>,
}

impl SampleSplitter {
    /// Allocate for `n_samples` cells.
    ///
    /// ### Params
    ///
    /// * `n_samples` - Number of cells to draw from.
    ///
    /// ### Returns
    ///
    /// Initialised self, with nothing drawn yet.
    pub fn new(n_samples: usize) -> Self {
        Self {
            perm: vec![0; n_samples],
            drawn: vec![false; n_samples],
            train: Vec::with_capacity(n_samples),
            oob: Vec::with_capacity(n_samples),
        }
    }

    /// Split the cells into `n_train` training cells and the rest, without
    /// replacement. Only the smaller part is drawn.
    ///
    /// ### Params
    ///
    /// * `n_train` - Training cells, clamped to the number of cells.
    /// * `rng` - Random number generator.
    pub fn split(&mut self, n_train: usize, rng: &mut SmallRng) {
        let n = self.perm.len();
        let n_train = n_train.min(n);
        let draw_train = n_train <= n - n_train;
        let n_draw = n_train.min(n - n_train);

        init_and_split(&mut self.perm, n, n_draw, rng);
        self.drawn.fill(false);
        for &s in &self.perm[..n_draw] {
            self.drawn[s as usize] = true;
        }

        self.train.clear();
        self.oob.clear();
        for (s, &drawn) in self.drawn.iter().enumerate() {
            if drawn == draw_train {
                self.train.push(s as u32);
            } else {
                self.oob.push(s as u32);
            }
        }
    }

    /// Draw `n_train` training cells with replacement; `oob` is left empty.
    ///
    /// ### Params
    ///
    /// * `n_train` - Number of draws.
    /// * `rng` - Random number generator.
    pub fn bootstrap(&mut self, n_train: usize, rng: &mut SmallRng) {
        let n = self.perm.len() as u32;
        self.train.clear();
        self.oob.clear();
        self.train
            .extend((0..n_train).map(|_| rng.random_range(0..n)));
        self.train.sort_unstable();
    }
}

/// Reusable scratch buffers for partitioning samples around a split.
///
/// Holds temporary left/right arrays for both training and OOB
/// sample sets. Allocated once and reused across all nodes within
/// a tree to avoid repeated heap allocation.
pub struct PartitionBuffers {
    /// Scratch for left training samples.
    pub train_left: Vec<u32>,
    /// Scratch for right training samples.
    pub train_right: Vec<u32>,
    /// Scratch for left OOB samples.
    pub oob_left: Vec<u32>,
    /// Scratch for right OOB samples.
    pub oob_right: Vec<u32>,
}

impl PartitionBuffers {
    /// Allocate partition buffers for the given maximum sample count.
    ///
    /// ### Params
    ///
    /// * `n_samples` - Upper bound on the number of samples that
    ///   will be partitioned (typically the total cell count).
    ///
    /// ### Returns
    ///
    /// Zeroed `PartitionBuffers`.
    pub fn new(n_samples: usize) -> Self {
        Self {
            train_left: vec![0u32; n_samples],
            train_right: vec![0u32; n_samples],
            oob_left: vec![0u32; n_samples],
            oob_right: vec![0u32; n_samples],
        }
    }

    /// Partition training samples by a threshold on a quantised
    /// feature column.
    ///
    /// Samples with `tf_col[s] <= threshold` go left; the rest go right.
    /// `train_samples` is rewritten in place so that
    /// `train_samples[..n_left]` holds the left partition and
    /// `train_samples[n_left..]` holds the right.
    ///
    /// ### Params
    ///
    /// * `train_samples` - Training sample indices; modified in place.
    /// * `tf_col` - Quantised feature column for all cells.
    /// * `threshold` - Split threshold (inclusive on the left side).
    ///
    /// ### Returns
    ///
    /// Number of samples in the left partition.
    pub fn partition_train(
        &mut self,
        train_samples: &mut [u32],
        tf_col: &[u8],
        threshold: u8,
    ) -> usize {
        let mut tl = 0usize;
        let mut tr = 0usize;
        for &s in train_samples.iter() {
            if tf_col[s as usize] <= threshold {
                self.train_left[tl] = s;
                tl += 1;
            } else {
                self.train_right[tr] = s;
                tr += 1;
            }
        }
        train_samples[..tl].copy_from_slice(&self.train_left[..tl]);
        train_samples[tl..tl + tr].copy_from_slice(&self.train_right[..tr]);
        tl
    }

    /// Partition OOB samples by a threshold on a quantised feature column.
    ///
    /// Same semantics as `partition_train` but operates on the OOB
    /// set.
    ///
    /// ### Params
    ///
    /// * `oob_samples` - OOB sample indices; modified in place.
    /// * `tf_col` - Quantised feature column for all cells.
    /// * `threshold` - Split threshold (inclusive on the left side).
    ///
    /// ### Returns
    ///
    /// Number of samples in the left partition.
    pub fn partition_oob(
        &mut self,
        oob_samples: &mut [u32],
        tf_col: &[u8],
        threshold: u8,
    ) -> usize {
        let mut ol = 0usize;
        let mut or_ = 0usize;
        for &s in oob_samples.iter() {
            if tf_col[s as usize] <= threshold {
                self.oob_left[ol] = s;
                ol += 1;
            } else {
                self.oob_right[or_] = s;
                or_ += 1;
            }
        }
        oob_samples[..ol].copy_from_slice(&self.oob_left[..ol]);
        oob_samples[ol..ol + or_].copy_from_slice(&self.oob_right[..or_]);
        ol
    }
}

/// Rolling-window early stopping monitor.
///
/// Tracks a fixed-size ring of per-round improvement values and
/// triggers a stop when the rolling average drops to zero or below.
pub struct EarlyStopMonitor {
    /// Ring buffer of recent improvement values.
    ring: Vec<f32>,
    /// Maximum number of entries before evaluation begins.
    window: usize,
}

impl EarlyStopMonitor {
    /// Create a new monitor with the given window size.
    ///
    /// No stopping decision is made until the ring contains at
    /// least `window` entries.
    ///
    /// ### Params
    ///
    /// * `window` - Number of recent rounds to average.
    ///
    /// ### Returns
    ///
    /// An empty `EarlyStopMonitor`.
    pub fn new(window: usize) -> Self {
        Self {
            ring: Vec::with_capacity(window),
            window,
        }
    }

    /// Record an improvement value and return whether to stop.
    ///
    /// ### Params
    ///
    /// * `improvement` - The improvement metric for the current
    ///   round (e.g. per-sample OOB MSE reduction).
    ///
    /// ### Returns
    ///
    /// `true` if the rolling average over the last `window` rounds
    /// is <= 0, indicating that boosting should stop.
    pub fn push(&mut self, improvement: f32) -> bool {
        if self.ring.len() >= self.window {
            self.ring.remove(0);
        }
        self.ring.push(improvement);
        if self.ring.len() >= self.window {
            let avg: f32 = self.ring.iter().sum::<f32>() / self.ring.len() as f32;
            avg <= 0.0
        } else {
            false
        }
    }

    /// Reset the monitor, clearing all recorded values.
    pub fn reset(&mut self) {
        self.ring.clear();
    }
}

/// Normalise an importance vector to sum to 1.0.
///
/// If the total is zero or negative (no variance was reduced), the
/// vector is left unchanged (all zeros).
///
/// ### Params
///
/// * `importances` - Mutable slice of per-feature importance values.
pub fn normalise_importances(importances: &mut [f32]) {
    let total: f32 = importances.iter().sum();
    if total > 0.0 {
        let inv = 1.0 / total;
        importances.iter_mut().for_each(|v| *v *= inv);
    }
}

/// Partial Fisher-Yates shuffle to select `k` features from the
/// permutation buffer.
///
/// After the call, `feat_buf[..k]` contains the selected feature
/// indices (in random order). The rest of `feat_buf` is in an
/// unspecified but valid permutation state.
///
/// ### Params
///
/// * `feat_buf` - Feature index permutation buffer; length must be
///   >= `n_features`.
/// * `n_features` - Total number of features.
/// * `k` - Number of features to select. Clamped to `n_features`.
/// * `rng` - Random number generator.
///
/// ### Returns
///
/// The effective number of features selected (min of `k` and
/// `n_features`).
pub fn sample_features(
    feat_buf: &mut [usize],
    n_features: usize,
    k: usize,
    rng: &mut SmallRng,
) -> usize {
    let k = k.min(n_features);
    for i in 0..k {
        let j = rng.random_range(i..n_features);
        feat_buf.swap(i, j);
    }
    k
}

/// Compute the effective number of features to evaluate per split.
///
/// If `configured` is 0, returns `sqrt(n_features)` (clamped to
/// at least 1). Otherwise returns `configured` as-is.
///
/// ### Params
///
/// * `configured` - The user-configured value; `0` means "auto".
/// * `n_features` - Total number of available features.
///
/// ### Returns
///
/// The number of features to sample per split.
pub fn resolve_n_features_split(configured: usize, n_features: usize) -> usize {
    if configured == 0 {
        ((n_features as f32).sqrt() as usize).max(1)
    } else {
        configured
    }
}

//////////////////////
// Leaf application //
// (regression GBM) //
//////////////////////

/// Apply a leaf prediction in a regression GBM: accumulate OOB
/// improvement then update residuals.
///
/// OOB improvement is computed **before** residual updates so it
/// reflects the pre-update state. The per-sample improvement is
/// `2 * lr * pred * r[s] - (lr * pred)^2`, which equals
/// `r[s]^2 - (r[s] - lr * pred)^2`.
///
/// Both training and OOB residuals are updated by subtracting the
/// shrunk prediction.
///
/// ### Params
///
/// * `residuals` - Dense residual array indexed by cell id;
///   modified in place.
/// * `train_samples` - Training sample indices in this leaf.
/// * `oob_samples` - OOB sample indices in this leaf.
/// * `y_sum_train` - Sum of training residuals in this leaf.
/// * `n_train` - Number of training samples in this leaf.
/// * `learning_rate` - Shrinkage factor applied to the leaf
///   prediction.
/// * `oob_improvement` - Accumulated OOB squared-error improvement;
///   updated in place.
pub fn apply_regression_leaf(
    residuals: &mut [f32],
    train_samples: &[u32],
    oob_samples: &[u32],
    y_sum_train: f32,
    n_train: usize,
    learning_rate: f32,
    oob_improvement: &mut f32,
) {
    if n_train == 0 {
        return;
    }
    let pred = y_sum_train / n_train as f32;
    let lr_pred = learning_rate * pred;
    let lr_pred_sq = lr_pred * lr_pred;

    for &s in oob_samples {
        let r = residuals[s as usize];
        *oob_improvement += 2.0 * lr_pred * r - lr_pred_sq;
    }

    for &s in train_samples {
        residuals[s as usize] -= lr_pred;
    }
    for &s in oob_samples {
        residuals[s as usize] -= lr_pred;
    }
}

/// Derive a per-tree seed from a base seed and tree index.
///
/// Uses the same LCG constant as the existing code to maintain
/// determinism.
///
/// ### Params
///
/// * `base_seed` - The base seed for the ensemble.
/// * `tree_idx` - Index of the current tree.
///
/// ### Returns
///
/// A `u64` seed suitable for `SmallRng::seed_from_u64`.
#[inline]
pub fn tree_seed(base_seed: usize, tree_idx: usize) -> u64 {
    base_seed.wrapping_add(tree_idx.wrapping_mul(6_364_136_223_846_793_005)) as u64
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    /// Train and out-of-bag cells partition the input, in order, whichever of
    /// the two is drawn.
    #[test]
    fn sample_splitter_partitions_the_cells() {
        let mut sampler = SampleSplitter::new(50);
        for n_train in [0, 10, 25, 45, 50, 80] {
            sampler.split(n_train, &mut SmallRng::seed_from_u64(1));
            assert_eq!(sampler.train.len(), n_train.min(50));
            assert!(sampler.train.is_sorted() && sampler.oob.is_sorted());
            let mut all = [sampler.train.clone(), sampler.oob.clone()].concat();
            all.sort_unstable();
            assert_eq!(all, (0..50).collect::<Vec<u32>>());
        }
    }

    /// The non-zero lists hold exactly the non-zero bins of each column.
    #[test]
    fn non_zero_lists_match_the_columns() {
        let store = QuantisedStore::from_raw(vec![0, 3, 0, 7, 0, 0, 0, 0, 1, 0, 0, 9], 4, 3);
        assert_eq!(store.non_zero(0), (&[1, 3][..], &[3, 7][..]));
        assert_eq!(store.non_zero(1), (&[][..], &[][..]));
        assert_eq!(store.non_zero(2), (&[0, 3][..], &[1, 9][..]));
    }
}
