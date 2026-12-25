//! SCENIC implementation from Aibar et al., Nat Methods, 2017, with the
//! following modifications:
//!
//! - **Quantisation and histogram-based splitting** to reduce predictor
//!   variable size.
//! - **Multi-output batching** for ExtraTrees and RandomForest learners,
//!   grouping genes to reduce the number of regression learners trained.
//! - **Gene batching strategies**: random assignment or SVD + k-means on
//!   gene loadings to group similar genes together.
//! - **GRNBoost2-style GBM** (Moerman et al., Bioinformatics, 2019) with
//!   histogram-based splits over each TF's non-zero cells and OOB early
//!   stopping. Parallelism is exploited across targets rather than batching.

use ann_search_rs::prelude::*;
use ann_search_rs::utils::k_means_utils::{assign_all_parallel, train_centroids};
use faer::{Mat, MatRef};
use indexmap::IndexSet;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde::Deserialize;
use std::cmp::Ordering as CmpOrdering;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use thousands::Separable;

use crate::prelude::*;
use crate::sc_processing::pca::{PcaSolver, SingleCellPcaParams, pca_on_sc_streaming};
use crate::sc_utils::simd::*;
use crate::sc_utils::utils_tree::*;
use bixverse_core::ml::clustering::k_means::*;

////////////
// Consts //
////////////

/// Knuth's multiplicative constant. Mixes a batch or gene counter into the base
/// seed, so that neighbours get well-separated tree seeds. The GPU path uses
/// the same stride.
pub const BATCH_SEED_STRIDE: usize = 2_654_435_761;

/// How many genes to test for in one go
pub const SCENIC_GENE_CHUNK_SIZE: usize = 1024;

/// How many target genes to batch into a single multi-output tree ensemble.
/// 64 targets * 256 bins * 4 bytes = 64KB per feature histogram, fits L2
/// comfortably.
pub const MULTI_OUTPUT_BATCH: usize = 64;

/// Share of the TFs a GRNBoost2 split looks at by default, as in arboreto.
const GBM_FEATURE_FRACTION: f32 = 0.1;

/// Variance below which a GRNBoost2 node is constant up to rounding and not
/// split any further.
const MIN_NODE_VARIANCE: f32 = 1e-10;

/// Bins of a [`QuantisedStore`], whose values are `u8`.
const N_BINS: usize = 256;

///////////
// Enums //
///////////

/// Which regression learner to use
#[derive(Clone, Debug)]
pub enum RegressionLearner {
    /// ExtraTree regression learner (RF's chaotic cousin)
    ExtraTrees(ExtraTreesConfig),
    /// RandomForest regression learner
    RandomForest(RandomForestConfig),
    /// GradientBoosted learner
    GradientBoosting(GradientBoostingConfig),
}

impl Default for RegressionLearner {
    /// The default [`RegressionLearner`].
    ///
    /// ### Returns
    ///
    /// The defaults.
    fn default() -> Self {
        RegressionLearner::GradientBoosting(GradientBoostingConfig::default())
    }
}

impl RegressionLearner {
    /// Minimum samples per leaf of the chosen learner.
    ///
    /// ### Returns
    ///
    /// The `min_samples_leaf` of its config.
    pub fn min_samples_leaf(&self) -> usize {
        match self {
            Self::ExtraTrees(c) => c.min_samples_leaf,
            Self::RandomForest(c) => c.min_samples_leaf,
            Self::GradientBoosting(c) => c.min_samples_leaf,
        }
    }
}

/// Parse a regression learner from a string
///
/// ### Params
///
/// * `s` - String to parse. Accepts `"extratrees"`, `"rf"`, or
///   `"randomforest"` (case-insensitive).
///
/// ### Returns
///
/// `Some(RegressionLearner)` with default parameters, or `None` if unrecognised.
pub fn parse_regression_learner(s: &str) -> Option<RegressionLearner> {
    match s.to_lowercase().as_str() {
        "extratrees" => Some(RegressionLearner::ExtraTrees(ExtraTreesConfig::default())),
        "rf" | "randomforest" => Some(RegressionLearner::RandomForest(
            RandomForestConfig::default(),
        )),
        "boosted" | "grnboost2" | "lightgbm" => Some(RegressionLearner::GradientBoosting(
            GradientBoostingConfig::default(),
        )),
        _ => None,
    }
}

//////////////////
// Shared trait //
//////////////////

/// Shared configuration interface for tree-based regressors
pub trait TreeRegressorConfig: Sync {
    /// Number of trees in the ensemble
    fn n_trees(&self) -> usize;

    /// Minimum number of samples required in a leaf node
    fn min_samples_leaf(&self) -> usize;

    /// Number of features to consider at each split.
    /// A value of `0` means use `sqrt(n_features)`.
    fn n_features_split(&self) -> usize;

    /// Whether to use random thresholds (ExtraTrees) rather than optimal
    /// thresholds (RF)
    fn random_threshold(&self) -> bool;

    /// Fraction of samples to use per tree
    ///
    /// ### Returns
    ///
    /// Proportion in `[0, 1]`. Defaults to `1.0` (use all samples).
    fn subsample_rate(&self) -> f32 {
        1.0
    }

    /// Whether to sample with replacement (bootstrapping)
    fn bootstrap(&self) -> bool {
        false
    }

    /// Maximum tree depth. `None` means grow until other stopping criteria
    /// are met.
    fn max_depth(&self) -> Option<usize> {
        None
    }

    /// Minimum node variance below which no split is attempted
    fn min_variance(&self) -> f32 {
        1e-10
    }

    /// Number of random thresholds to evaluate per feature per node
    /// (ExtraTrees only)
    fn n_thresholds(&self) -> usize {
        1
    }

    /// If `Some(frac)`, subsample this fraction of cells per tree.
    /// Overrides `subsample_rate` when set.
    fn subsample_frac(&self) -> Option<f32> {
        None
    }
}

////////////
// Params //
////////////

/// Configuration for an ExtraTrees ensemble
///
/// ### Fields
///
/// * `n_trees` - Number of trees to build.
/// * `min_samples_leaf` - Minimum samples per leaf node.
/// * `n_features_split` - Features considered per split; `0` means
///   `sqrt(n_features)`.
/// * `n_thresholds` - Random thresholds to test per feature per node.
/// * `max_depth` - Maximum tree depth.
/// * `subsample_frac` - Optional fraction of cells to subsample per tree.
#[derive(Clone, Debug)]
pub struct ExtraTreesConfig {
    /// Number of trees to build.
    pub n_trees: usize,
    /// Minimum samples per leaf node.
    pub min_samples_leaf: usize,
    /// Features considered per split; `0` means `sqrt(n_features)`.
    pub n_features_split: usize,
    /// Random thresholds to test per feature per node.
    pub n_thresholds: usize,
    /// Maximum tree depth.
    pub max_depth: Option<usize>,
    /// Optional fraction of cells to subsample per tree.
    pub subsample_frac: Option<f32>,
}

impl Default for ExtraTreesConfig {
    /// The default [`ExtraTreesConfig`].
    ///
    /// ### Returns
    ///
    /// The defaults.
    fn default() -> Self {
        Self {
            n_trees: 500,
            min_samples_leaf: 50,
            n_features_split: 0,
            n_thresholds: 1,
            max_depth: Some(8),
            subsample_frac: None,
        }
    }
}

/// Implementation of TreeRegressorConfig for `ExtraTreesConfig`
impl TreeRegressorConfig for ExtraTreesConfig {
    fn n_trees(&self) -> usize {
        self.n_trees
    }
    fn min_samples_leaf(&self) -> usize {
        self.min_samples_leaf
    }
    fn n_features_split(&self) -> usize {
        self.n_features_split
    }
    fn random_threshold(&self) -> bool {
        true
    }
    fn n_thresholds(&self) -> usize {
        self.n_thresholds
    }
    fn max_depth(&self) -> Option<usize> {
        self.max_depth
    }
    fn subsample_frac(&self) -> Option<f32> {
        self.subsample_frac
    }
}

/// Configuration for a RandomForest ensemble
///
/// ### Fields
///
/// * `n_trees` - Number of trees to build.
/// * `min_samples_leaf` - Minimum samples per leaf node.
/// * `n_features_split` - Features considered per split; `0` means
///   `sqrt(n_features)`.
/// * `subsample_rate` - Fraction of samples to draw per tree (without
///   replacement unless `bootstrap` is set).
/// * `bootstrap` - Whether to sample with replacement.
/// * `max_depth` - Maximum tree depth.
/// * `subsample_frac` - Optional fraction of cells to subsample per tree
///   (overrides `subsample_rate`).
#[derive(Clone, Debug)]
pub struct RandomForestConfig {
    /// Number of trees to build.
    pub n_trees: usize,
    /// Minimum samples per leaf node.
    pub min_samples_leaf: usize,
    /// Features considered per split; `0` means `sqrt(n_features)`.
    pub n_features_split: usize,
    /// Fraction of samples to draw per tree (without replacement unless
    /// `bootstrap` is set).
    pub subsample_rate: f32,
    /// Whether to sample with replacement.
    pub bootstrap: bool,
    /// Maximum tree depth.
    pub max_depth: Option<usize>,
    /// Optional fraction of cells to subsample per tree (overrides
    /// `subsample_rate`).
    pub subsample_frac: Option<f32>,
}

impl Default for RandomForestConfig {
    /// The default [`RandomForestConfig`].
    ///
    /// ### Returns
    ///
    /// The defaults.
    fn default() -> Self {
        Self {
            n_trees: 250,
            min_samples_leaf: 50,
            n_features_split: 0,
            subsample_rate: 0.632,
            bootstrap: false,
            max_depth: Some(8),
            subsample_frac: None,
        }
    }
}

/// Implementation of TreeRegressorConfig for `RandomForestConfig`
impl TreeRegressorConfig for RandomForestConfig {
    fn n_trees(&self) -> usize {
        self.n_trees
    }
    fn min_samples_leaf(&self) -> usize {
        self.min_samples_leaf
    }
    fn n_features_split(&self) -> usize {
        self.n_features_split
    }
    fn random_threshold(&self) -> bool {
        false
    }
    fn subsample_rate(&self) -> f32 {
        self.subsample_rate
    }
    fn bootstrap(&self) -> bool {
        self.bootstrap
    }
    fn max_depth(&self) -> Option<usize> {
        self.max_depth
    }
    fn subsample_frac(&self) -> Option<f32> {
        self.subsample_frac
    }
}

/// Configuration for a GRNBoost2-style gradient boosted tree ensemble.
///
/// Single-target only. Trees are built sequentially, each fitting the
/// residuals from the prior ensemble. Early stopping via OOB improvement
/// prevents overfitting and is the main source of speedup over RF/ET.
#[derive(Clone, Debug)]
pub struct GradientBoostingConfig {
    /// Maximum number of boosting rounds (early stopping usually triggers
    /// well before this).
    pub n_trees_max: usize,
    /// Shrinkage applied to each tree's predictions.
    pub learning_rate: f32,
    /// Maximum tree depth. Shallow trees (3-5) work best for GBM.
    pub max_depth: usize,
    /// Minimum training samples per leaf node.
    pub min_samples_leaf: usize,
    /// Number of recent OOB improvements to average for the early stopping
    /// criterion. Stops when the rolling average drops to zero or below.
    pub early_stop_window: usize,
    /// Fraction of samples used for training each tree. The complement
    /// forms the OOB set used for early stopping evaluation; at 1.0 there is
    /// none and all `n_trees_max` trees are trained.
    pub subsample_rate: f32,
    /// Features to evaluate per split; `0` means a tenth of them, as in
    /// arboreto.
    pub n_features_split: usize,
}

impl Default for GradientBoostingConfig {
    /// The default [`GradientBoostingConfig`].
    ///
    /// ### Returns
    ///
    /// The defaults.
    fn default() -> Self {
        Self {
            n_trees_max: 1000,
            learning_rate: 0.01,
            max_depth: 3,
            min_samples_leaf: 50,
            early_stop_window: 25,
            subsample_rate: 0.9,
            n_features_split: 0,
        }
    }
}

//////////////////////
// Sparse Y builder //
//////////////////////

/// Static sparse Y representation for a batch of targets.
///
/// Indexed by original cell ID - remains constant across all trees and nodes.
/// Only sample index arrays are partitioned during tree building.
pub struct SparseYBatch {
    /// Start offset into `target_indices` and `values` for each cell. Length:
    /// n_cells + 1. Cell `c` has entries at `offsets[c]..offsets[c + 1]`.
    pub offsets: Vec<u32>,
    /// Which target within the batch is non-zero (0..n_targets). Since
    /// n_targets <= 64, u8 suffices.
    pub target_indices: Vec<u8>,
    /// Corresponding expression values.
    pub values: Vec<f32>,
}

impl SparseYBatch {
    /// Build from the sparse target columns for one batch.
    ///
    /// ### Params
    ///
    /// * `targets` - Sparse columns for each target in this batch.
    /// * `n_cells` - Total number of cells (determines offsets length).
    ///
    /// ### Returns
    ///
    /// A `SparseYBatch` where entries are sorted by cell, then by target
    /// index within each cell.
    pub fn from_targets(
        targets: &[SparseAxis<u32, f32>],
        n_cells: usize,
    ) -> Result<Self, ScErrors> {
        // count non-zeros per cell across all targets
        let mut counts_per_cell = vec![0u32; n_cells];
        for target in targets {
            let (indices, _) = target.get_indices_data_2()?;
            for &idx in indices {
                counts_per_cell[idx] += 1;
            }
        }

        // build offsets via prefix sum
        let mut offsets = Vec::with_capacity(n_cells + 1);
        offsets.push(0u32);
        let mut running = 0u32;
        for &c in &counts_per_cell {
            running += c;
            offsets.push(running);
        }
        let total_nnz = running as usize;

        let mut target_indices = vec![0u8; total_nnz];
        let mut values = vec![0.0f32; total_nnz];

        // fill using a write cursor per cell
        let mut cursor = vec![0u32; n_cells];
        for (k, target) in targets.iter().enumerate() {
            let (indices, data) = target.get_indices_data_2()?;
            for (i, &cell) in indices.iter().enumerate() {
                let pos = (offsets[cell] + cursor[cell]) as usize;
                target_indices[pos] = k as u8;
                values[pos] = data[i];
                cursor[cell] += 1;
            }
        }

        Ok(Self {
            offsets,
            target_indices,
            values,
        })
    }

    /// Iterate non-zero entries for a given cell.
    ///
    /// ### Params
    ///
    /// * `cell` - Cell index
    ///
    /// ### Returns
    ///
    /// Returns the target indices and values
    #[inline(always)]
    fn cell_entries(&self, cell: usize) -> (&[u8], &[f32]) {
        let s = self.offsets[cell] as usize;
        let e = self.offsets[cell + 1] as usize;
        (&self.target_indices[s..e], &self.values[s..e])
    }

    /// Add a cell's values to a row of per-target sums.
    ///
    /// ### Params
    ///
    /// * `cell` - Cell index
    /// * `sums` - Per-target sums, updated in place
    ///
    /// ### Returns
    ///
    /// The sum of squares of the cell's values.
    #[inline(always)]
    fn add_cell(&self, cell: usize, sums: &mut TargetRow) -> f32 {
        let (targets, values) = self.cell_entries(cell);
        let mut sum_sq = 0.0f32;
        for (&k, &y) in targets.iter().zip(values) {
            // The remainder is a no-op that spares the bounds check
            sums[k as usize % MULTI_OUTPUT_BATCH] += y;
            sum_sq += y * y;
        }
        sum_sq
    }
}

///////////////////////////////
// Multi-output tree scratch //
///////////////////////////////

/// One value per target of a batch. Unused trailing targets stay at zero.
type TargetRow = [f32; MULTI_OUTPUT_BATCH];

/// Reusable scratch buffers for building multi-output trees.
///
/// Allocated once per batch and reused across trees and nodes.
struct MultiScratch {
    /// Feature index permutation buffer for partial Fisher-Yates shuffle.
    feat_buf: Vec<usize>,
    /// Scratch for partitioning samples.
    partitions: PartitionBuffers,
    /// Bin of each node sample on the current feature.
    bins: Vec<u8>,
    /// Node positions whose Y entries are being accumulated.
    kept: Vec<u32>,
    /// Per-bin Y sums of the current feature; all zero between features.
    hist: Vec<TargetRow>,
    /// Per-bin sample counts of the current feature.
    counts: [u32; N_BINS],
    /// Per-target mean of Y in the node.
    means: TargetRow,
    /// Y sums on one side of the best split so far.
    best_sums: TargetRow,
}

/// Best split found so far in a multi-output node.
struct MultiSplit {
    /// Sum over targets of `(side_sum - n_side * mean)^2 / (n_left * n_right)`,
    /// the summed variance reduction.
    score: f32,
    /// Feature of the split, `usize::MAX` for none.
    feature: usize,
    /// Samples with a bin at or below this go left.
    threshold: u8,
    /// Samples on the side `MultiScratch::best_sums` describes.
    n_side: usize,
}

impl MultiScratch {
    /// Allocate the buffers.
    ///
    /// ### Params
    ///
    /// * `n_features` - Number of features.
    /// * `n_samples` - Maximum number of samples per tree.
    ///
    /// ### Returns
    ///
    /// Initialised self
    fn new(n_features: usize, n_samples: usize) -> Self {
        Self {
            feat_buf: (0..n_features).collect(),
            partitions: PartitionBuffers::new(n_samples),
            bins: vec![0; n_samples],
            kept: vec![0; n_samples],
            hist: vec![[0.0; MULTI_OUTPUT_BATCH]; N_BINS],
            counts: [0; N_BINS],
            means: [0.0; MULTI_OUTPUT_BATCH],
            best_sums: [0.0; MULTI_OUTPUT_BATCH],
        }
    }

    /// Set the target means of a node.
    ///
    /// ### Params
    ///
    /// * `sparse_y` - Targets of the batch.
    /// * `samples` - Samples of the node.
    ///
    /// ### Returns
    ///
    /// The variance of the node, summed over targets.
    fn set_means(&mut self, sparse_y: &SparseYBatch, samples: &[u32]) -> f32 {
        let mut sums = [0.0f32; MULTI_OUTPUT_BATCH];
        let mut sum_sq = 0.0f64;
        for &s in samples {
            sum_sq += sparse_y.add_cell(s as usize, &mut sums) as f64;
        }
        let inv_n = 1.0 / samples.len() as f32;
        self.means = sums.map(|s| s * inv_n);
        let mean_sq: f64 = self.means.iter().map(|&m| (m * m) as f64).sum();
        (sum_sq / samples.len() as f64 - mean_sq) as f32
    }

    /// Look up the bins of the node's samples.
    ///
    /// ### Params
    ///
    /// * `col` - Quantised feature column for all cells.
    /// * `samples` - Samples of the node.
    ///
    /// ### Returns
    ///
    /// Lowest and highest bin.
    #[inline]
    fn gather_bins(&mut self, col: &[u8], samples: &[u32]) -> (u8, u8) {
        let bins = &mut self.bins[..samples.len()];
        for (b, &s) in bins.iter_mut().zip(samples) {
            *b = col[s as usize];
        }
        bins.iter()
            .fold((u8::MAX, 0), |(lo, hi), &b| (lo.min(b), hi.max(b)))
    }

    /// Collect the positions of the samples on one side of a threshold.
    ///
    /// ### Params
    ///
    /// * `n` - Samples in the node.
    /// * `threshold` - Bin to compare with.
    /// * `right` - Collect bins above the threshold rather than at or below.
    ///
    /// ### Returns
    ///
    /// Number of positions written to `kept`.
    #[inline]
    fn keep_side(&mut self, n: usize, threshold: u8, right: bool) -> usize {
        let kept = &mut self.kept[..n];
        let mut m = 0usize;
        // Always write, advance only past a hit: no branch to mispredict
        for (i, &b) in self.bins[..n].iter().enumerate() {
            kept[m] = i as u32;
            m += ((b > threshold) == right) as usize;
        }
        m
    }

    /// Score a drawn threshold from the smaller of its two sides.
    ///
    /// The two sides deviate from the node mean by opposite amounts, so either
    /// gives the score.
    ///
    /// ### Params
    ///
    /// * `sparse_y` - Targets of the batch.
    /// * `samples` - Samples of the node.
    /// * `feature` - Feature being evaluated.
    /// * `threshold` - Drawn threshold.
    /// * `min_samples_leaf` - Minimum samples per child.
    /// * `best` - Best split so far, updated in place.
    fn score_threshold(
        &mut self,
        sparse_y: &SparseYBatch,
        samples: &[u32],
        feature: usize,
        threshold: u8,
        min_samples_leaf: usize,
        best: &mut MultiSplit,
    ) {
        let n = samples.len();
        let n_right = self.bins[..n]
            .iter()
            .map(|&b| (b > threshold) as u32)
            .sum::<u32>() as usize;
        let n_side = n_right.min(n - n_right);
        if n_side < min_samples_leaf {
            return;
        }
        let m = self.keep_side(n, threshold, n_right == n_side);

        let mut sums = [0.0f32; MULTI_OUTPUT_BATCH];
        for &i in &self.kept[..m] {
            sparse_y.add_cell(samples[i as usize] as usize, &mut sums);
        }
        let mut side = [0.0f32; MULTI_OUTPUT_BATCH];
        let dev = add_side_deviation_simd(&mut side, &sums, &self.means, n_side as f32);
        let score = dev / (n_side as f32 * (n - n_side) as f32);
        if score > best.score {
            *best = MultiSplit {
                score,
                feature,
                threshold,
                n_side,
            };
            self.best_sums = side;
        }
    }

    /// Score every threshold of a feature.
    ///
    /// Walks the occupied bins from the top, growing the right side. The lowest
    /// bin is never on the right of a split, so its samples, usually the cells
    /// without the TF, are not accumulated at all.
    ///
    /// ### Params
    ///
    /// * `sparse_y` - Targets of the batch.
    /// * `samples` - Samples of the node.
    /// * `feature` - Feature being evaluated.
    /// * `bin_range` - Lowest and highest bin of the feature in the node.
    /// * `min_samples_leaf` - Minimum samples per child.
    /// * `best` - Best split so far, updated in place.
    fn score_all_thresholds(
        &mut self,
        sparse_y: &SparseYBatch,
        samples: &[u32],
        feature: usize,
        bin_range: (u8, u8),
        min_samples_leaf: usize,
        best: &mut MultiSplit,
    ) {
        let n = samples.len();
        let m = self.keep_side(n, bin_range.0, true);
        if m < min_samples_leaf {
            return;
        }
        for &i in &self.kept[..m] {
            let bin = self.bins[i as usize] as usize;
            self.counts[bin] += 1;
            sparse_y.add_cell(samples[i as usize] as usize, &mut self.hist[bin]);
        }

        let mut right = [0.0f32; MULTI_OUTPUT_BATCH];
        let mut n_right = 0usize;
        for bin in (bin_range.0 as usize + 1..=bin_range.1 as usize).rev() {
            if self.counts[bin] == 0 {
                continue;
            }
            n_right += self.counts[bin] as usize;
            self.counts[bin] = 0;
            let row = std::mem::replace(&mut self.hist[bin], [0.0; MULTI_OUTPUT_BATCH]);
            let dev = add_side_deviation_simd(&mut right, &row, &self.means, n_right as f32);
            if n_right < min_samples_leaf || n - n_right < min_samples_leaf {
                continue;
            }
            let score = dev / (n_right as f32 * (n - n_right) as f32);
            if score > best.score {
                *best = MultiSplit {
                    score,
                    feature,
                    threshold: bin as u8 - 1,
                    n_side: n_right,
                };
                self.best_sums = right;
            }
        }
    }
}

//////////////////
// Tree helpers //
//////////////////

/// Extract per-target importance vectors from the interleaved
/// accumulator and normalise each to sum to 1.0.
///
/// The interleaved layout is `importances[feature * n_targets + target]`.
///
/// ### Params
///
/// * `importances` - Flat interleaved importance accumulator.
/// * `n_features` - Number of features.
/// * `n_targets` - Number of targets in the batch.
///
/// ### Returns
///
/// `result[target_idx]` is a `Vec<f32>` of length `n_features`,
/// normalised to sum to 1.0.
fn extract_and_normalise_multi_importances(
    importances: &[f32],
    n_features: usize,
    n_targets: usize,
) -> Vec<Vec<f32>> {
    let mut result = Vec::with_capacity(n_targets);
    for k in 0..n_targets {
        let mut target_imp = Vec::with_capacity(n_features);
        for f in 0..n_features {
            target_imp.push(importances[f * n_targets + k]);
        }
        normalise_importances(&mut target_imp);
        result.push(target_imp);
    }
    result
}

///////////////////
// Tree building //
///////////////////

/// Recursively build one node of a multi-output tree.
///
/// Only the importances are kept, not the tree. The split score is the variance
/// reduction summed over targets. For a side with `m` of the `n` samples and
/// Y sum `s`, a target's variance reduction is
/// `(s - m * mean)^2 / (m * (n - m))`, so neither sums of squares nor the other
/// side are needed.
///
/// ### Params
///
/// * `sparse_y` - Targets of the batch.
/// * `x` - Quantised feature store.
/// * `samples` - Samples of the node, ascending; partitioned in place around
///   the best split.
/// * `n_total` - Samples at the tree root, weights the importances.
/// * `n_targets` - Number of targets in the batch.
/// * `n_features_split` - Number of features to sample at each split.
/// * `config` - Learner configuration.
/// * `depth` - Depth of the node.
/// * `importances` - Accumulated importances; layout
///   `[feature * n_targets + target]`.
/// * `scratch` - Reusable scratch buffers.
/// * `rng` - Per-tree RNG.
#[allow(clippy::too_many_arguments)]
fn build_node_multi(
    sparse_y: &SparseYBatch,
    x: &QuantisedStore,
    samples: &mut [u32],
    n_total: usize,
    n_targets: usize,
    n_features_split: usize,
    config: &dyn TreeRegressorConfig,
    depth: usize,
    importances: &mut [f32],
    scratch: &mut MultiScratch,
    rng: &mut SmallRng,
) {
    let n = samples.len();
    let min_samples_leaf = config.min_samples_leaf().max(1);
    if n < 2 * min_samples_leaf || config.max_depth().is_some_and(|d| depth >= d) {
        return;
    }
    if scratch.set_means(sparse_y, samples) < config.min_variance() {
        return;
    }

    let k_feats = sample_features(&mut scratch.feat_buf, x.n_features, n_features_split, rng);
    let mut best = MultiSplit {
        score: 0.0,
        feature: usize::MAX,
        threshold: 0,
        n_side: 0,
    };
    for i in 0..k_feats {
        let feature = scratch.feat_buf[i];
        let bin_range = scratch.gather_bins(x.get_col(feature), samples);
        if bin_range.0 == bin_range.1 {
            continue;
        }
        if config.random_threshold() {
            for _ in 0..config.n_thresholds() {
                let threshold = rng.random_range(bin_range.0..bin_range.1);
                scratch.score_threshold(
                    sparse_y,
                    samples,
                    feature,
                    threshold,
                    min_samples_leaf,
                    &mut best,
                );
            }
        } else {
            scratch.score_all_thresholds(
                sparse_y,
                samples,
                feature,
                bin_range,
                min_samples_leaf,
                &mut best,
            );
        }
    }
    if best.feature == usize::MAX {
        return;
    }

    let n_side = best.n_side as f32;
    let weight = n as f32 / n_total as f32 / (n_side * (n - best.n_side) as f32);
    let row = &mut importances[best.feature * n_targets..(best.feature + 1) * n_targets];
    for ((imp, &s), &mean) in row.iter_mut().zip(&scratch.best_sums).zip(&scratch.means) {
        let dev = s - n_side * mean;
        *imp += weight * dev * dev;
    }

    let n_left =
        scratch
            .partitions
            .partition_train(samples, x.get_col(best.feature), best.threshold);
    let (left, right) = samples.split_at_mut(n_left);
    for child in [left, right] {
        build_node_multi(
            sparse_y,
            x,
            child,
            n_total,
            n_targets,
            n_features_split,
            config,
            depth + 1,
            importances,
            scratch,
            rng,
        );
    }
}

//////////////////
// Core fitting //
//////////////////

/// Fit a tree ensemble for a batch of target genes simultaneously.
///
/// ### Params
///
/// * `targets` - Sparse target gene expression columns for this batch, at most
///   [`MULTI_OUTPUT_BATCH`].
/// * `feature_matrix` - Quantised TF feature store shared across all targets.
/// * `n_samples` - Number of cells.
/// * `config` - Learner configuration.
/// * `seed` - Base seed for reproducibility; each tree gets a derived seed.
///
/// ### Returns
///
/// One importance vector per target: `result[target_idx][feature_idx]`.
/// Importance values are normalised to sum to 1.0 per target.
pub fn fit_multi_trees_sparse(
    targets: &[SparseAxis<u32, f32>],
    feature_matrix: &QuantisedStore,
    n_samples: usize,
    config: &dyn TreeRegressorConfig,
    seed: usize,
) -> Result<Vec<Vec<f32>>, ScErrors> {
    let n_features = feature_matrix.n_features;
    let n_targets = targets.len();
    if n_targets > MULTI_OUTPUT_BATCH {
        return Err(CoreErrors::InvalidArgument(format!(
            "a batch holds at most {MULTI_OUTPUT_BATCH} targets, got {n_targets}"
        ))
        .into());
    }
    let n_features_split = resolve_n_features_split(config.n_features_split(), n_features);

    let n_sub = if let Some(frac) = config.subsample_frac() {
        ((n_samples as f32 * frac).round() as usize).max(2 * config.min_samples_leaf())
    } else if config.subsample_rate() >= 1.0 {
        n_samples
    } else {
        ((n_samples as f32 * config.subsample_rate()).round() as usize)
            .max(2 * config.min_samples_leaf())
    };

    let sparse_y = SparseYBatch::from_targets(targets, n_samples)?;

    let mut sampler = SampleSplitter::new(n_samples);
    let mut scratch = MultiScratch::new(n_features, n_samples);
    let mut importances = vec![0.0f32; n_features * n_targets];

    for tree_idx in 0..config.n_trees() {
        let mut rng = SmallRng::seed_from_u64(tree_seed(seed, tree_idx));
        if config.bootstrap() && n_sub < n_samples {
            sampler.bootstrap(n_sub, &mut rng);
        } else {
            sampler.split(n_sub, &mut rng);
        }
        let n_active = sampler.train.len();
        build_node_multi(
            &sparse_y,
            feature_matrix,
            &mut sampler.train,
            n_active,
            n_targets,
            n_features_split,
            config,
            0,
            &mut importances,
            &mut scratch,
            &mut rng,
        );
    }

    Ok(extract_and_normalise_multi_importances(
        &importances,
        n_features,
        n_targets,
    ))
}

/////////
// GBM //
/////////

/// Residual sum and sample count of one histogram bin, or of one cell.
#[derive(Clone, Copy, Default)]
struct BinStat {
    /// Sum of residuals.
    sum: f32,
    /// Number of training samples.
    n: u32,
}

/// Best split found so far in a GBM node.
struct GbmSplit {
    /// Variance reduction.
    score: f32,
    /// Feature of the split, `usize::MAX` for none.
    feature: usize,
    /// Samples with a bin at or below this go left.
    threshold: u8,
    /// Sum of residuals in the right child.
    sum_right: f32,
}

/// Scratch buffers for the single-target GBM, reused across all trees and
/// nodes.
struct GbmBuffers {
    /// Candidate feature columns, permuted in place.
    feat_buf: Vec<usize>,
    /// Partition buffers for the training and out-of-bag samples.
    partitions: PartitionBuffers,
    /// Histogram of the current feature.
    hist: [BinStat; N_BINS],
    /// Residual and count 1 of every training cell of the current node, zero
    /// everywhere else. Lets a scan over a feature's non-zero cells add cells
    /// outside the node as nothing instead of branching on membership.
    in_node: Vec<BinStat>,
    /// Residuals of the current node's training samples, in sample order.
    residuals: Vec<f32>,
}

impl GbmBuffers {
    /// Allocate the buffers.
    ///
    /// ### Params
    ///
    /// * `n_features` - Number of features.
    /// * `n_samples` - Number of cells.
    ///
    /// ### Returns
    ///
    /// Initialised self
    fn new(n_features: usize, n_samples: usize) -> Self {
        Self {
            feat_buf: (0..n_features).collect(),
            partitions: PartitionBuffers::new(n_samples),
            hist: [BinStat::default(); N_BINS],
            in_node: vec![BinStat::default(); n_samples],
            residuals: Vec::with_capacity(n_samples),
        }
    }

    /// Fill the histogram of one feature for the current node.
    ///
    /// Scans whichever is shorter, the feature's non-zero cells or the node's
    /// samples. Bin 0 is only right in the second case; the split scan never
    /// reads it.
    ///
    /// ### Params
    ///
    /// * `x` - Quantised feature store.
    /// * `feature` - Feature to bin.
    /// * `samples` - Training samples of the node.
    #[inline]
    fn fill_histogram(&mut self, x: &QuantisedStore, feature: usize, samples: &[u32]) {
        self.hist = [BinStat::default(); N_BINS];
        let (cells, bins) = x.non_zero(feature);
        if cells.len() <= samples.len() {
            for (&c, &b) in cells.iter().zip(bins) {
                let cell = self.in_node[c as usize];
                let bin = &mut self.hist[b as usize];
                bin.sum += cell.sum;
                bin.n += cell.n;
            }
        } else {
            let col = x.get_col(feature);
            for (&s, &r) in samples.iter().zip(&self.residuals) {
                let bin = &mut self.hist[col[s as usize] as usize];
                bin.sum += r;
                bin.n += 1;
            }
        }
    }

    /// Score every threshold of the binned feature.
    ///
    /// Walks the bins from the top, growing the right side. With `d` the right
    /// sum minus its expectation under the node mean, the variance reduction is
    /// `d^2 / (n_left * n_right)`.
    ///
    /// ### Params
    ///
    /// * `feature` - Feature the histogram belongs to.
    /// * `n` - Training samples in the node.
    /// * `mean` - Mean residual of the node.
    /// * `min_samples_leaf` - Minimum samples per child.
    /// * `best` - Best split so far, updated in place.
    #[inline]
    fn score_thresholds(
        &self,
        feature: usize,
        n: u32,
        mean: f32,
        min_samples_leaf: u32,
        best: &mut GbmSplit,
    ) {
        let mut sum_right = 0.0f32;
        let mut n_right = 0u32;
        for bin in (1..N_BINS).rev() {
            let stat = self.hist[bin];
            if stat.n == 0 {
                continue;
            }
            sum_right += stat.sum;
            n_right += stat.n;
            if n_right < min_samples_leaf {
                continue;
            }
            let n_left = n - n_right;
            if n_left < min_samples_leaf {
                return;
            }
            let d = sum_right - n_right as f32 * mean;
            let scale = n_left as f32 * n_right as f32;
            // Compared as a product: most candidates lose and skip the division
            if d * d > best.score * scale {
                *best = GbmSplit {
                    score: d * d / scale,
                    feature,
                    threshold: bin as u8 - 1,
                    sum_right,
                };
            }
        }
    }
}

/// Recursively build one node of a GRNBoost2 tree.
///
/// Leaves update the residuals and the out-of-bag improvement in place; splits
/// add their weighted variance reduction to the importances.
///
/// ### Params
///
/// * `x` - Quantised feature store.
/// * `residuals` - Residual per cell, updated in place at the leaves.
/// * `train` - Training samples of the node, ascending; partitioned in place.
/// * `oob` - Out-of-bag samples of the node; partitioned in place.
/// * `n_total` - Training samples at the root, weights the importances.
/// * `n_features_split` - Features to evaluate per node.
/// * `config` - GBM configuration.
/// * `depth` - Depth of the node.
/// * `importances` - Accumulated feature importances.
/// * `oob_improvement` - Accumulated out-of-bag improvement.
/// * `bufs` - Reusable scratch buffers.
/// * `rng` - RNG for feature subsampling.
#[allow(clippy::too_many_arguments)]
fn build_gbm_node(
    x: &QuantisedStore,
    residuals: &mut [f32],
    train: &mut [u32],
    oob: &mut [u32],
    n_total: usize,
    n_features_split: usize,
    config: &GradientBoostingConfig,
    depth: usize,
    importances: &mut [f32],
    oob_improvement: &mut f32,
    bufs: &mut GbmBuffers,
    rng: &mut SmallRng,
) {
    let n = train.len();
    let min_samples_leaf = config.min_samples_leaf.max(1);

    bufs.residuals.clear();
    bufs.residuals
        .extend(train.iter().map(|&s| residuals[s as usize]));
    let (sum, sum_sq) = sum_and_squares(&bufs.residuals);

    let mut best = GbmSplit {
        score: 0.0,
        feature: usize::MAX,
        threshold: 0,
        sum_right: 0.0,
    };
    if depth < config.max_depth
        && n >= 2 * min_samples_leaf
        && node_variance(sum, sum_sq, n) >= MIN_NODE_VARIANCE
    {
        for (&s, &r) in train.iter().zip(&bufs.residuals) {
            bufs.in_node[s as usize] = BinStat { sum: r, n: 1 };
        }
        let n_candidates = bufs.feat_buf.len();
        let k_feats = sample_features(&mut bufs.feat_buf, n_candidates, n_features_split, rng);
        let mean = sum / n as f32;
        for i in 0..k_feats {
            let feature = bufs.feat_buf[i];
            // The right child only ever holds non-zero cells
            if x.non_zero(feature).0.len() < min_samples_leaf {
                continue;
            }
            bufs.fill_histogram(x, feature, train);
            bufs.score_thresholds(feature, n as u32, mean, min_samples_leaf as u32, &mut best);
        }
        for &s in train.iter() {
            bufs.in_node[s as usize] = BinStat::default();
        }
    }

    if best.feature == usize::MAX {
        apply_regression_leaf(
            residuals,
            train,
            oob,
            sum,
            n,
            config.learning_rate,
            oob_improvement,
        );
        return;
    }
    importances[best.feature] += best.score * n as f32 / n_total as f32;

    let col = x.get_col(best.feature);
    let n_left = bufs.partitions.partition_train(train, col, best.threshold);
    let n_oob_left = bufs.partitions.partition_oob(oob, col, best.threshold);
    let (left_train, right_train) = train.split_at_mut(n_left);
    let (left_oob, right_oob) = oob.split_at_mut(n_oob_left);
    let children = [
        (left_train, left_oob, sum - best.sum_right),
        (right_train, right_oob, best.sum_right),
    ];

    for (train, oob, child_sum) in children {
        if depth + 1 >= config.max_depth {
            let n_child = train.len();
            apply_regression_leaf(
                residuals,
                train,
                oob,
                child_sum,
                n_child,
                config.learning_rate,
                oob_improvement,
            );
        } else {
            build_gbm_node(
                x,
                residuals,
                train,
                oob,
                n_total,
                n_features_split,
                config,
                depth + 1,
                importances,
                oob_improvement,
                bufs,
                rng,
            );
        }
    }
}

//////////////////
// Core fitting //
//////////////////

/// Residuals before the first boosting round: the target minus its mean.
///
/// The mean is the starting prediction, as in arboreto. A constant offset never
/// moves a split, but its slow shrinkage counts as out-of-bag improvement and
/// delays early stopping.
///
/// ### Params
///
/// * `target` - Sparse target gene expression column.
/// * `n_samples` - Number of cells.
///
/// ### Returns
///
/// One residual per cell.
fn centred_target(target: &SparseAxis<u32, f32>, n_samples: usize) -> Result<Vec<f32>, ScErrors> {
    let (indices, values) = target.get_indices_data_2()?;
    let sum: f64 = values.iter().map(|&v| v as f64).sum();
    let mean = (sum / n_samples as f64) as f32;
    let mut residuals = vec![-mean; n_samples];
    for (&idx, &v) in indices.iter().zip(values) {
        residuals[idx] = v - mean;
    }
    Ok(residuals)
}

/// Fit a GRNBoost2-style GBM for a single target gene.
///
/// Trees are built sequentially, each fitting the residuals of the prior
/// ensemble on a random share of the cells. The rest are used for early
/// stopping. A tree looks only at the cells in which a TF is detected, so the
/// cost of a feature follows its number of non-zero cells.
///
/// ### Params
///
/// * `target` - Sparse target gene expression column.
/// * `feature_matrix` - Quantised TF feature store.
/// * `n_samples` - Number of cells.
/// * `config` - GBM configuration.
/// * `seed` - Base seed for reproducibility.
///
/// ### Returns
///
/// Normalised importance vector (sums to 1.0) over all features.
pub fn fit_grnboost2_sparse(
    target: &SparseAxis<u32, f32>,
    feature_matrix: &QuantisedStore,
    n_samples: usize,
    config: &GradientBoostingConfig,
    seed: usize,
) -> Result<Vec<f32>, ScErrors> {
    fit_gbm(target, feature_matrix, n_samples, config, None, seed)
}

/// [`fit_grnboost2_sparse`] without `self_feature` among the predictors, for a
/// target that is itself one of the TFs.
///
/// ### Params
///
/// * `target` - Sparse target gene expression column.
/// * `feature_matrix` - Quantised TF feature store.
/// * `n_samples` - Number of cells.
/// * `config` - GBM configuration.
/// * `self_feature` - Column of the target itself, if it is a TF.
/// * `seed` - Base seed for reproducibility.
///
/// ### Returns
///
/// Normalised importance vector over all feature columns; `self_feature` is 0.
fn fit_gbm(
    target: &SparseAxis<u32, f32>,
    feature_matrix: &QuantisedStore,
    n_samples: usize,
    config: &GradientBoostingConfig,
    self_feature: Option<usize>,
    seed: usize,
) -> Result<Vec<f32>, ScErrors> {
    let n_features = feature_matrix.n_features;
    let mut residuals = centred_target(target, n_samples)?;
    let mut importances = vec![0.0f32; n_features];
    let mut early_stop = EarlyStopMonitor::new(config.early_stop_window);
    let mut sampler = SampleSplitter::new(n_samples);
    let mut bufs = GbmBuffers::new(n_features, n_samples);
    bufs.feat_buf.retain(|&f| Some(f) != self_feature);

    let n_features_split = match config.n_features_split {
        0 => ((bufs.feat_buf.len() as f32 * GBM_FEATURE_FRACTION) as usize).max(1),
        k => k,
    };
    let n_train = ((n_samples as f32 * config.subsample_rate).round() as usize)
        .max(2 * config.min_samples_leaf)
        .min(n_samples);
    let n_oob = n_samples - n_train;

    for tree_idx in 0..config.n_trees_max {
        let mut rng = SmallRng::seed_from_u64(tree_seed(seed, tree_idx));
        sampler.split(n_train, &mut rng);

        let mut oob_improvement = 0.0f32;
        build_gbm_node(
            feature_matrix,
            &mut residuals,
            &mut sampler.train,
            &mut sampler.oob,
            n_train,
            n_features_split,
            config,
            0,
            &mut importances,
            &mut oob_improvement,
            &mut bufs,
            &mut rng,
        );

        // Without out-of-bag cells there is nothing to stop on
        if n_oob > 0 && early_stop.push(oob_improvement / n_oob as f32) {
            break;
        }
    }

    normalise_importances(&mut importances);
    Ok(importances)
}

///////////////////
// Gene batching //
///////////////////

/// Strategy for grouping target genes into multi-output batches
#[derive(Clone, Debug, Default)]
pub enum GeneBatchStrategy {
    /// Shuffle genes randomly before chunking
    #[default]
    Random,
    /// Group genes by expression correlation via SVD + k-means
    /// Fields: (n_svd_components, n_subsampled_cells)
    Correlated {
        /// Number of n_svd
        n_comp: usize,
        /// Number of cells to subsample
        n_cells_subsample: usize,
    },
}

/// Parse the gene batching strategy
///
/// ### Params
///
/// * `s` - String defining the gene batch strategy
/// * `n_comp` - Number of PCs to use for the (randomised) SVD
/// * `n_cells_subsample` - Number of cells to subsample for very large data
///   sets
///
/// ### Returns
///
/// The GeneBatchStrategy option
pub fn parse_gene_batch_strategy(
    s: &str,
    n_comp: usize,
    n_cells_subsample: usize,
) -> Option<GeneBatchStrategy> {
    match s.to_lowercase().as_str() {
        "random" => Some(GeneBatchStrategy::Random),
        "correlated" => Some(GeneBatchStrategy::Correlated {
            n_comp,
            n_cells_subsample,
        }),
        _ => None,
    }
}

/// Chunk a flat gene list into batches of at most `batch_size`.
///
/// ### Params
///
/// * `genes` - Indices of the genes
/// * `batch_size` - Maximum batch size
///
/// ### Returns
///
/// A vector of batches, each containing at most `batch_size` gene indices
fn chunk_into_batches(genes: &[usize], batch_size: usize) -> Vec<Vec<usize>> {
    genes.chunks(batch_size).map(|c| c.to_vec()).collect()
}

/// Group consecutive batches into I/O reads of at most `max_genes` genes,
/// never splitting a batch across reads. Returns [start, end) batch indices.
///
/// ### Params
///
/// * `batches` - Slice of gene batches to group
/// * `max_genes` - Maximum number of genes per I/O group
///
/// ### Returns
///
/// Half-open `[start, end)` index ranges into `batches`, each covering at
/// most `max_genes` genes without splitting a batch across groups
pub fn group_batches_for_io(batches: &[Vec<usize>], max_genes: usize) -> Vec<(usize, usize)> {
    let mut groups = Vec::new();
    let mut start = 0usize;
    let mut count = 0usize;
    for (i, b) in batches.iter().enumerate() {
        if count > 0 && count + b.len() > max_genes {
            groups.push((start, i));
            start = i;
            count = 0;
        }
        count += b.len();
    }
    if start < batches.len() {
        groups.push((start, batches.len()));
    }
    groups
}

/// Batch genes randomly
///
/// ### Params
///
/// * `gene_indices` - The genes to include
/// * `seed` - Random seed
///
/// ### Returns
///
/// Returns the shuffled indices
pub fn batch_genes_random(gene_indices: &[usize], seed: usize) -> Vec<usize> {
    let mut indices = gene_indices.to_vec();
    let mut rng = SmallRng::seed_from_u64(seed as u64);
    // Fisher-Yates
    for i in (1..indices.len()).rev() {
        let j = rng.random_range(0..=i);
        indices.swap(i, j);
    }
    indices
}

/// Subsampling of cells
///
/// ### Params
///
/// * `cell_indices` - The indices to take forward
/// * `n_target` - Number of cells to return
/// * `seed` - For reproducibility
///
/// ### Returns
///
/// Indices of cells to keep here
pub fn subsample_cells(cell_indices: &[usize], n_target: usize, seed: usize) -> Vec<usize> {
    if cell_indices.len() <= n_target {
        return cell_indices.to_vec();
    }
    let mut indices = cell_indices.to_vec();
    let mut rng = SmallRng::seed_from_u64(seed as u64);
    // Partial Fisher-Yates for n_target elements
    for i in 0..n_target {
        let j = rng.random_range(i..indices.len());
        indices.swap(i, j);
    }
    indices.truncate(n_target);
    indices
}

/// Batch genes by correlation structure
///
/// Runs randomised SVD on a subset of the cells, uses the gene loadings
/// to cluster the genes together into sensible batches of genes.
///
/// ### Params
///
/// * `reader` - Reader over the gene-based count store
/// * `gene_indices` - The genes to include
/// * `batch_size` - Size of the batches
/// * `n_components` - Number of components to use for the clustering
/// * `n_cells_subsample` - Number of cells to subsample
/// * `seed` - Seed for reproducibility
/// * `verbose` - If `0` -> silent or `1` for normal verbosity, `2` for detailed
///   verbosity.
///
/// ### Returns
///
/// Returns gene indices reordered so that co-expressed genes are contiguous for
/// subsequent batching
#[allow(clippy::too_many_arguments)]
fn batch_genes_correlated<S: SingleCellReading>(
    reader: &S,
    gene_indices: &[usize],
    cell_indices: &[usize],
    batch_size: usize,
    n_components: usize,
    n_cells_subsample: usize,
    seed: usize,
    verbose: usize,
) -> Result<Vec<Vec<usize>>, ScErrors> {
    let verbosity = parse_verbosity_level(verbose);

    let n_genes = gene_indices.len();
    let n_centroids = n_genes.div_ceil(batch_size);

    let sub_cells = subsample_cells(cell_indices, n_cells_subsample, seed);

    if verbosity.normal_verbosity() {
        println!(
            "Computing gene loadings: {} genes, {} subsampled cells, {} components",
            n_genes,
            sub_cells.len(),
            n_components
        );
    }

    let pca_params = SingleCellPcaParams::new(true, true, PcaSolver::Randomised, false, 1e4);

    // loadings is (n_genes, n_components)
    // using a streaming version here to avoid memory blowing up
    let (_, loadings, _, _) = pca_on_sc_streaming(
        reader,
        &sub_cells,
        gene_indices,
        n_components,
        &pca_params,
        None,
        seed,
        false,
        SCENIC_GENE_CHUNK_SIZE,
        verbose,
    )?;

    // flatten to row-major for k-means: gene g, component c -> [g * dim + c]
    let dim = loadings.ncols();
    let mut gene_loadings = vec![0.0f32; n_genes * dim];
    for g in 0..n_genes {
        for c in 0..dim {
            gene_loadings[g * dim + c] = loadings[(g, c)];
        }
    }

    if verbosity.normal_verbosity() {
        println!("Clustering {} genes into {} groups", n_genes, n_centroids);
    }

    let k_means_params = KMeansParamsWrappers::default();

    let centroids = train_centroids(
        &gene_loadings,
        dim,
        n_genes,
        n_centroids,
        &Dist::SquaredEuclidean,
        Some(k_means_params.get_data()),
        seed,
        verbosity_from_flag(verbosity.detailed_verbosity()),
    )?;

    let centroid_norms: Vec<f32> = (0..n_centroids)
        .map(|i| {
            let c = &centroids[i * dim..(i + 1) * dim];
            f32::dot_simd(c, c)
        })
        .collect();

    let data_norms: Vec<f32> = (0..n_genes)
        .map(|i| {
            let v = &gene_loadings[i * dim..(i + 1) * dim];
            f32::dot_simd(v, v)
        })
        .collect();

    let assignments = assign_all_parallel(
        &gene_loadings,
        &data_norms,
        dim,
        n_genes,
        &centroids,
        &centroid_norms,
        n_centroids,
        &Dist::SquaredEuclidean,
    );

    let mut clusters: Vec<Vec<usize>> = vec![Vec::new(); n_centroids];
    for (i, &cluster_id) in assignments.iter().enumerate() {
        clusters[cluster_id as usize].push(gene_indices[i]);
    }

    let mut rng = SmallRng::seed_from_u64(seed.wrapping_add(1) as u64);
    let mut batches: Vec<Vec<usize>> = Vec::with_capacity(n_centroids);
    for cluster in &mut clusters {
        if cluster.is_empty() {
            continue;
        }
        for i in (1..cluster.len()).rev() {
            let j = rng.random_range(0..=i);
            cluster.swap(i, j);
        }
        // split into <= batch_size pieces so a batch never straddles a cluster
        for chunk in cluster.chunks(batch_size) {
            batches.push(chunk.to_vec());
        }
    }

    Ok(batches)
}

/// Reorder gene indices into batches of `batch_size` according to the chosen
/// strategy.
///
/// ### Params
///
/// * `reader` - Reader over the sparse expression store.
/// * `gene_indices` - Target gene indices to batch.
/// * `cell_indices` - Cell indices in use.
/// * `batch_size` - Target batch size (MULTI_OUTPUT_BATCH).
/// * `strategy` - Batching strategy.
/// * `seed` - RNG seed.
/// * `verbose` - If `0` -> silent or `1` for normal verbosity, `2` for detailed
///   verbosity.
///
/// ### Returns
///
/// The gene indices partitioned into batches of at most `batch_size`,
/// ordered according to the chosen strategy
pub fn batch_genes<S: SingleCellReading>(
    reader: &S,
    gene_indices: &[usize],
    cell_indices: &[usize],
    batch_size: usize,
    strategy: &GeneBatchStrategy,
    seed: usize,
    verbose: usize,
) -> Result<Vec<Vec<usize>>, ScErrors> {
    match strategy {
        GeneBatchStrategy::Random => Ok(chunk_into_batches(
            &batch_genes_random(gene_indices, seed),
            batch_size,
        )),
        GeneBatchStrategy::Correlated {
            n_comp,
            n_cells_subsample,
        } => {
            if gene_indices.len() <= batch_size {
                return Ok(chunk_into_batches(
                    &batch_genes_random(gene_indices, seed),
                    batch_size,
                ));
            }
            batch_genes_correlated(
                reader,
                gene_indices,
                cell_indices,
                batch_size,
                *n_comp,
                (*n_cells_subsample).min(cell_indices.len()),
                seed,
                verbose,
            )
        }
    }
}

/////////////////////
// Fit type choice //
/////////////////////

/// Assemble per-gene importance vectors into a genes x TFs matrix.
///
/// Rows shorter than `n_tfs` are zero-padded.
///
/// ### Params
///
/// * `rows` - One importance vector per gene.
/// * `n_genes` - Number of genes (rows of the output).
/// * `n_tfs` - Number of TFs (columns of the output).
///
/// ### Returns
///
/// Column-major `n_genes x n_tfs` matrix.
fn importance_rows_to_mat(rows: &[Vec<f32>], n_genes: usize, n_tfs: usize) -> Mat<f32> {
    let mut flat = vec![0.0_f32; n_genes * n_tfs];
    flat.par_chunks_mut(n_genes.max(1))
        .enumerate()
        .for_each(|(j, col)| {
            for (slot, row) in col.iter_mut().zip(rows.iter()) {
                if let Some(&v) = row.get(j) {
                    *slot = v;
                }
            }
        });
    MatRef::from_column_major_slice(&flat, n_genes, n_tfs).to_owned()
}

/// Feature importances from the multi-output tree learners (random forest,
/// extra trees): targets are fitted in batches, one forest per batch.
///
/// ### Params
///
/// * `reader` - Reader over the gene-based store
/// * `cell_set` - The cells to fit on
/// * `cell_indices` - The same cells, in order
/// * `gene_indices` - Target genes
/// * `tf_data` - Quantised TF expression of the cells
/// * `n_cells` - Number of cells
/// * `n_tfs` - Number of TFs
/// * `n_genes` - Number of target genes
/// * `scenic_params` - The SCENIC parameters
/// * `seed` - Seed of the learners
/// * `verbose` - `0` silent, `1` normal, `2` detailed
/// * `start_total` - Start of the whole run, for the progress lines
///
/// ### Returns
///
/// A `Mat<f32>` of shape `(n_genes, n_tfs)` containing normalised
/// per-target feature importances.
#[allow(clippy::too_many_arguments)]
fn run_scenic_multi_output<S: SingleCellReading>(
    reader: &S,
    cell_set: &IndexSet<u32>,
    cell_indices: &[usize],
    gene_indices: &[usize],
    tf_data: &QuantisedStore,
    n_cells: usize,
    n_tfs: usize,
    n_genes: usize,
    scenic_params: &ScenicParams,
    seed: usize,
    verbose: usize,
    start_total: Instant,
) -> Result<Mat<f32>, ScErrors> {
    let verbosity = parse_verbosity_level(verbose);

    let n_multi_output = scenic_params
        .gene_batch_size
        .unwrap_or(MULTI_OUTPUT_BATCH)
        .min(MULTI_OUTPUT_BATCH);

    let strategy = parse_gene_batch_strategy(
        &scenic_params.gene_batch_strategy,
        scenic_params.n_pcs,
        scenic_params.n_subsample,
    )
    .unwrap_or(GeneBatchStrategy::Random);

    let batches = batch_genes(
        reader,
        gene_indices,
        cell_indices,
        n_multi_output,
        &strategy,
        seed,
        verbose,
    )?;
    let ordered_genes: Vec<usize> = batches.iter().flatten().copied().collect();

    let gene_id_to_pos: FxHashMap<usize, usize> = gene_indices
        .iter()
        .enumerate()
        .map(|(pos, &gid)| (gid, pos))
        .collect();

    let start_gene_read = Instant::now();
    let mut all_sparse_cols: Vec<SparseAxis<u32, f32>> = Vec::with_capacity(n_genes);

    for (iter, chunk) in ordered_genes.chunks(SCENIC_GENE_CHUNK_SIZE).enumerate() {
        let csc: CompressedSparseData2<u32, f32> =
            reader.read_genes_sparse(chunk, Some(cell_set), &DataLayerReturn::BothLayers)?;
        all_sparse_cols.extend(csc.to_sparse_axes());

        if verbosity.detailed_verbosity() {
            println!(
                "  Read gene chunk {}/{} ({} genes)",
                iter + 1,
                ordered_genes.len().div_ceil(SCENIC_GENE_CHUNK_SIZE),
                all_sparse_cols.len(),
            );
        }
    }

    if verbosity.normal_verbosity() {
        println!(
            "Read and filtered {} target genes in {:.2?}",
            n_genes,
            start_gene_read.elapsed()
        );
    }

    // Slice by cluster-bounded batches, not by fixed n_multi_output.
    let mut col_batches: Vec<&[SparseAxis<u32, f32>]> = Vec::with_capacity(batches.len());
    let mut offset = 0usize;
    for b in &batches {
        col_batches.push(&all_sparse_cols[offset..offset + b.len()]);
        offset += b.len();
    }
    let total_batches = col_batches.len();

    let config: &dyn TreeRegressorConfig = match &scenic_params.regression_learner {
        RegressionLearner::ExtraTrees(cfg) => cfg,
        RegressionLearner::RandomForest(cfg) => cfg,
        RegressionLearner::GradientBoosting(_) => unreachable!(),
    };

    let learner_name = match &scenic_params.regression_learner {
        RegressionLearner::ExtraTrees(_) => "ExtraTrees",
        RegressionLearner::RandomForest(_) => "RandomForest",
        RegressionLearner::GradientBoosting(_) => unreachable!(),
    };

    if verbosity.normal_verbosity() {
        println!(
            "Running SCENIC ({}) on {} genes ({} TFs, {} cells, {} batches of up to {})",
            learner_name, n_genes, n_tfs, n_cells, total_batches, n_multi_output,
        );
    }

    let start_fit = Instant::now();
    let batches_done = AtomicUsize::new(0);

    let batch_results: Vec<(usize, Vec<Vec<f32>>)> = (0..total_batches)
        .into_par_iter()
        .map(|batch_idx| {
            let batch_seed = seed.wrapping_add(batch_idx.wrapping_mul(BATCH_SEED_STRIDE));
            let imp = fit_multi_trees_sparse(
                col_batches[batch_idx],
                tf_data,
                n_cells,
                config,
                batch_seed,
            )?;

            if verbosity.normal_verbosity() {
                let done = batches_done.fetch_add(1, Ordering::Relaxed) + 1;
                report_decile_progress(
                    done,
                    done - 1,
                    total_batches,
                    "batches",
                    start_fit.elapsed(),
                );
            }

            Ok((batch_idx, imp))
        })
        .collect::<Result<Vec<_>, ScErrors>>()?;

    let mut importance_scores: Vec<Vec<f32>> = vec![Vec::new(); n_genes];

    for (batch_idx, imp_vecs) in batch_results {
        let batch_gene_ids = &batches[batch_idx];
        for (local_idx, imp) in imp_vecs.into_iter().enumerate() {
            let gene_id = batch_gene_ids[local_idx];
            let original_pos = gene_id_to_pos[&gene_id];
            importance_scores[original_pos] = imp;
        }
    }

    if verbosity.normal_verbosity() {
        println!(
            "SCENIC ({}) GRN inference complete in {:.2?}",
            learner_name,
            start_total.elapsed()
        );
    }

    Ok(importance_rows_to_mat(&importance_scores, n_genes, n_tfs))
}

/// GBM path: single-target, parallelised across individual genes.
///
/// No gene batching strategy is applied -- each gene is an independent
/// regression. All target genes are read into memory, then fitted via a
/// single `par_iter` over the full gene set.
///
/// ### Params
///
/// * `reader` - Reader for target gene I/O.
/// * `cell_set` - Set of active cell IDs for filtering.
/// * `gene_indices` - Target gene indices.
/// * `tf_data` - Quantised TF feature store.
/// * `n_cells` - Number of active cells.
/// * `n_tfs` - Number of TFs (features).
/// * `n_genes` - Number of target genes.
/// * `config` - GBM configuration.
/// * `seed` - Base random seed.
/// * `verbose` - If `0` -> silent or `1` for normal verbosity, `2` for detailed
///   verbosity.
/// * `start_total` - Timer from the top-level call for elapsed reporting.
/// * `tf_columns` - Feature column of each TF gene.
///
/// ### Returns
///
/// A `Mat<f32>` of shape `(n_genes, n_tfs)` containing normalised
/// per-target feature importances.
#[allow(clippy::too_many_arguments)]
fn run_scenic_gbm<S: SingleCellReading>(
    reader: &S,
    cell_set: &IndexSet<u32>,
    gene_indices: &[usize],
    tf_data: &QuantisedStore,
    n_cells: usize,
    n_tfs: usize,
    tf_columns: &FxHashMap<usize, usize>,
    n_genes: usize,
    config: &GradientBoostingConfig,
    seed: usize,
    verbose: usize,
    start_total: Instant,
) -> Result<Mat<f32>, ScErrors> {
    let verbosity = parse_verbosity_level(verbose);

    let start_gene_read = Instant::now();
    let mut all_sparse_cols: Vec<SparseAxis<u32, f32>> = Vec::with_capacity(n_genes);

    if verbosity.normal_verbosity() {
        println!(
            "Running GRNBoost2 on {} genes ({} TFs, {} cells, {} I/O chunks)",
            n_genes.separate_with_underscores(),
            n_tfs.separate_with_underscores(),
            n_cells.separate_with_underscores(),
            gene_indices.len().div_ceil(SCENIC_GENE_CHUNK_SIZE),
        );
    }

    for (iter, chunk) in gene_indices.chunks(SCENIC_GENE_CHUNK_SIZE).enumerate() {
        let csc: CompressedSparseData2<u32, f32> =
            reader.read_genes_sparse(chunk, Some(cell_set), &DataLayerReturn::BothLayers)?;
        all_sparse_cols.extend(csc.to_sparse_axes());

        if verbosity.detailed_verbosity() {
            println!(
                "  Read gene chunk {}/{} ({} genes)",
                iter + 1,
                gene_indices.len().div_ceil(SCENIC_GENE_CHUNK_SIZE),
                all_sparse_cols.len(),
            );
        }
    }

    if verbosity.normal_verbosity() {
        println!(
            "Read and filtered {} target genes in {:.2?}",
            n_genes,
            start_gene_read.elapsed()
        );
        println!(
            "Running GRNBoost2 on {} genes ({} TFs, {} cells)",
            n_genes, n_tfs, n_cells,
        );
    }

    let start_fit = Instant::now();
    let genes_done = AtomicUsize::new(0);

    let importance_scores: Vec<Vec<f32>> = all_sparse_cols
        .par_iter()
        .enumerate()
        .map(|(gene_idx, target)| {
            let gene_seed = seed.wrapping_add(gene_idx.wrapping_mul(BATCH_SEED_STRIDE));
            let self_feature = tf_columns.get(&gene_indices[gene_idx]).copied();
            let imp = fit_gbm(target, tf_data, n_cells, config, self_feature, gene_seed)?;

            if verbosity.normal_verbosity() {
                let done = genes_done.fetch_add(1, Ordering::Relaxed) + 1;
                report_decile_progress(done, done - 1, n_genes, "genes", start_fit.elapsed());
            }

            Ok(imp)
        })
        .collect::<Result<Vec<_>, ScErrors>>()?;

    if verbosity.normal_verbosity() {
        println!(
            "GRNBoost2 GRN inference complete in {:.2?}",
            start_total.elapsed()
        );
    }

    Ok(importance_rows_to_mat(&importance_scores, n_genes, n_tfs))
}

/// Multi-output RF/ET streaming path: read genes in I/O chunks, slice
/// into multi-output batches within each chunk, fit in parallel, drop
/// before next chunk.
///
/// ### Params
///
/// * `reader` - Reader for target gene I/O.
/// * `cell_set` - Set of active cell IDs for filtering.
/// * `cell_indices` - Cell indices as a slice (forwarded to `batch_genes`).
/// * `gene_indices` - Target gene indices.
/// * `tf_data` - Quantised TF feature store.
/// * `n_cells` - Number of active cells.
/// * `n_tfs` - Number of TFs (features).
/// * `n_genes` - Number of target genes.
/// * `scenic_params` - SCENIC configuration.
/// * `seed` - Base random seed.
/// * `verbose` - If `0` -> silent or `1` for normal verbosity, `2` for detailed
///   verbosity.
/// * `start_total` - Timer from the top-level call for elapsed reporting.
///
/// ### Returns
///
/// A `Mat<f32>` of shape `(n_genes, n_tfs)` containing normalised
/// per-target feature importances.
#[allow(clippy::too_many_arguments)]
fn run_scenic_multi_output_streaming<S: SingleCellReading>(
    reader: &S,
    cell_set: &IndexSet<u32>,
    cell_indices: &[usize],
    gene_indices: &[usize],
    tf_data: &QuantisedStore,
    n_cells: usize,
    n_tfs: usize,
    n_genes: usize,
    scenic_params: &ScenicParams,
    seed: usize,
    verbose: usize,
    start_total: Instant,
) -> Result<Mat<f32>, ScErrors> {
    let verbosity = parse_verbosity_level(verbose);

    let n_multi_output = scenic_params
        .gene_batch_size
        .unwrap_or(MULTI_OUTPUT_BATCH)
        .min(MULTI_OUTPUT_BATCH);

    let strategy = parse_gene_batch_strategy(
        &scenic_params.gene_batch_strategy,
        scenic_params.n_pcs,
        scenic_params.n_subsample,
    )
    .unwrap_or(GeneBatchStrategy::Random);

    let batches = batch_genes(
        reader,
        gene_indices,
        cell_indices,
        n_multi_output,
        &strategy,
        seed,
        verbose,
    )?;
    let io_groups = group_batches_for_io(&batches, SCENIC_GENE_CHUNK_SIZE);

    let gene_id_to_pos: FxHashMap<usize, usize> = gene_indices
        .iter()
        .enumerate()
        .map(|(pos, &gid)| (gid, pos))
        .collect();

    let config: &dyn TreeRegressorConfig = match &scenic_params.regression_learner {
        RegressionLearner::ExtraTrees(cfg) => cfg,
        RegressionLearner::RandomForest(cfg) => cfg,
        RegressionLearner::GradientBoosting(_) => unreachable!(),
    };

    let learner_name = match &scenic_params.regression_learner {
        RegressionLearner::ExtraTrees(_) => "ExtraTrees",
        RegressionLearner::RandomForest(_) => "RandomForest",
        RegressionLearner::GradientBoosting(_) => unreachable!(),
    };

    let total_io_chunks = io_groups.len();
    let mut importance_scores: Vec<Vec<f32>> = vec![Vec::new(); n_genes];
    let mut global_batch_offset: usize = 0;
    let mut genes_processed: usize = 0;

    if verbosity.normal_verbosity() {
        println!(
            "Running SCENIC ({}, streaming) on {} genes ({} TFs, {} cells, {} I/O chunks, batches of {})",
            learner_name,
            n_genes.separate_with_underscores(),
            n_tfs.separate_with_underscores(),
            n_cells.separate_with_underscores(),
            total_io_chunks,
            n_multi_output,
        );
    }

    for (chunk_idx, &(g_start, g_end)) in io_groups.iter().enumerate() {
        let start_chunk = Instant::now();
        let group = &batches[g_start..g_end];
        let io_chunk: Vec<usize> = group.iter().flatten().copied().collect();

        // read and filter chunk
        let start_io = Instant::now();
        let csc: CompressedSparseData2<u32, f32> =
            reader.read_genes_sparse(&io_chunk, Some(cell_set), &DataLayerReturn::BothLayers)?;
        let sparse_columns: Vec<SparseAxis<u32, f32>> = csc.to_sparse_axes();
        drop(csc);

        if verbosity.normal_verbosity() {
            println!(
                "  Chunk {}/{}: loaded and filtered {} genes in {:.2?}",
                chunk_idx + 1,
                total_io_chunks,
                io_chunk.len(),
                start_io.elapsed()
            );
        }

        // offsets into sparse_columns for each batch in this group
        let mut col_offsets = Vec::with_capacity(group.len() + 1);
        let mut off = 0usize;
        col_offsets.push(0);
        for b in group {
            off += b.len();
            col_offsets.push(off);
        }
        let n_batches_this_chunk = group.len();

        let start_fit = Instant::now();
        let batches_done = AtomicUsize::new(0);

        let batch_results: Vec<(usize, Vec<Vec<f32>>)> = (0..n_batches_this_chunk)
            .into_par_iter()
            .map(|local_batch_idx| {
                let batch_seed = seed.wrapping_add(
                    (global_batch_offset + local_batch_idx).wrapping_mul(BATCH_SEED_STRIDE),
                );
                let cols =
                    &sparse_columns[col_offsets[local_batch_idx]..col_offsets[local_batch_idx + 1]];
                let imp = fit_multi_trees_sparse(cols, tf_data, n_cells, config, batch_seed)?;

                if verbosity.detailed_verbosity() && n_batches_this_chunk >= 4 {
                    let done = batches_done.fetch_add(1, Ordering::Relaxed) + 1;
                    let pct = done * 100 / n_batches_this_chunk;
                    let prev_pct = (done - 1) * 100 / n_batches_this_chunk;
                    if [25, 50, 75, 100].iter().any(|&q| prev_pct < q && pct >= q) {
                        println!(
                            "    Chunk {}: ~{}% of batches done ({}/{}, {:.2?} elapsed)",
                            chunk_idx + 1,
                            pct,
                            done,
                            n_batches_this_chunk,
                            start_fit.elapsed()
                        );
                    }
                }

                Ok((local_batch_idx, imp))
            })
            .collect::<Result<Vec<_>, ScErrors>>()?;

        for (local_batch_idx, imp_vecs) in batch_results {
            let batch_gene_ids = &group[local_batch_idx];
            for (local_idx, imp) in imp_vecs.into_iter().enumerate() {
                let gene_id = batch_gene_ids[local_idx];
                let original_pos = gene_id_to_pos[&gene_id];
                importance_scores[original_pos] = imp;
            }
        }

        global_batch_offset += n_batches_this_chunk;
        genes_processed += io_chunk.len();

        if verbosity.normal_verbosity() {
            println!(
                "  Chunk {}/{}: {}/{} genes done in {:.2?} (fit: {:.2?})",
                chunk_idx + 1,
                total_io_chunks,
                genes_processed,
                n_genes,
                start_chunk.elapsed(),
                start_fit.elapsed()
            );
        }
        // sparse_columns dropped here
    }

    if verbosity.normal_verbosity() {
        println!(
            "SCENIC ({}) GRN inference (streaming) complete in {:.2?}",
            learner_name,
            start_total.elapsed()
        );
    }

    Ok(importance_rows_to_mat(&importance_scores, n_genes, n_tfs))
}

/// GBM streaming path: read genes in I/O chunks, fit each gene
/// individually within the chunk, drop chunk data before reading next.
///
/// Memory is bounded to one I/O chunk of sparse columns at a time. Each
/// gene within a chunk is an independent work unit for rayon.
///
/// ### Params
///
/// * `reader` - Reader for target gene I/O.
/// * `cell_set` - Set of active cell IDs for filtering.
/// * `gene_indices` - Target gene indices.
/// * `tf_data` - Quantised TF feature store.
/// * `n_cells` - Number of active cells.
/// * `n_tfs` - Number of TFs (features).
/// * `n_genes` - Number of target genes.
/// * `config` - GBM configuration.
/// * `seed` - Base random seed.
/// * `verbose` - If `0` -> silent or `1` for normal verbosity, `2` for detailed
///   verbosity.
/// * `start_total` - Timer from the top-level call for elapsed reporting.
/// * `tf_columns` - Feature column of each TF gene.
///
/// ### Returns
///
/// A `Mat<f32>` of shape `(n_genes, n_tfs)` containing normalised
/// per-target feature importances.
#[allow(clippy::too_many_arguments)]
fn run_scenic_gbm_streaming<S: SingleCellReading>(
    reader: &S,
    cell_set: &IndexSet<u32>,
    gene_indices: &[usize],
    tf_data: &QuantisedStore,
    n_cells: usize,
    n_tfs: usize,
    tf_columns: &FxHashMap<usize, usize>,
    n_genes: usize,
    config: &GradientBoostingConfig,
    seed: usize,
    verbose: usize,
    start_total: Instant,
) -> Result<Mat<f32>, ScErrors> {
    let verbosity = parse_verbosity_level(verbose);

    let total_io_chunks = gene_indices.len().div_ceil(SCENIC_GENE_CHUNK_SIZE);
    let mut importance_scores: Vec<Vec<f32>> = vec![Vec::new(); n_genes];
    let mut global_gene_offset: usize = 0;

    if verbosity.normal_verbosity() {
        println!(
            "Running GRNBoost2 (streaming) on {} genes ({} TFs, {} cells, {} I/O chunks)",
            n_genes.separate_with_underscores(),
            n_tfs.separate_with_underscores(),
            n_cells.separate_with_underscores(),
            total_io_chunks,
        );
    }

    for (chunk_idx, io_chunk) in gene_indices.chunks(SCENIC_GENE_CHUNK_SIZE).enumerate() {
        let start_chunk = Instant::now();

        let start_io = Instant::now();
        let csc: CompressedSparseData2<u32, f32> =
            reader.read_genes_sparse(io_chunk, Some(cell_set), &DataLayerReturn::BothLayers)?;
        let sparse_columns: Vec<SparseAxis<u32, f32>> = csc.to_sparse_axes();
        drop(csc);

        if verbosity.normal_verbosity() {
            println!(
                "  Chunk {}/{}: loaded and filtered {} genes in {:.2?}",
                chunk_idx + 1,
                total_io_chunks,
                io_chunk.len(),
                start_io.elapsed()
            );
        }

        let start_fit = Instant::now();
        let genes_done = AtomicUsize::new(0);
        let n_genes_this_chunk = sparse_columns.len();

        let chunk_results: Vec<Vec<f32>> = sparse_columns
            .par_iter()
            .enumerate()
            .map(|(local_idx, target)| {
                let gene_seed = seed
                    .wrapping_add((global_gene_offset + local_idx).wrapping_mul(BATCH_SEED_STRIDE));
                let self_feature = tf_columns.get(&io_chunk[local_idx]).copied();
                let imp = fit_gbm(target, tf_data, n_cells, config, self_feature, gene_seed)?;

                if verbosity.detailed_verbosity() && n_genes_this_chunk >= 4 {
                    let done = genes_done.fetch_add(1, Ordering::Relaxed) + 1;
                    let pct = done * 100 / n_genes_this_chunk;
                    let prev_pct = (done - 1) * 100 / n_genes_this_chunk;
                    if [25, 50, 75, 100].iter().any(|&q| prev_pct < q && pct >= q) {
                        println!(
                            "    Chunk {}: ~{}% of genes done ({}/{}, {:.2?} elapsed)",
                            chunk_idx + 1,
                            pct,
                            done,
                            n_genes_this_chunk,
                            start_fit.elapsed()
                        );
                    }
                }

                Ok(imp)
            })
            .collect::<Result<Vec<_>, ScErrors>>()?;

        for (local_idx, imp) in chunk_results.into_iter().enumerate() {
            importance_scores[global_gene_offset + local_idx] = imp;
        }

        global_gene_offset += n_genes_this_chunk;

        if verbosity.normal_verbosity() {
            println!(
                "  Chunk {}/{}: {}/{} genes done in {:.2?} (fit: {:.2?})",
                chunk_idx + 1,
                total_io_chunks,
                global_gene_offset,
                n_genes,
                start_chunk.elapsed(),
                start_fit.elapsed()
            );
        }
        // sparse_columns dropped here
    }

    if verbosity.normal_verbosity() {
        println!(
            "GRNBoost2 GRN inference (streaming) complete in {:.2?}",
            start_total.elapsed()
        );
    }

    Ok(importance_rows_to_mat(&importance_scores, n_genes, n_tfs))
}

////////////
// Params //
////////////

/// Defines the parameters to run SCENIC within the bixverse-rs implementation
///
/// Deserialises from the flat R `params_scenic()` list, see
/// [ScenicParamsSpec].
#[derive(Clone, Debug, Deserialize)]
#[serde(try_from = "ScenicParamsSpec")]
pub struct ScenicParams {
    /// Min total counts that a gene needs to reach to be included
    pub min_counts: usize,
    /// Min proportion of cells (between 0 and 1) that need to have a gene
    /// expressed to be considered for the analysis
    pub min_cells: f32,
    /// Regression learner - enum defining which regression learner to use
    pub regression_learner: RegressionLearner,
    /// Strategy for gene batching to use
    pub gene_batch_strategy: String,
    /// Optional gene batch size
    pub gene_batch_size: Option<usize>,
    /// Number of PCs to use for correlated gene batch
    pub n_pcs: usize,
    /// Cell subsampling threshold. If n ≥ n_subsample, n_subsample cells will
    /// be randomly selected prior to running randomised SVD for the correlated
    /// gene batch strategy
    pub n_subsample: usize,
}

impl Default for ScenicParams {
    /// Default implementations of the Scenic parameters
    ///
    /// ### Returns
    ///
    /// The defaults.
    fn default() -> Self {
        Self {
            min_counts: 50,
            min_cells: 0.03,
            regression_learner: RegressionLearner::RandomForest(RandomForestConfig::default()),
            gene_batch_strategy: "correlated".to_string(),
            gene_batch_size: None,
            n_pcs: 50,
            n_subsample: 100_000,
        }
    }
}

/// The keys a [ScenicParams] deserialises from: the flat R `params_scenic()`
/// list, the learner block of `learner_type` spliced in.
///
/// The learner keys are the union over the three learners; each learner reads
/// its own and ignores the rest. Missing keys take the defaults of
/// [ScenicParams] and of the learner's config. Unlike the R binding, an
/// unrecognised `learner_type` is an error rather than a random forest.
#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct ScenicParamsSpec {
    /// Min total counts of a gene
    pub min_counts: usize,
    /// Min proportion of cells expressing a gene
    pub min_cells: f32,
    /// `"randomforest"`, `"extratrees"` or `"grnboost2"`, see
    /// [parse_regression_learner]
    pub learner_type: String,
    /// Gene batch strategy, `"correlated"` or `"random"`
    pub gene_batch_strategy: String,
    /// Optional gene batch size
    pub gene_batch_size: Option<usize>,
    /// PCs for the correlated gene batch strategy
    pub n_pcs: usize,
    /// Cell subsampling threshold of the correlated strategy
    pub n_subsample: usize,
    /// Trees per ensemble (random forest, extra trees)
    pub n_trees: Option<usize>,
    /// Minimum samples per leaf (every learner)
    pub min_samples_leaf: Option<usize>,
    /// Features per split, 0 for the default (every learner)
    pub n_features_split: Option<usize>,
    /// Sample fraction per tree (random forest, boosting)
    pub subsample_rate: Option<f32>,
    /// Sample with replacement (random forest)
    pub bootstrap: Option<bool>,
    /// Maximum tree depth (every learner)
    pub max_depth: Option<usize>,
    /// Optional cell fraction per tree (random forest, extra trees)
    pub subsample_frac: Option<f32>,
    /// Random thresholds per feature (extra trees)
    pub n_thresholds: Option<usize>,
    /// Maximum boosting rounds (boosting)
    pub n_trees_max: Option<usize>,
    /// Shrinkage (boosting)
    pub learning_rate: Option<f32>,
    /// Early stopping window (boosting)
    pub early_stop_window: Option<usize>,
}

impl Default for ScenicParamsSpec {
    /// The default [`ScenicParamsSpec`].
    ///
    /// ### Returns
    ///
    /// The defaults.
    fn default() -> Self {
        let d = ScenicParams::default();
        Self {
            min_counts: d.min_counts,
            min_cells: d.min_cells,
            learner_type: "randomforest".to_string(),
            gene_batch_strategy: d.gene_batch_strategy,
            gene_batch_size: d.gene_batch_size,
            n_pcs: d.n_pcs,
            n_subsample: d.n_subsample,
            n_trees: None,
            min_samples_leaf: None,
            n_features_split: None,
            subsample_rate: None,
            bootstrap: None,
            max_depth: None,
            subsample_frac: None,
            n_thresholds: None,
            n_trees_max: None,
            learning_rate: None,
            early_stop_window: None,
        }
    }
}

impl TryFrom<ScenicParamsSpec> for ScenicParams {
    type Error = String;

    /// Build the learner `learner_type` names from its keys.
    ///
    /// ### Params
    ///
    /// * `spec` - The keys
    ///
    /// ### Returns
    ///
    /// The [ScenicParams], or an error naming an unrecognised learner.
    fn try_from(spec: ScenicParamsSpec) -> Result<Self, String> {
        let learner = parse_regression_learner(&spec.learner_type).ok_or_else(|| {
            format!(
                "learner_type must be 'randomforest', 'extratrees' or 'grnboost2', got '{}'",
                spec.learner_type
            )
        })?;
        let regression_learner = match learner {
            RegressionLearner::RandomForest(d) => {
                RegressionLearner::RandomForest(RandomForestConfig {
                    n_trees: spec.n_trees.unwrap_or(d.n_trees),
                    min_samples_leaf: spec.min_samples_leaf.unwrap_or(d.min_samples_leaf),
                    n_features_split: spec.n_features_split.unwrap_or(d.n_features_split),
                    subsample_rate: spec.subsample_rate.unwrap_or(d.subsample_rate),
                    bootstrap: spec.bootstrap.unwrap_or(d.bootstrap),
                    max_depth: spec.max_depth.or(d.max_depth),
                    subsample_frac: spec.subsample_frac.or(d.subsample_frac),
                })
            }
            RegressionLearner::ExtraTrees(d) => RegressionLearner::ExtraTrees(ExtraTreesConfig {
                n_trees: spec.n_trees.unwrap_or(d.n_trees),
                min_samples_leaf: spec.min_samples_leaf.unwrap_or(d.min_samples_leaf),
                n_features_split: spec.n_features_split.unwrap_or(d.n_features_split),
                n_thresholds: spec.n_thresholds.unwrap_or(d.n_thresholds),
                max_depth: spec.max_depth.or(d.max_depth),
                subsample_frac: spec.subsample_frac.or(d.subsample_frac),
            }),
            RegressionLearner::GradientBoosting(d) => {
                RegressionLearner::GradientBoosting(GradientBoostingConfig {
                    n_trees_max: spec.n_trees_max.unwrap_or(d.n_trees_max),
                    learning_rate: spec.learning_rate.unwrap_or(d.learning_rate),
                    max_depth: spec.max_depth.unwrap_or(d.max_depth),
                    min_samples_leaf: spec.min_samples_leaf.unwrap_or(d.min_samples_leaf),
                    early_stop_window: spec.early_stop_window.unwrap_or(d.early_stop_window),
                    subsample_rate: spec.subsample_rate.unwrap_or(d.subsample_rate),
                    n_features_split: spec.n_features_split.unwrap_or(d.n_features_split),
                })
            }
        };
        Ok(Self {
            min_counts: spec.min_counts,
            min_cells: spec.min_cells,
            regression_learner,
            gene_batch_strategy: spec.gene_batch_strategy,
            gene_batch_size: spec.gene_batch_size,
            n_pcs: spec.n_pcs,
            n_subsample: spec.n_subsample,
        })
    }
}

/////////////////////////
// Importance matrices //
/////////////////////////

/// Remove each TF's importance for itself and rescale its row to the old sum.
///
/// A batch of targets shares its trees, so a tree ensemble cannot leave one
/// target's own column out at fit. A gene's expression predicts itself, so its
/// score is dropped afterwards instead.
///
/// ### Params
///
/// * `importance` - `(n_genes, n_tfs)` importance matrix, changed in place.
/// * `gene_indices` - Gene of each row.
/// * `tf_columns` - Column of each TF gene.
pub fn drop_self_importance(
    importance: &mut Mat<f32>,
    gene_indices: &[usize],
    tf_columns: &FxHashMap<usize, usize>,
) {
    for (row, gene) in gene_indices.iter().enumerate() {
        let Some(&col) = tf_columns.get(gene) else {
            continue;
        };
        let own = importance[(row, col)];
        importance[(row, col)] = 0.0;
        let rest: f32 = (0..importance.ncols()).map(|c| importance[(row, c)]).sum();
        if own > 0.0 && rest > 0.0 {
            let scale = (own + rest) / rest;
            for c in 0..importance.ncols() {
                importance[(row, c)] *= scale;
            }
        }
    }
}

/// One retained TF to gene link: `(gene row, TF column, importance)`.
pub type ImportanceLink = (usize, usize, f64);

/// The `k` strongest links per row or per column of an importance matrix
///
/// Rows are target genes, columns TFs. Per row (`by_gene`) it keeps each
/// gene's `k` strongest regulators; per column each TF's `k` strongest
/// targets. Values below `min_value` never qualify. Within a row or column the
/// order is that of a partial selection, not sorted.
///
/// ### Params
///
/// * `matrix` - Genes x TFs importances
/// * `k` - Links to keep per row or column
/// * `by_gene` - `true` for per gene (row), `false` for per TF (column)
/// * `min_value` - Optional floor on the importance
///
/// ### Returns
///
/// The retained links, row or column by row or column.
pub fn top_k_links(
    matrix: MatRef<f64>,
    k: usize,
    by_gene: bool,
    min_value: Option<f64>,
) -> Vec<ImportanceLink> {
    let (outer, inner) = if by_gene {
        (matrix.nrows(), matrix.ncols())
    } else {
        (matrix.ncols(), matrix.nrows())
    };
    let at = |o: usize, i: usize| -> (usize, usize) { if by_gene { (o, i) } else { (i, o) } };
    let k = k.min(inner);

    (0..outer)
        .flat_map(|o| {
            let value = |i: usize| {
                let (r, c) = at(o, i);
                matrix[(r, c)]
            };
            let mut idx: Vec<usize> = (0..inner)
                .filter(|&i| min_value.is_none_or(|m| value(i) >= m))
                .collect();
            let take = k.min(idx.len());
            if take > 0 {
                idx.select_nth_unstable_by(take - 1, |&a, &b| {
                    value(b)
                        .partial_cmp(&value(a))
                        .unwrap_or(CmpOrdering::Equal)
                });
            }
            idx.truncate(take);
            idx.into_iter()
                .map(|i| {
                    let (r, c) = at(o, i);
                    (r, c, matrix[(r, c)])
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Links above a per-gene threshold of `mean + n_sd * sd`
///
/// For each target gene (row) the threshold is the mean plus `n_sd`
/// population standard deviations of its importances over all TFs; every TF
/// at or above it, and at or above `min_value` if given, is kept.
///
/// ### Params
///
/// * `matrix` - Genes x TFs importances
/// * `n_sd` - Standard deviations above the mean
/// * `min_value` - Optional floor on the importance
///
/// ### Returns
///
/// The retained links, gene by gene, TFs in column order.
pub fn importance_threshold_links(
    matrix: MatRef<f64>,
    n_sd: f64,
    min_value: Option<f64>,
) -> Vec<ImportanceLink> {
    let ncol = matrix.ncols();
    (0..matrix.nrows())
        .flat_map(|i| {
            let (sum, sum_sq) = (0..ncol).fold((0.0, 0.0), |(s, sq), j| {
                let v = matrix[(i, j)];
                (s + v, sq + v * v)
            });
            let mean = sum / ncol as f64;
            let sd = (sum_sq / ncol as f64 - mean * mean).max(0.0).sqrt();
            let threshold = mean + n_sd * sd;
            (0..ncol)
                .filter(move |&j| {
                    let v = matrix[(i, j)];
                    v >= threshold && min_value.is_none_or(|m| v >= m)
                })
                .map(move |j| (i, j, matrix[(i, j)]))
        })
        .collect()
}

//////////
// Main //
//////////

/// Shared setup produced by [`scenic_common_setup`]: the artefacts every
/// top-level SCENIC entry point needs before dispatching on the regression
/// learner.
///
/// ### Fields
///
/// * `reader` - Borrowed reader over the sparse expression store.
/// * `cell_set` - Active cell IDs, deduplicated and preserved in input order.
/// * `tf_data` - Quantised TF feature store (`u8` columns, column-major).
/// * `n_cells` - Number of active cells.
/// * `n_tfs` - Number of TFs (features).
/// * `tf_columns` - Column of each TF gene in `tf_data`.
/// * `start_total` - Wall-clock timer started at the top of the call.
pub struct ScenicSetup<'a, S: SingleCellReading> {
    /// Open reader over the sparse expression file.
    pub reader: &'a S,
    /// Active cell IDs, deduplicated and preserved in input order.
    pub cell_set: IndexSet<u32>,
    /// Quantised TF feature store (`u8` columns, column-major).
    pub tf_data: QuantisedStore,
    /// Number of active cells.
    pub n_cells: usize,
    /// Number of TFs (features).
    pub n_tfs: usize,
    /// Column of each TF gene in `tf_data`, so a target can leave itself out.
    pub tf_columns: FxHashMap<usize, usize>,
    /// Wall-clock timer started at the top of the call.
    pub start_total: Instant,
}

/// Perform the prelude shared by every top-level SCENIC entry point: open the
/// reader, build the cell set, read + filter + quantise the TF columns, and
/// print a timing line.
///
/// ### Params
///
/// * `reader` - Reader over the sparse gene expression store.
/// * `cell_indices` - Indices of the active cells.
/// * `tf_indices` - Transcription-factor gene indices, without duplicates.
/// * `scenic_params` - The SCENIC parameters.
/// * `verbose` - `0` -> silent, `1` -> normal, `2` -> detailed.
///
/// ### Returns
///
/// A populated [`ScenicSetup`], or [`ScErrors::ScenicTooFewCells`] when no
/// tree could split.
pub fn scenic_common_setup<'a, S: SingleCellReading>(
    reader: &'a S,
    cell_indices: &[usize],
    tf_indices: &[usize],
    scenic_params: &ScenicParams,
    verbose: usize,
) -> Result<ScenicSetup<'a, S>, ScErrors> {
    let verbosity = parse_verbosity_level(verbose);

    let start_total = Instant::now();
    let cell_set: IndexSet<u32> = cell_indices.iter().map(|&x| x as u32).collect();
    let n_cells = cell_set.len();

    let min_samples_leaf = scenic_params.regression_learner.min_samples_leaf();
    if n_cells < 2 * min_samples_leaf {
        return Err(ScErrors::ScenicTooFewCells {
            n_cells,
            min_samples_leaf,
        });
    }

    let start_reading = Instant::now();

    let tf_csc: CompressedSparseData2<u16, f32> =
        reader.read_genes_sparse(tf_indices, Some(&cell_set), &DataLayerReturn::Norm)?;
    let tf_data = QuantisedStore::from_csc(&tf_csc, n_cells)?;
    drop(tf_csc);

    let n_tfs = tf_data.n_features;

    if verbosity.normal_verbosity() {
        println!(
            "Loaded, filtered and quantised TF data (n: {}) in: {:.2?}",
            n_tfs.separate_with_underscores(),
            start_reading.elapsed()
        );
    }

    Ok(ScenicSetup {
        reader,
        cell_set,
        tf_data,
        n_cells,
        n_tfs,
        tf_columns: tf_indices
            .iter()
            .enumerate()
            .map(|(j, &g)| (g, j))
            .collect(),
        start_total,
    })
}

/// Filter genes by minimum total counts and minimum expressed-cell fraction
///
/// ### Params
///
/// * `reader` - Reader over the sparse gene expression store.
/// * `cell_indices` - Indices of the cells to restrict to.
/// * `scenic_params` - Reference to the SCENIC parameters indicating minimum
///   couts per gene and minimum proportions of cells expressing a gene to
///   be included.
/// * `verbose` - If `0` -> silent or `1` for normal verbosity, `2` for detailed
///   verbosity.
///
/// ### Returns
///
/// Indices of genes passing both filters, in their original order.
pub fn scenic_gene_filter<S: SingleCellReading>(
    reader: &S,
    cell_indices: &[usize],
    scenic_params: &ScenicParams,
    verbose: usize,
) -> Result<Vec<usize>, ScErrors> {
    let verbosity = parse_verbosity_level(verbose);

    let total_genes = reader.dims().total_genes;
    let all_gene_indices: Vec<usize> = (0..total_genes).collect();
    let cell_set: IndexSet<u32> = cell_indices.iter().map(|&x| x as u32).collect();
    let n_cells = cell_indices.len();

    let mut passing = Vec::new();

    for (iter, chunk) in all_gene_indices.chunks(SCENIC_GENE_CHUNK_SIZE).enumerate() {
        let mut gene_chunks = reader.read_gene_parallel(chunk)?;
        gene_chunks.par_iter_mut().for_each(|c| {
            c.filter_selected_cells(&cell_set);
        });

        for gene in &gene_chunks {
            let total_counts: u32 = gene.data_raw.iter().sum();
            let expressed_fraction = gene.nnz as f32 / n_cells as f32;

            if total_counts >= scenic_params.min_counts as u32
                && expressed_fraction >= scenic_params.min_cells
            {
                passing.push(gene.original_index);
            }
        }
        if verbosity.normal_verbosity() {
            println!(
                "Processed chunk {} out of {} for SCENIC inclusion criteria.",
                iter + 1,
                total_genes.div_ceil(SCENIC_GENE_CHUNK_SIZE)
            );
        }
    }

    Ok(passing)
}

/// Run SCENIC GRN inference and return a TF-by-gene importance matrix.
///
/// ### Params
///
/// * `reader` - Reader over the sparse gene expression store.
/// * `cell_indices` - Indices of cells to use.
/// * `gene_indices` - Target gene indices.
/// * `tf_indices` - Transcription factor gene indices (predictors), no
///   duplicates.
/// * `scenic_params` - Reference to the SCENIC parameters.
/// * `seed` - Base random seed for reproducibility.
/// * `verbose` - If `0` -> silent or `1` for normal verbosity, `2` for detailed
///   verbosity.
///
/// ### Returns
///
/// A `Mat<f32>` of shape `(n_genes, n_tfs)` where entry `[i, j]` is the
/// normalised importance of TF `j` for target gene `i`.
///
/// ### Implementation details
///
/// TF expression data is loaded once, filtered and quantised into a
/// `QuantisedStore`. Target genes are read in I/O chunks of
/// `SCENIC_GENE_CHUNK_SIZE`, filtered and converted to sparse columns,
/// then collected into a single flat buffer. This buffer is sliced into
/// multi-output batches of `n_multi_output` targets each. All batches are
/// fitted in a single `par_iter` pass, giving rayon full work-stealing
/// flexibility across all batches rather than being constrained to the ~16
/// batches within a single I/O chunk.
///
/// Memory note: all target gene sparse columns are held simultaneously. At
/// 100k cells and 10% sparsity this is roughly 60KB per gene (~1.2GB for
/// 20k genes). For datasets where this is prohibitive, a wave-based
/// approach processing a few thousand genes at a time can be substituted.
pub fn run_scenic_grn<S: SingleCellReading>(
    reader: &S,
    cell_indices: &[usize],
    gene_indices: &[usize],
    tf_indices: &[usize],
    scenic_params: &ScenicParams,
    seed: usize,
    verbose: usize,
) -> Result<Mat<f32>, ScErrors> {
    let setup = scenic_common_setup(reader, cell_indices, tf_indices, scenic_params, verbose)?;
    let n_genes = gene_indices.len();

    match &scenic_params.regression_learner {
        RegressionLearner::GradientBoosting(gbm_config) => run_scenic_gbm(
            setup.reader,
            &setup.cell_set,
            gene_indices,
            &setup.tf_data,
            setup.n_cells,
            setup.n_tfs,
            &setup.tf_columns,
            n_genes,
            gbm_config,
            seed,
            verbose,
            setup.start_total,
        ),
        _ => {
            let mut importance = run_scenic_multi_output(
                setup.reader,
                &setup.cell_set,
                cell_indices,
                gene_indices,
                &setup.tf_data,
                setup.n_cells,
                setup.n_tfs,
                n_genes,
                scenic_params,
                seed,
                verbose,
                setup.start_total,
            )?;
            drop_self_importance(&mut importance, gene_indices, &setup.tf_columns);
            Ok(importance)
        }
    }
}

/// Run SCENIC GRN inference in streaming mode, processing target genes in
/// waves to bound memory usage.
///
/// ### Params
///
/// * `reader` - Reader over the sparse gene expression store.
/// * `cell_indices` - Indices of cells to use.
/// * `gene_indices` - Target gene indices.
/// * `tf_indices` - Transcription factor gene indices (predictors), no
///   duplicates.
/// * `scenic_params` - Reference to the SCENIC parameters.
/// * `seed` - Base random seed for reproducibility.
/// * `verbose` - If `0` -> silent or `1` for normal verbosity, `2` for detailed
///   verbosity.
///
/// ### Returns
///
/// A `Mat<f32>` of shape `(n_genes, n_tfs)` where entry `[i, j]` is the
/// normalised importance of TF `j` for target gene `i`.
///
/// ### Implementation details
///
/// Unlike `run_scenic_grn` which loads all target gene data upfront, this
/// version reads target genes one I/O chunk at a time
/// (`SCENIC_GENE_CHUNK_SIZE`), slices each chunk into multi-output batches,
/// fits all batches within the chunk in parallel, stores the results, then
/// drops the chunk data before reading the next. Peak memory for target gene
/// data is bounded to one chunk (~1024 genes) rather than all targets.
///
/// There is a minor parallelism penalty at chunk boundaries: the last wave
/// of batches in a chunk may not fully saturate all cores. For most
/// configurations (1024 genes / 64 per batch = 16 batches) this is
/// acceptable. Use `run_scenic_grn` when memory permits for maximum
/// throughput.
pub fn run_scenic_grn_streaming<S: SingleCellReading>(
    reader: &S,
    cell_indices: &[usize],
    gene_indices: &[usize],
    tf_indices: &[usize],
    scenic_params: &ScenicParams,
    seed: usize,
    verbose: usize,
) -> Result<Mat<f32>, ScErrors> {
    let setup = scenic_common_setup(reader, cell_indices, tf_indices, scenic_params, verbose)?;
    let n_genes = gene_indices.len();

    match &scenic_params.regression_learner {
        RegressionLearner::GradientBoosting(gbm_config) => run_scenic_gbm_streaming(
            setup.reader,
            &setup.cell_set,
            gene_indices,
            &setup.tf_data,
            setup.n_cells,
            setup.n_tfs,
            &setup.tf_columns,
            n_genes,
            gbm_config,
            seed,
            verbose,
            setup.start_total,
        ),
        _ => {
            let mut importance = run_scenic_multi_output_streaming(
                setup.reader,
                &setup.cell_set,
                cell_indices,
                gene_indices,
                &setup.tf_data,
                setup.n_cells,
                setup.n_tfs,
                n_genes,
                scenic_params,
                seed,
                verbose,
                setup.start_total,
            )?;
            drop_self_importance(&mut importance, gene_indices, &setup.tf_columns);
            Ok(importance)
        }
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use bixverse_sc_data::store::in_memory::{InMemoryCounts, NormLayer};

    /// Variance is recovered from the running sum and sum of squares, with no second pass.
    #[test]
    fn node_variance_basic() {
        // values: 1, 2, 3 -> mean=2, var=2/3
        let (sum, sum_sq) = (6.0f32, 14.0f32);
        let v = node_variance(sum, sum_sq, 3);
        assert!((v - 2.0 / 3.0).abs() < 1e-6, "got {v}");
    }

    /// A constant node gives exactly zero, not a small floating point residue.
    #[test]
    fn node_variance_uniform() {
        // values: 3, 3, 3 -> var=0
        let (sum, sum_sq) = (9.0f32, 27.0f32);
        let v = node_variance(sum, sum_sq, 3);
        assert_eq!(v, 0.0);
    }

    /// The CSR-style offsets slice out each cell's target entries, empty cells included.
    #[test]
    fn sparse_y_batch_construction() {
        // Simulate SparseAxis with just indices and values
        // We can't construct SparseAxis directly here, so test via
        // SparseYBatch manually
        let offsets = vec![0u32, 1, 2, 4, 4];
        let target_indices = vec![0u8, 1, 0, 1];
        let values = vec![1.0f32, 2.0, 3.0, 4.0];

        let sy = SparseYBatch {
            offsets,
            target_indices,
            values,
        };

        // cell 0: target 0 = 1.0
        let (ti, tv) = sy.cell_entries(0);
        assert_eq!(ti, &[0]);
        assert_eq!(tv, &[1.0]);

        // cell 1: target 1 = 2.0
        let (ti, tv) = sy.cell_entries(1);
        assert_eq!(ti, &[1]);
        assert_eq!(tv, &[2.0]);

        // cell 2: both targets
        let (ti, tv) = sy.cell_entries(2);
        assert_eq!(ti, &[0, 1]);
        assert_eq!(tv, &[3.0, 4.0]);

        // cell 3: empty
        let (ti, tv) = sy.cell_entries(3);
        assert!(ti.is_empty());
        assert!(tv.is_empty());
    }

    // ---- split search ----

    /// A node with sparse targets that follow the first of three features.
    ///
    /// ### Params
    ///
    /// * `n` - Number of cells.
    /// * `n_targets` - Number of targets.
    ///
    /// ### Returns
    ///
    /// The three quantised features, the sparse targets and the same targets
    /// dense.
    fn split_fixture(n: usize, n_targets: usize) -> (QuantisedStore, SparseYBatch, Vec<Vec<f32>>) {
        let mut rng = SmallRng::seed_from_u64(9);
        let x: Vec<u8> = (0..3 * n)
            .map(|_| {
                if rng.random::<f32>() < 0.6 {
                    0
                } else {
                    rng.random_range(1..40)
                }
            })
            .collect();
        let y: Vec<Vec<f32>> = (0..n_targets)
            .map(|k| {
                (0..n)
                    .map(|c| {
                        if rng.random::<f32>() < 0.5 {
                            0.0
                        } else {
                            x[c] as f32 * (k + 1) as f32 * 0.02 + rng.random::<f32>()
                        }
                    })
                    .collect()
            })
            .collect();
        let axes: Vec<SparseAxis<u32, f32>> = y
            .iter()
            .map(|col| {
                let idx: Vec<usize> = (0..n).filter(|&c| col[c] != 0.0).collect();
                let val = idx.iter().map(|&c| col[c]).collect();
                SparseAxis::new_csc(idx, Vec::new(), Some(val), n)
            })
            .collect();
        let sparse_y = SparseYBatch::from_targets(&axes, n).unwrap();
        (QuantisedStore::from_raw(x, n, 3), sparse_y, y)
    }

    /// Variance reduction of a split from its definition, in `f64`; `None` when
    /// a child is too small.
    ///
    /// ### Params
    ///
    /// * `y` - Dense target over all cells.
    /// * `col` - Bins of one feature over all cells.
    /// * `samples` - Cells of the node.
    /// * `threshold` - Largest bin that goes left.
    /// * `min_leaf` - Smallest child allowed.
    ///
    /// ### Returns
    ///
    /// The variance reduction.
    fn naive_reduction(
        y: &[f32],
        col: &[u8],
        samples: &[u32],
        threshold: u8,
        min_leaf: usize,
    ) -> Option<f64> {
        let var = |v: &[f64]| {
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            v.iter().map(|x| (x - mean).powi(2)).sum::<f64>()
        };
        let (l, r): (Vec<u32>, Vec<u32>) =
            samples.iter().partition(|&&s| col[s as usize] <= threshold);
        if l.len() < min_leaf || r.len() < min_leaf {
            return None;
        }
        let get = |v: &[u32]| -> Vec<f64> { v.iter().map(|&s| y[s as usize] as f64).collect() };
        Some((var(&get(samples)) - var(&get(&l)) - var(&get(&r))) / samples.len() as f64)
    }

    /// Both multi-output searches agree with the variance reduction computed
    /// from its definition, summed over targets.
    #[test]
    fn multi_split_matches_brute_force() {
        let (n, n_targets, min_leaf) = (400, 7, 20);
        let (x, sparse_y, y) = split_fixture(n, n_targets);
        let samples: Vec<u32> = (0..n as u32).filter(|s| s % 3 != 0).collect();
        let naive = |f: usize, t: u8| -> Option<f64> {
            y.iter()
                .map(|col| naive_reduction(col, x.get_col(f), &samples, t, min_leaf))
                .sum()
        };
        let none = || MultiSplit {
            score: 0.0,
            feature: usize::MAX,
            threshold: 0,
            n_side: 0,
        };
        let mut scratch = MultiScratch::new(3, n);
        scratch.set_means(&sparse_y, &samples);

        for f in 0..3 {
            let range = scratch.gather_bins(x.get_col(f), &samples);
            let mut best = none();
            scratch.score_all_thresholds(&sparse_y, &samples, f, range, min_leaf, &mut best);
            let want = (0..255).filter_map(|t| naive(f, t)).fold(0.0, f64::max);
            assert!(
                (best.score as f64 - want).abs() < 1e-4 * want,
                "feature {f}"
            );
            let at = naive(f, best.threshold).unwrap();
            assert!((at - want).abs() < 1e-9, "feature {f}: threshold");
            assert!(scratch.counts.iter().all(|&c| c == 0));
            assert!(scratch.hist.iter().flatten().all(|&v| v == 0.0));

            for t in range.0..range.1 {
                let mut drawn = none();
                scratch.score_threshold(&sparse_y, &samples, f, t, min_leaf, &mut drawn);
                match naive(f, t) {
                    Some(want) => assert!((drawn.score as f64 - want).abs() < 1e-5, "bin {t}"),
                    None => assert_eq!(drawn.feature, usize::MAX),
                }
            }
        }
    }

    /// The GBM search agrees with the definition whether it scans the feature's
    /// non-zero cells or the node's samples.
    #[test]
    fn gbm_split_matches_brute_force() {
        let (n, min_leaf) = (600, 20);
        let (x, _, y) = split_fixture(n, 1);
        for step in [1, 4] {
            let samples: Vec<u32> = (0..n as u32).step_by(step).collect();
            let mut bufs = GbmBuffers::new(3, n);
            bufs.residuals = samples.iter().map(|&s| y[0][s as usize]).collect();
            for (&s, &r) in samples.iter().zip(&bufs.residuals) {
                bufs.in_node[s as usize] = BinStat { sum: r, n: 1 };
            }
            let mean = bufs.residuals.iter().sum::<f32>() / samples.len() as f32;
            for f in 0..3 {
                assert_eq!(x.non_zero(f).0.len() <= samples.len(), step == 1);
                let mut best = GbmSplit {
                    score: 0.0,
                    feature: usize::MAX,
                    threshold: 0,
                    sum_right: 0.0,
                };
                bufs.fill_histogram(&x, f, &samples);
                bufs.score_thresholds(f, samples.len() as u32, mean, min_leaf, &mut best);
                let naive =
                    |t| naive_reduction(&y[0], x.get_col(f), &samples, t, min_leaf as usize);
                let want = (0..255).filter_map(naive).fold(0.0, f64::max);
                assert!(
                    (best.score as f64 - want).abs() < 1e-3 * want + 1e-7,
                    "feature {f}, step {step}: {} vs {want}",
                    best.score
                );
            }
        }
    }

    /// Batching returns every gene exactly once and does not hand back the input order.
    #[test]
    fn batch_genes_random_is_permutation() {
        let genes: Vec<usize> = (0..100).collect();
        let shuffled = batch_genes_random(&genes, 42);
        assert_eq!(shuffled.len(), genes.len());

        let mut sorted = shuffled.clone();
        sorted.sort();
        assert_eq!(sorted, genes);

        // Should actually shuffle (not identity)
        assert_ne!(shuffled, genes);
    }

    /// The same seed gives the same gene order, so a run can be reproduced.
    #[test]
    fn batch_genes_random_deterministic() {
        let genes: Vec<usize> = (0..100).collect();
        let a = batch_genes_random(&genes, 42);
        let b = batch_genes_random(&genes, 42);
        assert_eq!(a, b);
    }

    /// Asking for more cells than exist returns all of them rather than padding or resampling.
    #[test]
    fn subsample_cells_all_when_small() {
        let cells: Vec<usize> = (0..50).collect();
        let sub = subsample_cells(&cells, 100, 0);
        assert_eq!(sub.len(), 50);
        // Should contain all original indices
        let mut sorted = sub.clone();
        sorted.sort();
        assert_eq!(sorted, cells);
    }

    /// Subsampling yields the requested count with no duplicates and no out-of-range indices.
    #[test]
    fn subsample_cells_correct_count() {
        let cells: Vec<usize> = (0..1000).collect();
        let sub = subsample_cells(&cells, 100, 42);
        assert_eq!(sub.len(), 100);
        // All elements should be valid cell indices
        for &c in &sub {
            assert!(c < 1000);
        }
        // No duplicates (Fisher-Yates guarantees this)
        let mut sorted = sub.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), 100);
    }

    /// The leaf prediction is shrunk by the learning rate, applied to every cell, and scored out of bag.
    #[test]
    fn apply_leaf_updates_residuals() {
        let mut residuals = vec![10.0, 20.0, 30.0, 40.0];
        let train: Vec<u32> = vec![0, 1];
        let oob: Vec<u32> = vec![2, 3];
        // y_sum = 10 + 20 = 30, n_train = 2, pred = 15
        // lr_pred = 0.1 * 15 = 1.5
        let mut improvement = 0.0f32;

        apply_regression_leaf(&mut residuals, &train, &oob, 30.0, 2, 0.1, &mut improvement);

        // All residuals reduced by lr * pred = 1.5
        assert!((residuals[0] - 8.5).abs() < 1e-6);
        assert!((residuals[1] - 18.5).abs() < 1e-6);
        assert!((residuals[2] - 28.5).abs() < 1e-6);
        assert!((residuals[3] - 38.5).abs() < 1e-6);

        // OOB improvement for cell 2: 2*1.5*30 - 1.5^2 = 90 - 2.25 = 87.75
        // OOB improvement for cell 3: 2*1.5*40 - 1.5^2 = 120 - 2.25 = 117.75
        // Total = 205.5
        assert!((improvement - 205.5).abs() < 1e-4, "got {}", improvement);
    }

    // ---- fit_grnboost2_sparse (integration) ----

    /// The TF that actually drives the target takes the top importance, and importances sum to one.
    #[test]
    fn fit_grnboost2_strong_signal() {
        // 200 cells, 3 features (TFs). Target = 2.0 * TF0 + noise.
        // TF0 should dominate importance.
        let n_cells = 200;
        let n_features = 3;
        let mut rng = SmallRng::seed_from_u64(123);

        // Build quantised feature store directly
        let mut data = vec![0u8; n_features * n_cells];
        for f in 0..n_features {
            for c in 0..n_cells {
                data[f * n_cells + c] = rng.random_range(0..=255u8);
            }
        }
        let store = QuantisedStore::from_raw(data, n_cells, n_features);

        // Target: 2 * (TF0 quantised value) + small noise
        // Build as a sparse axis
        let tf0_col = store.get_col(0);
        let mut target_indices: Vec<usize> = Vec::new();
        let mut target_values: Vec<f32> = Vec::new();
        for c in 0..n_cells {
            let val = 2.0 * tf0_col[c] as f32 + rng.random_range(-5.0..5.0f32);
            if val.abs() > 0.01 {
                target_indices.push(c);
                target_values.push(val);
            }
        }

        let target = SparseAxis {
            indices: target_indices.to_vec(),
            data: Vec::new(),
            data_2: Some(target_values),
            cs_type: CompressedSparseFormat::Csc,
            len: n_cells,
        };

        let config = GradientBoostingConfig {
            n_trees_max: 200,
            learning_rate: 0.05,
            max_depth: 3,
            min_samples_leaf: 5,
            early_stop_window: 20,
            subsample_rate: 0.9,
            n_features_split: 0,
        };

        let imp = fit_grnboost2_sparse(&target, &store, n_cells, &config, 42).unwrap();

        assert_eq!(imp.len(), n_features);
        // TF0 should have the highest importance
        assert!(
            imp[0] > imp[1] && imp[0] > imp[2],
            "TF0 importance ({}) should dominate: {:?}",
            imp[0],
            imp
        );
        // Normalised to sum to 1
        let sum: f32 = imp.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "sum={}", sum);
    }

    /// An all-zero target has no variance to explain, so no TF picks up spurious importance.
    #[test]
    fn fit_grnboost2_constant_target_has_no_importance() {
        let n_cells = 100;
        let n_features = 2;
        let mut rng = SmallRng::seed_from_u64(99);

        let mut data = vec![0u8; n_features * n_cells];
        for i in 0..data.len() {
            data[i] = rng.random_range(0..=255u8);
        }
        let store = QuantisedStore::from_raw(data, n_cells, n_features);

        // Empty target (all zeros)
        let target = SparseAxis {
            indices: Vec::new(),
            data: Vec::new(),
            data_2: Some(Vec::new()),
            cs_type: CompressedSparseFormat::Csc,
            len: n_cells,
        };

        let config = GradientBoostingConfig {
            n_trees_max: 500,
            learning_rate: 0.01,
            max_depth: 3,
            min_samples_leaf: 5,
            early_stop_window: 10,
            subsample_rate: 0.9,
            n_features_split: 0,
        };

        let imp = fit_grnboost2_sparse(&target, &store, n_cells, &config, 0).unwrap();

        let total: f32 = imp.iter().sum();
        assert!(
            total < 1e-6,
            "expected near-zero importance for zero target, got {}",
            total
        );
    }

    /// The whole boosting loop, subsampling included, is reproducible from the seed alone.
    #[test]
    fn fit_grnboost2_deterministic() {
        let n_cells = 100;
        let n_features = 2;
        let mut rng = SmallRng::seed_from_u64(7);
        let mut data = vec![0u8; n_features * n_cells];
        for i in 0..data.len() {
            data[i] = rng.random_range(0..=255u8);
        }
        let store = QuantisedStore::from_raw(data, n_cells, n_features);
        let mut t_idx: Vec<u32> = Vec::new();
        let mut t_val: Vec<f32> = Vec::new();
        let col = store.get_col(0);
        for c in 0..n_cells {
            let v = col[c] as f32;
            if v > 0.0 {
                t_idx.push(c as u32);
                t_val.push(v);
            }
        }
        let target = SparseAxis {
            indices: t_idx.iter().map(|&i| i as usize).collect(),
            data: Vec::new(),
            data_2: Some(t_val),
            cs_type: CompressedSparseFormat::Csc,
            len: n_cells,
        };
        // the default leaf size would leave no cell out of the subsample here
        let config = GradientBoostingConfig {
            min_samples_leaf: 5,
            ..GradientBoostingConfig::default()
        };
        let a = fit_grnboost2_sparse(&target, &store, n_cells, &config, 42).unwrap();
        let b = fit_grnboost2_sparse(&target, &store, n_cells, &config, 42).unwrap();
        assert_eq!(a, b, "same seed should produce identical results");
    }

    // ---- a TF never predicts itself ----

    /// Genes 0..3 are TFs, listed out of order so that column and gene id
    /// differ. Gene 1 and gene 3 follow gene 0, gene 4 follows gene 2.
    const SELF_TFS: [usize; 3] = [2, 0, 1];

    /// TF importances for `genes`, run through the public entry points.
    ///
    /// ### Params
    ///
    /// * `n_cells` - Number of cells.
    /// * `learner` - Regression learner.
    /// * `streaming` - Whether to use the streaming driver.
    /// * `genes` - Target genes, one row each.
    /// * `tfs` - TF genes, one column each.
    ///
    /// ### Returns
    ///
    /// The `genes x tfs` importances.
    fn run_self_fixture(
        n_cells: usize,
        learner: RegressionLearner,
        streaming: bool,
        genes: &[usize],
        tfs: &[usize],
    ) -> Mat<f32> {
        let mut rng = SmallRng::seed_from_u64(1);
        let (mut counts, mut indices, mut indptr) = (Vec::<u32>::new(), Vec::new(), vec![0]);
        for _ in 0..n_cells {
            let a = rng.random_range(0..20u32);
            let b = rng.random_range(0..20u32);
            let noisy_a = a + rng.random_range(0..4u32);
            let row = [a, noisy_a, b, a + rng.random_range(0..4u32), b + 1];
            for (g, &v) in row.iter().enumerate() {
                if v > 0 {
                    counts.push(v);
                    indices.push(g as u32);
                }
            }
            indptr.push(counts.len());
        }
        let norm: Vec<f32> = counts.iter().map(|&v| (v as f32).ln_1p()).collect();
        let matrix = InMemoryCounts::new(
            &counts,
            &indices,
            indptr,
            true,
            (n_cells, 5),
            NormLayer::Stored(&norm),
            None,
        )
        .unwrap();
        let params = ScenicParams {
            regression_learner: learner,
            gene_batch_strategy: "random".to_string(),
            ..ScenicParams::default()
        };
        let cells: Vec<usize> = (0..n_cells).collect();
        let run = if streaming {
            run_scenic_grn_streaming
        } else {
            run_scenic_grn
        };
        run(&matrix.genes(), &cells, genes, tfs, &params, 42, 0).unwrap()
    }

    /// Importance of a TF on itself is zero and the real driver comes first.
    ///
    /// ### Params
    ///
    /// * `imp` - Importances of all five genes against [SELF_TFS].
    /// * `label` - Case named in a failure.
    fn assert_no_self_prediction(imp: &Mat<f32>, label: &str) {
        for (col, &tf) in SELF_TFS.iter().enumerate() {
            assert_eq!(imp[(tf, col)], 0.0, "{label}: TF {tf} predicts itself");
        }
        assert!(
            imp[(1, 1)] > imp[(1, 0)],
            "{label}: driver of gene 1 is not on top"
        );
        assert!(imp[(3, 1)] > 0.0, "{label}: non-TF target lost its driver");
    }

    /// GRNBoost2 leaves the target out at fit, so a TF's row must match the row
    /// of a run without that TF.
    ///
    /// ### Params
    ///
    /// * `n_cells` - Number of cells.
    /// * `learner` - Regression learner.
    /// * `streaming` - Whether to use the streaming driver.
    fn assert_as_if_absent(n_cells: usize, learner: &RegressionLearner, streaming: bool) {
        for &tf in &SELF_TFS {
            let rest: Vec<usize> = SELF_TFS.iter().copied().filter(|&g| g != tf).collect();
            let run =
                |tfs: &[usize]| run_self_fixture(n_cells, learner.clone(), streaming, &[tf], tfs);
            let (with, without) = (run(&SELF_TFS), run(&rest));
            let kept: Vec<f32> = (0..SELF_TFS.len())
                .filter(|&c| SELF_TFS[c] != tf)
                .map(|c| with[(0, c)])
                .collect();
            let expected: Vec<f32> = (0..rest.len()).map(|c| without[(0, c)]).collect();
            assert_eq!(
                kept, expected,
                "TF {tf} still sees itself, streaming={streaming}"
            );
        }
    }

    /// Without its own score, a TF row still sums to one.
    ///
    /// ### Params
    ///
    /// * `imp` - Importances with one column per TF of [SELF_TFS].
    /// * `label` - Case named in a failure.
    fn assert_rows_sum_to_one(imp: &Mat<f32>, label: &str) {
        for &tf in &SELF_TFS {
            let sum: f32 = (0..SELF_TFS.len()).map(|c| imp[(tf, c)]).sum();
            assert!(
                (sum - 1.0).abs() < 1e-4,
                "{label}: TF {tf} row sums to {sum}"
            );
        }
    }

    /// No learner reports a TF as its own regulator; GRNBoost2 never sees it.
    #[test]
    fn tf_target_never_predicts_itself() {
        let learners = [
            RegressionLearner::RandomForest(RandomForestConfig {
                n_trees: 50,
                n_features_split: 3,
                ..Default::default()
            }),
            RegressionLearner::ExtraTrees(ExtraTreesConfig {
                n_trees: 50,
                n_features_split: 3,
                ..Default::default()
            }),
            RegressionLearner::GradientBoosting(GradientBoostingConfig {
                n_trees_max: 50,
                n_features_split: 3,
                ..Default::default()
            }),
        ];
        for learner in learners {
            for streaming in [false, true] {
                let genes = [0, 1, 2, 3, 4];
                let imp = run_self_fixture(500, learner.clone(), streaming, &genes, &SELF_TFS);
                let label = format!("{learner:?} streaming={streaming}");
                assert_no_self_prediction(&imp, &label);
                assert_rows_sum_to_one(&imp, &label);
                if matches!(learner, RegressionLearner::GradientBoosting(_)) {
                    assert_as_if_absent(500, &learner, streaming);
                }
            }
        }
    }

    /// Rows follow `gene_indices`, and a row with nothing else stays at zero.
    #[test]
    fn drop_self_importance_follows_row_order() {
        let rows = [[0.75f32, 0.25], [0.5, 0.5], [0.0, 1.0]];
        let mut imp = Mat::from_fn(3, 2, |i, j| rows[i][j]);
        let tf_columns: FxHashMap<usize, usize> = [(7, 0), (9, 1)].into_iter().collect();
        // gene 7 is the TF in column 0, gene 3 is no TF, gene 9 is the TF in
        // column 1
        drop_self_importance(&mut imp, &[7, 3, 9], &tf_columns);
        let got: Vec<[f32; 2]> = (0..3).map(|i| [imp[(i, 0)], imp[(i, 1)]]).collect();
        assert_eq!(got, [[0.0, 1.0], [0.5, 0.5], [0.0, 0.0]]);
    }

    // ---- too few cells ----

    /// Below `2 * min_samples_leaf` cells every learner errors, on both
    /// drivers.
    #[test]
    fn too_few_cells_is_an_error() {
        let (counts, indices) = (vec![1u32; 60 * 2], [0u32, 1].repeat(60));
        let matrix = InMemoryCounts::new(
            &counts,
            &indices,
            (0..=60).map(|c| 2 * c).collect(),
            true,
            (60, 2),
            NormLayer::Derived { target_size: 1e4 },
            None,
        )
        .unwrap();
        let cells: Vec<usize> = (0..60).collect();
        for learner in ["randomforest", "extratrees", "grnboost2"] {
            let params = ScenicParams {
                regression_learner: parse_regression_learner(learner).unwrap(),
                ..Default::default()
            };
            for run in [run_scenic_grn, run_scenic_grn_streaming] {
                let res = run(&matrix.genes(), &cells, &[1], &[0], &params, 42, 0);
                assert!(
                    matches!(
                        res,
                        Err(ScErrors::ScenicTooFewCells {
                            n_cells: 60,
                            min_samples_leaf: 50
                        })
                    ),
                    "{learner}"
                );
            }
        }
    }

    /// The public fit clamps the training set to the cells there are.
    #[test]
    fn grnboost2_fit_survives_too_few_cells() {
        let x = QuantisedStore::from_raw((0..60).collect(), 60, 1);
        let cells: Vec<usize> = (0..60).collect();
        let values: Vec<f32> = cells.iter().map(|&c| c as f32).collect();
        let target = SparseAxis::<u32, f32>::new_csc(cells, Vec::new(), Some(values), 60);
        let config = GradientBoostingConfig::default();
        assert_eq!(
            fit_grnboost2_sparse(&target, &x, 60, &config, 1).unwrap(),
            [0.0]
        );
    }
}
