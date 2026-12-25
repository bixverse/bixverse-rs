//! Dynamic hybrid tree cut (stage 1, no PAM stage) for average-linkage
//! dendrograms.
//!
//! Implements the method of Langfelder, Zhang and Horvath, Bioinformatics
//! 24(5):719-720 (2008). The R package dynamicTreeCut 1.63-1 is the reference
//! the partitions are checked against.

use bixverse_core::ml::clustering::hierarchical::{LinkageStep, condensed_index};
use bixverse_core::utils::traits::BixverseFloat;

use crate::errors::MethodsErrors;
use bixverse_core::errors::CoreErrors;

////////////
// Consts //
////////////

/// Largest `deep_split` level.
pub(crate) const MAX_DEEP_SPLIT: u8 = 4;

/// Relative core scatter allowed at each `deep_split` level; the minimum gap
/// follows as [`GAP_FACTOR`]` * (1 - x)`. Values are those the R package
/// reports as its resolved criteria.
const DEEP_SPLIT_CORE_SCATTER: [f64; MAX_DEEP_SPLIT as usize + 1] = [0.64, 0.73, 0.82, 0.91, 0.95];

/// Share of the cut-height span, scaled by `1 - core scatter`, that a branch
/// must be separated by.
const GAP_FACTOR: f64 = 0.75;

/// Quantile of the joining heights that R reports as the reference height.
const REFERENCE_HEIGHT_QUANTILE: f64 = 0.05;

/// Default cut height as a fraction of the span from the reference to the
/// maximum height.
const DEFAULT_CUT_FRACTION: f64 = 0.99;

/// Fraction of `min_cluster_size` that R takes as the base size of a branch's
/// core.
const CORE_BASE_FRACTION: f64 = 0.5;

///////////
// Enums //
///////////

/// A branch of the dendrogram under construction.
///
/// A basic branch preserves absorption order. A composite only needs its total
/// size.
enum Branch {
    /// Objects in the order the branch absorbed them.
    Basic(Vec<usize>),
    /// A branch that already holds two retained clusters; only its size matters
    /// from here on.
    Composite(usize),
}

impl Branch {
    /// Number of objects on the branch.
    ///
    /// ### Returns
    ///
    /// The size.
    fn len(&self) -> usize {
        match self {
            Self::Basic(members) => members.len(),
            Self::Composite(size) => *size,
        }
    }

    /// Merge `other` into this branch; the result stays basic only when both
    /// are.
    ///
    /// ### Params
    ///
    /// * `other` - The branch to absorb
    ///
    /// ### Returns
    ///
    /// The merged branch.
    fn absorb(self, other: Self) -> Self {
        match (self, other) {
            (Self::Basic(mut members), Self::Basic(other)) => {
                members.extend(other);
                Self::Basic(members)
            }
            (a, b) => Self::Composite(a.len() + b.len()),
        }
    }

    /// Emit the branch as a cluster; a composite holds no single cluster and is
    /// dropped.
    ///
    /// ### Params
    ///
    /// * `clusters` - Clusters found so far
    fn finish(self, clusters: &mut Vec<Vec<usize>>) {
        if let Self::Basic(members) = self {
            clusters.push(members);
        }
    }
}

/// A dendrogram node while the merges are replayed.
enum Node {
    /// An object not yet merged.
    Leaf(usize),
    /// A merged node that has not been closed into a cluster.
    Open(Branch),
}

////////////
// Params //
////////////

/// Parameters of the hybrid cut; the other thresholds follow from `deep_split`
/// as in R.
#[derive(Debug, Clone, PartialEq)]
pub struct TreeCutParams {
    /// Minimum number of objects on a branch for it to be a cluster.
    pub min_cluster_size: usize,
    /// Sensitivity from 0 (few, large clusters) to 4 (many, small clusters).
    pub deep_split: u8,
    /// Maximum joining height considered; default is 99 % of the range above
    /// the 5th percentile.
    pub cut_height: Option<f64>,
}

impl Default for TreeCutParams {
    /// R's `cutreeHybrid` defaults: minimum cluster size 20, deep split 1,
    /// automatic cut height.
    ///
    /// ### Returns
    ///
    /// The defaults.
    fn default() -> Self {
        Self {
            min_cluster_size: 20,
            deep_split: 1,
            cut_height: None,
        }
    }
}

/////////////
// Results //
/////////////

/// Thresholds a cut resolved to, for diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreeCutCriteria {
    /// Reference height, the 5th percentile of the joining heights.
    pub ref_height: f64,
    /// Cut height in use.
    pub cut_height: f64,
    /// Absolute maximum core scatter.
    pub max_abs_core_scatter: f64,
    /// Absolute minimum gap.
    pub min_abs_gap: f64,
    /// Absolute minimum split height.
    pub min_abs_split_height: f64,
}

/////////////
// Helpers //
/////////////

/// The `round(p * k)`-th smallest value (half-way cases to even, 1-based, at
/// least the first). Determined against the R package, which reports this as
/// its reference height.
///
/// ### Params
///
/// * `sorted` - Values in increasing order, not empty
/// * `p` - Quantile in `[0, 1]`
///
/// ### Returns
///
/// The selected value.
fn lower_quantile(sorted: &[f64], p: f64) -> f64 {
    let rank = (p * sorted.len() as f64).round_ties_even() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

/// Joining heights in `f64`, whatever the precision of the tree.
///
/// ### Params
///
/// * `steps` - The merges
///
/// ### Returns
///
/// One height per merge.
fn merge_heights<T: BixverseFloat>(steps: &[LinkageStep<T>]) -> Vec<f64> {
    steps
        .iter()
        .map(|step| step.distance.to_f64().unwrap())
        .collect()
}

/// The cut itself, with the thresholds already resolved (unit tests drive it
/// with their own).
///
/// ### Params
///
/// * `steps` - The `n - 1` merges of the average-linkage tree
/// * `n` - Number of objects
/// * `distances` - Condensed distances, `n * (n - 1) / 2` values
/// * `min_cluster_size` - Minimum objects on a cluster
/// * `criteria` - The resolved thresholds
///
/// ### Returns
///
/// The cluster label of every object, `0` for unassigned.
fn cut_with_criteria<T: BixverseFloat>(
    steps: &[LinkageStep<T>],
    n: usize,
    distances: &[T],
    min_cluster_size: usize,
    criteria: &TreeCutCriteria,
) -> Result<Vec<usize>, MethodsErrors> {
    let heights = merge_heights(steps);
    // R gives up before building any branch when fewer merges than
    // `min_cluster_size` lie at or below the cut.
    if heights
        .iter()
        .filter(|&&h| h <= criteria.cut_height)
        .count()
        < min_cluster_size
    {
        return Ok(vec![0; n]);
    }
    // Core size as R's `cutreeHybrid` defines it.
    let core_scatter = |branch: &Branch| -> f64 {
        // A composite contributes zero scatter and is never emitted as a
        // cluster.
        let Branch::Basic(members) = branch else {
            return 0.0;
        };
        let size = members.len();
        let n0 = min_cluster_size as f64;
        let base = n0 * CORE_BASE_FRACTION;
        let core = if size as f64 <= base + 1.0 {
            size
        } else {
            ((base + (size as f64 - base - 1.0).sqrt()) as usize + 1).min(size)
        };
        let objects = &members[..core];
        let pairs = core * core.saturating_sub(1) / 2;
        if pairs == 0 {
            return f64::INFINITY;
        }
        let mut total = 0.0;
        for (a, &i) in objects.iter().enumerate() {
            for &j in &objects[..a] {
                total += distances[condensed_index(n, i, j)].to_f64().unwrap();
            }
        }
        total / pairs as f64
    };

    // R keeps branches at equality separate, but labels only strict scatter/gap
    // passes.
    let classify = |branch: &Branch, attach: f64| -> Option<bool> {
        if branch.len() < min_cluster_size {
            return None;
        }
        let scatter = core_scatter(branch);
        let gap = attach - scatter;
        (gap >= criteria.min_abs_gap && scatter <= criteria.max_abs_core_scatter)
            .then_some(gap > criteria.min_abs_gap && scatter < criteria.max_abs_core_scatter)
    };

    let mut nodes: Vec<Option<Node>> = (0..n).map(|i| Some(Node::Leaf(i))).collect();
    nodes.resize_with(2 * n - 1, || None);
    let mut clusters: Vec<Vec<usize>> = Vec::new();

    for (k, (step, &height)) in steps.iter().zip(&heights).enumerate() {
        if height > criteria.cut_height {
            break;
        }
        let left = nodes[step.left].take().expect("left child visited once");
        let right = nodes[step.right].take().expect("right child visited once");
        let branch = match (left, right) {
            (Node::Leaf(a), Node::Leaf(b)) => Branch::Basic(vec![a, b]),
            (Node::Leaf(a), Node::Open(mut branch)) | (Node::Open(mut branch), Node::Leaf(a)) => {
                match &mut branch {
                    Branch::Basic(members) => members.push(a),
                    Branch::Composite(size) => *size += 1,
                }
                branch
            }
            (Node::Open(mut larger), Node::Open(mut smaller)) => {
                // The right child is treated as the larger branch when sizes
                // tie.
                if smaller.len() >= larger.len() {
                    std::mem::swap(&mut larger, &mut smaller);
                }
                if height < criteria.min_abs_split_height {
                    larger.absorb(smaller)
                } else if let Some(label_smaller) = classify(&smaller, height) {
                    if let Some(label_larger) = classify(&larger, height) {
                        let size = larger.len() + smaller.len();
                        if label_larger {
                            larger.finish(&mut clusters);
                        }
                        if label_smaller {
                            smaller.finish(&mut clusters);
                        }
                        Branch::Composite(size)
                    } else {
                        smaller.absorb(larger)
                    }
                } else {
                    larger.absorb(smaller)
                }
            }
        };
        nodes[n + k] = Some(Node::Open(branch));
    }

    // Above-cut joins never occur. Test every surviving branch at the cut
    // height.
    for node in nodes.into_iter().flatten() {
        if let Node::Open(branch) = node
            && classify(&branch, criteria.cut_height) == Some(true)
        {
            branch.finish(&mut clusters);
        }
    }

    let mut order: Vec<usize> = (0..clusters.len()).collect();
    order.sort_by_key(|&c| {
        (
            std::cmp::Reverse(clusters[c].len()),
            clusters[c].iter().min().copied(),
        )
    });
    let mut labels = vec![0usize; n];
    for (rank, &c) in order.iter().enumerate() {
        for &object in &clusters[c] {
            labels[object] = rank + 1;
        }
    }
    Ok(labels)
}

//////////
// Main //
//////////

/// Resolve every threshold from the joining heights and the parameters.
///
/// ### Params
///
/// * `heights` - Joining height of every merge
/// * `params` - Cut parameters
///
/// ### Returns
///
/// The absolute thresholds, or an error for `deep_split` above four, a NaN
/// `cut_height` or empty `heights`.
pub fn resolve_criteria(
    heights: &[f64],
    params: &TreeCutParams,
) -> Result<TreeCutCriteria, MethodsErrors> {
    if params.deep_split > MAX_DEEP_SPLIT {
        return Err(CoreErrors::InvalidArgument(format!(
            "deep_split must be between 0 and {MAX_DEEP_SPLIT}"
        ))
        .into());
    }
    if params.cut_height.is_some_and(f64::is_nan) {
        return Err(CoreErrors::InvalidArgument("cut_height must not be NaN".to_owned()).into());
    }
    if heights.is_empty() {
        return Err(CoreErrors::InvalidArgument("heights must not be empty".to_owned()).into());
    }
    let mut sorted = heights.to_vec();
    sorted.sort_by(f64::total_cmp);
    let ref_height = lower_quantile(&sorted, REFERENCE_HEIGHT_QUANTILE);
    let max_height = sorted[sorted.len() - 1];
    let cut_height = params.cut_height.map_or_else(
        || DEFAULT_CUT_FRACTION * (max_height - ref_height) + ref_height,
        |height| height.min(max_height),
    );
    let span = cut_height - ref_height;
    let x = DEEP_SPLIT_CORE_SCATTER[usize::from(params.deep_split)];
    Ok(TreeCutCriteria {
        ref_height,
        cut_height,
        max_abs_core_scatter: x * span + ref_height,
        min_abs_gap: GAP_FACTOR * (1.0 - x) * span,
        min_abs_split_height: ref_height,
    })
}

/// Cut an average-linkage tree.
///
/// `steps` use the SciPy convention (leaves `0..n`, merge `k` is node `n + k`);
/// `distances` is the condensed distance vector the tree was built from.
///
/// Returns one label per object: `0` is unassigned, clusters are numbered `1..`
/// by decreasing size (ties by the lowest object index).
///
/// ### Params
///
/// * `steps` - The `n - 1` merges of a valid average-linkage tree, heights
///   non-decreasing (as `linkage` returns them); only the counts are checked, a
///   malformed tree can panic
/// * `n` - Number of objects
/// * `distances` - Condensed distances, `n * (n - 1) / 2` values
/// * `params` - Cut parameters
///
/// ### Returns
///
/// The cluster label of every object.
pub fn dynamic_tree_cut_hybrid<T: BixverseFloat>(
    steps: &[LinkageStep<T>],
    n: usize,
    distances: &[T],
    params: &TreeCutParams,
) -> Result<Vec<usize>, MethodsErrors> {
    if n < 2 || steps.len() != n - 1 || distances.len() != n * (n - 1) / 2 {
        return Err(CoreErrors::InvalidArgument(
            "tree cut needs n >= 2 objects, n - 1 merges and a condensed distance vector"
                .to_owned(),
        )
        .into());
    }
    let heights = merge_heights(steps);
    let criteria = resolve_criteria(&heights, params)?;
    cut_with_criteria(steps, n, distances, params.min_cluster_size, &criteria)
}

///////////
// Tests //
///////////

#[cfg(test)]
mod oracle_parity {
    use super::*;
    use crate::methods::test_lcg::Lcg;
    use bixverse_core::ml::clustering::hierarchical::condensed_euclidean;

    #[allow(dead_code, clippy::excessive_precision)]
    mod fx {
        include!("../../tests/dynamictreecut_fixtures/mod.rs");
    }

    /// Equality at each threshold keeps or drops a branch as R does.
    #[test]
    fn test_cut_height_and_threshold_boundaries_match_oracle() {
        // Two six-object branches of scatter 1 merge at height 10.
        let mut steps = Vec::new();
        for start in [0, 6] {
            let mut left = start;
            for right in start + 1..start + 6 {
                steps.push(LinkageStep {
                    left,
                    right,
                    distance: 1.0,
                    size: right - start + 1,
                });
                left = 11 + steps.len();
            }
        }
        steps.push(LinkageStep {
            left: 16,
            right: 21,
            distance: 10.0,
            size: 12,
        });
        let distances: Vec<_> = (0..12)
            .flat_map(|i| (i + 1..12).map(move |j| if i / 6 == j / 6 { 1.0 } else { 10.0 }))
            .collect();
        let mut criteria = TreeCutCriteria {
            ref_height: 1.0,
            cut_height: 5.0,
            max_abs_core_scatter: 4.0,
            min_abs_gap: 6.0,
            min_abs_split_height: 1.0,
        };
        let cut = |c: &TreeCutCriteria| cut_with_criteria(&steps, 12, &distances, 5, c).unwrap();
        assert_eq!(cut(&criteria), [0; 12]);
        criteria.cut_height = 9.0;
        assert_eq!(cut(&criteria), [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]);
        criteria.min_abs_gap = 8.0;
        assert_eq!(cut(&criteria), [0; 12]);
        criteria.cut_height = 10.0;
        criteria.min_abs_gap = 0.0;
        criteria.max_abs_core_scatter = 1.0;
        assert_eq!(cut(&criteria), [0; 12]);
        criteria.cut_height = 10.0;
        criteria.min_abs_gap = 11.0;
        criteria.min_abs_split_height = 15.0;
        criteria.max_abs_core_scatter = 100.0;
        assert_eq!(cut(&criteria), [0; 12]);
    }

    /// A NaN cut height is refused and one above the root is clamped.
    #[test]
    fn test_cut_height_nan_is_an_error_and_a_height_above_the_root_is_clamped() {
        let heights = [1.0, 2.0, 4.0, 10.0];
        let nan = TreeCutParams {
            cut_height: Some(f64::NAN),
            ..TreeCutParams::default()
        };
        assert!(resolve_criteria(&heights, &nan).is_err());
        let high = TreeCutParams {
            cut_height: Some(20.0),
            ..TreeCutParams::default()
        };
        assert_eq!(resolve_criteria(&heights, &high).unwrap().cut_height, 10.0);
    }

    /// Integer lattice points, which give exactly tied distances.
    ///
    /// ### Params
    ///
    /// * `nx` - Points per row
    /// * `ny` - Rows
    /// * `ox` - Offset of the lattice along the first axis
    ///
    /// ### Returns
    ///
    /// The points.
    fn grid(nx: usize, ny: usize, ox: f64) -> Vec<(f64, f64)> {
        (0..ny)
            .flat_map(|j| (0..nx).map(move |i| (ox + i as f64, j as f64)))
            .collect()
    }

    /// Rebuilds the point set of a named case of
    /// `dev/gen_dynamictreecut_fixtures.R`.
    ///
    /// ### Params
    ///
    /// * `name` - Case name
    /// * `seed` - Seed of the generator
    ///
    /// ### Returns
    ///
    /// The points.
    fn points(name: &str, seed: u64) -> Vec<(f64, f64)> {
        let mut r = Lcg(seed);
        let mut p = Vec::new();
        match name {
            "nested" => {
                p.extend(r.blob(40, 0.0, 0.0, 0.5));
                p.extend(r.blob(25, 6.0, 0.0, 0.4));
                p.extend(r.blob(25, 8.0, 0.0, 0.4));
                p.extend(r.blob(30, 3.0, 8.0, 0.5));
            }
            "weak" => {
                p.extend(r.blob(40, 0.0, 0.0, 1.0));
                p.extend(r.blob(40, 2.2, 0.0, 1.0));
            }
            "unequal" => {
                p.extend(r.blob(60, 0.0, 0.0, 0.6));
                p.extend(r.blob(25, 7.0, 0.0, 0.5));
                p.extend(r.blob(12, 0.0, 7.0, 0.4));
                p.extend(r.boxed(8, -8.0, 12.0));
            }
            "tiny" => {
                p.extend(r.blob(50, 0.0, 0.0, 0.5));
                p.extend(r.blob(7, 6.0, 0.0, 0.3));
                p.extend(r.blob(4, 0.0, 6.0, 0.3));
            }
            "ties" => {
                p.extend(grid(5, 5, 0.0));
                p.extend(grid(5, 5, 9.0));
            }
            "noise" => p.extend(r.boxed(80, 0.0, 10.0)),
            _ => unreachable!(),
        }
        p
    }

    #[allow(dead_code, clippy::excessive_precision)]
    mod early_exit_fx {
        include!("../../tests/dynamictreecut_early_exit_fixtures/mod.rs");
    }

    /// R returns all zeros when fewer than `min_cluster_size` merges lie at or
    /// below the cut, even if a branch of `min_cluster_size` objects has formed
    /// (`treeCut.R`, `nMergeBelowCut`).
    #[test]
    fn test_fewer_merges_below_cut_than_min_cluster_size_gives_no_clusters() {
        use early_exit_fx::*;
        let n = POINTS.len();
        let steps: Vec<_> = (0..n - 1)
            .map(|k| LinkageStep {
                left: MERGE_A[k],
                right: MERGE_B[k],
                distance: HEIGHTS[k],
                size: 0,
            })
            .collect();
        let xy: Vec<f64> = POINTS
            .iter()
            .flat_map(|&(x, y)| [f64::from(x), f64::from(y)])
            .collect();
        let dist = condensed_euclidean(&xy, 2);
        for (min_cluster_size, cut_height, expected) in CASES {
            let criteria = TreeCutCriteria {
                ref_height: 0.0,
                cut_height,
                max_abs_core_scatter: 1e6,
                min_abs_gap: 0.0,
                min_abs_split_height: 0.0,
            };
            let got = cut_with_criteria(&steps, n, &dist, min_cluster_size, &criteria).unwrap();
            let expected: Vec<usize> = expected.iter().map(|&x| usize::from(x)).collect();
            assert_eq!(got, expected, "min_cluster_size {min_cluster_size}");
        }
    }

    /// Partitions equal up to label numbering; label 0 (unassigned) must match
    /// exactly.
    ///
    /// ### Params
    ///
    /// * `actual` - Labels computed here
    /// * `expected` - Labels R returned
    ///
    /// ### Returns
    ///
    /// Whether the two partitions agree.
    fn same_partition(actual: &[usize], expected: &[u8]) -> bool {
        let mut map = rustc_hash::FxHashMap::default();
        let mut back = rustc_hash::FxHashMap::default();
        for (&a, &e) in actual.iter().zip(expected) {
            if (a == 0) != (e == 0) {
                return false;
            }
            if map.insert(a, e).is_some_and(|prev| prev != e)
                || back.insert(e, a).is_some_and(|prev| prev != a)
            {
                return false;
            }
        }
        true
    }

    /// Runs every `(deep_split, min_cluster_size)` case of one fixture against
    /// R's criteria and labels.
    ///
    /// ### Params
    ///
    /// * `name` - Case name, which selects the point set
    /// * `seed` - Seed of the point set
    /// * `merge_a` - First child of every merge in R's tree
    /// * `merge_b` - Second child of every merge in R's tree
    /// * `heights` - Merge heights of R's tree
    /// * `cases` - `(deep_split, min_cluster_size)` per case
    /// * `criteria` - R's resolved `(max core scatter, min gap)` per case
    /// * `labels` - R's labels per case
    #[allow(clippy::too_many_arguments)]
    fn check(
        name: &str,
        seed: u64,
        merge_a: &[usize],
        merge_b: &[usize],
        heights: &[f64],
        cases: &[(u8, usize)],
        criteria: &[(f64, f64)],
        labels: &[&[u8]],
    ) {
        let pts = points(name, seed);
        let n = pts.len();
        let xy: Vec<f64> = pts.iter().flat_map(|&(x, y)| [x, y]).collect();
        let dist = condensed_euclidean(&xy, 2);
        let steps: Vec<_> = (0..n - 1)
            .map(|k| LinkageStep {
                left: merge_a[k],
                right: merge_b[k],
                distance: heights[k],
                size: 0,
            })
            .collect();
        let mut failures = Vec::new();
        for (case, &(deep_split, min_cluster_size)) in cases.iter().enumerate() {
            let params = TreeCutParams {
                deep_split,
                min_cluster_size,
                ..TreeCutParams::default()
            };
            let resolved = resolve_criteria(heights, &params).unwrap();
            assert!(
                (resolved.max_abs_core_scatter - criteria[case].0).abs() < 1e-9,
                "{name} core scatter"
            );
            assert!(
                (resolved.min_abs_gap - criteria[case].1).abs() < 1e-9,
                "{name} min gap"
            );
            let got = dynamic_tree_cut_hybrid(&steps, n, &dist, &params).unwrap();
            if !same_partition(&got, labels[case]) {
                let sizes = |l: &[usize]| {
                    let k = l.iter().max().copied().unwrap_or(0);
                    (0..=k)
                        .map(|c| l.iter().filter(|&&x| x == c).count())
                        .collect::<Vec<_>>()
                };
                let expected: Vec<usize> = labels[case].iter().map(|&x| usize::from(x)).collect();
                failures.push(format!(
                    "ds {deep_split} mcs {min_cluster_size}: sizes(grey first) mine {:?} R {:?}",
                    sizes(&got),
                    sizes(&expected)
                ));
            }
        }
        assert!(
            failures.is_empty(),
            "{name}: {} of {} cases differ\n{}",
            failures.len(),
            cases.len(),
            failures.join("\n")
        );
    }

    macro_rules! scenario {
        ($test:ident, $name:literal, $pre:ident) => {
            /// Checks every case of one fixture scenario against R.
            #[test]
            fn $test() {
                let labels: Vec<&[u8]> =
                    fx::$pre::LABELS.iter().map(|row| row.as_slice()).collect();
                check(
                    $name,
                    fx::$pre::SEED,
                    &fx::$pre::MERGE_A,
                    &fx::$pre::MERGE_B,
                    &fx::$pre::HEIGHTS,
                    &fx::$pre::CASES,
                    &fx::$pre::CRITERIA,
                    &labels,
                );
            }
        };
    }
    scenario!(test_nested_branches_match_dynamictreecut, "nested", nested);
    scenario!(test_weakly_separated_match_dynamictreecut, "weak", weak);
    scenario!(
        test_unequal_sizes_and_outliers_match_dynamictreecut,
        "unequal",
        unequal
    );
    scenario!(test_tiny_clusters_match_dynamictreecut, "tiny", tiny);
    scenario!(test_tied_distances_match_dynamictreecut, "ties", ties);
    scenario!(
        test_noise_leaves_unassigned_like_dynamictreecut,
        "noise",
        noise
    );
}
