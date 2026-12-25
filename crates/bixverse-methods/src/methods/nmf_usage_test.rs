//! Does the usage of an NMF programme differ between two groups of samples?
//!
//! The replicate is the sample, never the cell: usages are turned into shares
//! per cell, averaged per sample, and only then compared. Both p-values come
//! from relabelling samples, on the ranks (the two-sided Mann-Whitney test) and
//! on the difference of the means. For paired samples the labels only swap
//! within a pair, and the rank test is Wilcoxon's signed-rank test.

use faer::{Mat, MatRef};
use rand::prelude::*;
use rayon::prelude::*;

use super::nmf_programmes::invalid;
use crate::methods::nmf_hals::usage_totals;
use crate::prelude::*;
use bixverse_core::core::math::stats::p_adjust_fdr;
use bixverse_core::core::math::vector_helpers::rank_vector;

////////////
// Consts //
////////////

/// Fewest samples per group. With three against three the smallest exact
/// two-sided p-value is 0.1.
const MIN_SAMPLES_PER_GROUP: usize = 4;

/// Fewest pairs. With five the smallest exact two-sided p-value is 0.0625.
const MIN_PAIRS: usize = 6;

/// Added to a mean share before the logarithm of the centred log-ratio.
const CLR_PSEUDO_COUNT: f64 = 1e-6;

/// Values are ranked after rounding to a multiple of `1 / TIE_SCALE`: the mean
/// of identical shares over different numbers of cells differs in the last
/// bits.
const TIE_SCALE: f64 = 1e12;

/// Largest `n_perm`. The relabellings are held in memory all at once.
const MAX_N_PERM: usize = 1_000_000;

////////////
// Params //
////////////

/// Parameters of [usage_test].
#[derive(Clone, Copy, Debug)]
pub struct UsageTestParams {
    /// Largest number of relabellings. All of them are enumerated when there
    /// are no more than this; otherwise this many are drawn at random. Between
    /// 1 and 1,000,000.
    pub n_perm: usize,
    /// Compare centred log-ratios of the sample mean shares instead of the
    /// shares. Shares sum to one, so one programme going up pushes others down.
    pub clr: bool,
    /// Seed of the random relabellings.
    pub seed: u64,
}

impl UsageTestParams {
    /// Build the parameters.
    ///
    /// ### Params
    ///
    /// * `n_perm` - Largest number of relabellings, 1 to 1,000,000.
    /// * `clr` - Test centred log-ratios.
    /// * `seed` - Seed of the random relabellings.
    ///
    /// ### Returns
    ///
    /// The parameter set.
    pub fn new(n_perm: usize, clr: bool, seed: u64) -> Self {
        Self { n_perm, clr, seed }
    }
}

impl Default for UsageTestParams {
    /// 20,000 relabellings (exact up to eight against eight), shares, seed 42.
    ///
    /// ### Returns
    ///
    /// The defaults.
    fn default() -> Self {
        Self::new(20_000, false, 42)
    }
}

/////////////
// Results //
/////////////

/// Result of [usage_test]. The vectors have one entry per programme.
#[derive(Clone, Debug)]
pub struct UsageTest {
    /// Value tested per sample and programme, `samples x k`.
    pub sample_usage: Mat<f64>,
    /// Mean over the samples of group 0.
    pub mean_a: Vec<f64>,
    /// Mean over the samples of group 1.
    pub mean_b: Vec<f64>,
    /// Two-sided Mann-Whitney p-value, signed-rank for paired samples.
    pub pval: Vec<f64>,
    /// Benjamini-Hochberg over the programmes of `pval`.
    pub qval: Vec<f64>,
    /// Two-sided permutation p-value of the difference of the means.
    pub pval_perm: Vec<f64>,
    /// Benjamini-Hochberg over the programmes of `pval_perm`.
    pub qval_perm: Vec<f64>,
}

/////////////
// Helpers //
/////////////

/// Ranks in which values equal up to [TIE_SCALE] are tied.
///
/// ### Params
///
/// * `values` - Shares, log-ratios or their differences.
///
/// ### Returns
///
/// The mid ranks.
fn tied_ranks(values: &[f64]) -> Vec<f64> {
    let rounded: Vec<f64> = values.iter().map(|v| (v * TIE_SCALE).round()).collect();
    rank_vector(&rounded)
}

/// Mean usage share of every programme per sample.
///
/// ### Params
///
/// * `usage` - Raw usages, `k x n_cells`.
/// * `sample` - Sample of every cell, below `n`.
/// * `n` - Number of samples.
/// * `clr` - Return the centred log-ratios of the mean shares instead.
///
/// ### Returns
///
/// The `n x k` values, or an error for a negative or non-finite usage or a
/// sample without any. Cells without usage carry no share and are left out.
fn sample_shares(
    usage: MatRef<f64>,
    sample: &[usize],
    n: usize,
    clr: bool,
) -> Result<Mat<f64>, MethodsErrors> {
    let k = usage.nrows();
    let mut sample_usage = Mat::<f64>::zeros(n, k);
    let mut n_used = vec![0_usize; n];
    let valid = |u: &f64| *u >= 0.0 && u.is_finite();
    if !usage.col_iter().all(|col| col.iter().all(valid)) {
        return Err(invalid("usage must be finite and non-negative"));
    }
    let totals = usage_totals(usage);
    for (i, (&s, &total)) in sample.iter().zip(&totals).enumerate() {
        if total > 0.0 {
            n_used[s] += 1;
            for j in 0..k {
                sample_usage[(s, j)] += usage[(j, i)] / total;
            }
        }
    }
    if n_used.contains(&0) {
        return Err(invalid("every sample needs at least one cell with usage"));
    }
    for s in 0..n {
        for j in 0..k {
            sample_usage[(s, j)] /= n_used[s] as f64;
        }
        if clr {
            let logs: Vec<f64> = (0..k)
                .map(|j| (sample_usage[(s, j)] + CLR_PSEUDO_COUNT).ln())
                .collect();
            let centre = logs.iter().sum::<f64>() / k as f64;
            for j in 0..k {
                sample_usage[(s, j)] = logs[j] - centre;
            }
        }
    }
    Ok(sample_usage)
}

/// Every subset of size `size` of `0..n`, or `n_perm` random ones when there
/// are more than `n_perm`.
///
/// ### Params
///
/// * `n` - Number of samples.
/// * `size` - Size of group 1, at most `n`.
/// * `params` - Carries `n_perm` and `seed`.
///
/// ### Returns
///
/// The subsets, flattened, and whether they are all of them.
fn relabellings(n: usize, size: usize, params: &UsageTestParams) -> (Vec<usize>, bool) {
    // n choose size, saturating once it passes the budget
    let mut total = 1_u128;
    for i in 0..size.min(n - size) {
        total = total * (n - i) as u128 / (i + 1) as u128;
        if total > params.n_perm as u128 {
            break;
        }
    }

    if total > params.n_perm as u128 {
        let mut rng = StdRng::seed_from_u64(params.seed);
        let mut draws = Vec::with_capacity(params.n_perm * size);
        for _ in 0..params.n_perm {
            draws.extend(rand::seq::index::sample(&mut rng, n, size));
        }
        return (draws, false);
    }

    let mut all = Vec::with_capacity(total as usize * size);
    let mut set: Vec<usize> = (0..size).collect();
    loop {
        all.extend_from_slice(&set);
        // next subset in lexicographic order
        let Some(i) = (0..size).rev().find(|&i| set[i] < n - size + i) else {
            return (all, true);
        };
        set[i] += 1;
        for j in i + 1..size {
            set[j] = set[j - 1] + 1;
        }
    }
}

/// Every way of choosing one sample of each pair as group 1, or `n_perm` random
/// ones when there are more than `n_perm`.
///
/// ### Params
///
/// * `pairs` - `(group 0 sample, group 1 sample)` of every pair.
/// * `params` - Carries `n_perm` and `seed`.
///
/// ### Returns
///
/// The subsets, flattened, and whether they are all of them.
fn paired_relabellings(pairs: &[(usize, usize)], params: &UsageTestParams) -> (Vec<usize>, bool) {
    let n = pairs.len();
    let exact = n < 64 && 1_u64 << n <= params.n_perm as u64;
    let n_sets = if exact { 1 << n } else { params.n_perm };
    let mut rng = StdRng::seed_from_u64(params.seed);
    let mut sets = Vec::with_capacity(n_sets * n);
    for set in 0..n_sets {
        for (i, &(a, b)) in pairs.iter().enumerate() {
            let swap = if exact {
                set >> i & 1 == 1
            } else {
                rng.random::<bool>()
            };
            sets.push(if swap { a } else { b });
        }
    }
    (sets, exact)
}

//////////
// Main //
//////////

/// Compare programme usage between two groups of samples.
///
/// ### Params
///
/// * `usage` - Raw usages, `k x n_cells`, non-negative.
/// * `sample` - Sample of every cell, `0..n_samples`.
/// * `sample_group` - Group of every sample, 0 or 1; its length is `n_samples`.
/// * `sample_pair` - For a paired design, the pair of every sample,
///   `0..n_samples / 2`, each with one sample per group.
/// * `params` - Optional [UsageTestParams].
///
/// ### Returns
///
/// The [UsageTest], or an error for shapes that do not line up, a sample
/// without cells, fewer than four samples in a group, a paired design with an
/// incomplete pair or fewer than six pairs, or `n_perm` outside 1 to 1,000,000.
pub fn usage_test(
    usage: MatRef<f64>,
    sample: &[usize],
    sample_group: &[usize],
    sample_pair: Option<&[usize]>,
    params: Option<UsageTestParams>,
) -> Result<UsageTest, MethodsErrors> {
    let (k, n_cells) = (usage.nrows(), usage.ncols());
    let n = sample_group.len();
    let params = params.unwrap_or_default();

    if sample.len() != n_cells {
        return Err(invalid("sample needs one entry per cell of usage"));
    }
    if !(1..=MAX_N_PERM).contains(&params.n_perm) {
        return Err(invalid("n_perm must be between 1 and 1,000,000"));
    }
    if sample.iter().any(|&s| s >= n) {
        return Err(invalid("sample index out of range of sample_group"));
    }
    if sample_group.iter().any(|&g| g > 1) {
        return Err(invalid("sample_group must hold 0 and 1 only"));
    }
    let n_b = sample_group.iter().filter(|&&g| g == 1).count();
    let n_a = n - n_b;
    // (group 0 sample, group 1 sample) of every pair
    let pairs = match sample_pair {
        None if n_a.min(n_b) < MIN_SAMPLES_PER_GROUP => {
            return Err(invalid("usage_test needs at least four samples per group"));
        }
        None => None,
        Some(pair) => {
            let mut members = vec![[None; 2]; n / 2];
            for (s, (&p, &g)) in pair.iter().zip(sample_group).enumerate() {
                if let Some(slot) = members.get_mut(p) {
                    slot[g] = Some(s);
                }
            }
            // n samples filling all n slots leaves no room for a duplicate
            let complete: Vec<(usize, usize)> =
                members.iter().filter_map(|&[a, b]| a.zip(b)).collect();
            if pair.len() != n || complete.len() * 2 != n {
                return Err(invalid("every pair needs one sample in each group"));
            }
            if complete.len() < MIN_PAIRS {
                return Err(invalid("a paired usage_test needs at least six pairs"));
            }
            Some(complete)
        }
    };

    let sample_usage = sample_shares(usage, sample, n, params.clr)?;

    let (sets, exact) = match &pairs {
        Some(pairs) => paired_relabellings(pairs, &params),
        None => relabellings(n, n_b, &params),
    };
    let n_sets = sets.len() / n_b;
    let p_value = |hits: usize| {
        if exact {
            hits as f64 / n_sets as f64
        } else {
            (hits + 1) as f64 / (n_sets + 1) as f64
        }
    };

    // per programme: mean_a, mean_b, rank p, mean-difference p
    let stats: Vec<[f64; 4]> = (0..k)
        .into_par_iter()
        .map(|j| {
            let x: Vec<f64> = (0..n).map(|s| sample_usage[(s, j)]).collect();
            // the rank statistic of a relabelling is the sum of these over the
            // samples it puts in group 1
            let (ranks, centre) = match &pairs {
                None => (tied_ranks(&x), (n_b * (n + 1)) as f64 / 2.0),
                Some(pairs) => {
                    let d: Vec<f64> = pairs.iter().map(|&(a, b)| x[b] - x[a]).collect();
                    let size = tied_ranks(&d.iter().map(|d| d.abs()).collect::<Vec<_>>());
                    let mut ranks = vec![0.0; n];
                    for ((&(a, b), d), r) in pairs.iter().zip(d).zip(size) {
                        if (d * TIE_SCALE).round() != 0.0 {
                            ranks[b] = d.signum() * r / 2.0;
                            ranks[a] = -ranks[b];
                        }
                    }
                    (ranks, 0.0)
                }
            };
            let total: f64 = x.iter().sum();
            let sum_b: f64 = (0..n).filter(|&s| sample_group[s] == 1).map(|s| x[s]).sum();
            let rank_b: f64 = (0..n)
                .filter(|&s| sample_group[s] == 1)
                .map(|s| ranks[s])
                .sum();
            let diff = |b: f64| b / n_b as f64 - (total - b) / n_a as f64;
            // ties with the observed value count, up to rounding; never finer
            // than the resolution of [tied_ranks], or a dead programme differs
            let slack = TIE_SCALE.recip() * x.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            let observed_rank = (rank_b - centre).abs() - 1e-9;
            let observed_diff = diff(sum_b).abs() - slack;

            let (mut hits_rank, mut hits_diff) = (0, 0);
            for set in sets.chunks_exact(n_b) {
                let r: f64 = set.iter().map(|&s| ranks[s]).sum();
                let b: f64 = set.iter().map(|&s| x[s]).sum();
                hits_rank += usize::from((r - centre).abs() >= observed_rank);
                hits_diff += usize::from(diff(b).abs() >= observed_diff);
            }

            [
                (total - sum_b) / n_a as f64,
                sum_b / n_b as f64,
                p_value(hits_rank),
                p_value(hits_diff),
            ]
        })
        .collect();

    let column = |c: usize| stats.iter().map(|s| s[c]).collect::<Vec<f64>>();
    let (pval, pval_perm) = (column(2), column(3));

    Ok(UsageTest {
        mean_a: column(0),
        mean_b: column(1),
        qval: p_adjust_fdr(&pval),
        qval_perm: p_adjust_fdr(&pval_perm),
        pval,
        pval_perm,
        sample_usage,
    })
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    /// Two programmes over eight samples of two cells; programme 0 takes a
    /// larger share in samples 4 to 7.
    ///
    /// ### Returns
    ///
    /// Usage, sample of every cell and group of every sample.
    fn separated() -> (Mat<f64>, Vec<usize>, Vec<usize>) {
        let share = [0.10, 0.12, 0.14, 0.16, 0.60, 0.62, 0.64, 0.66];
        let usage = Mat::from_fn(2, 16, |r, c| {
            // the second cell of a sample has twice the total usage
            let total = if c % 2 == 0 { 1.0 } else { 2.0 };
            total
                * if r == 0 {
                    share[c / 2]
                } else {
                    1.0 - share[c / 2]
                }
        });
        let sample = (0..16).map(|c| c / 2).collect();
        (usage, sample, vec![0, 0, 0, 0, 1, 1, 1, 1])
    }

    /// Every cell weighs the same whatever its total usage, and the exact
    /// p-value is a count.
    #[test]
    fn sample_values_are_mean_shares_and_exact_p_counts_relabellings() {
        let (usage, sample, group) = separated();
        let res = usage_test(usage.as_ref(), &sample, &group, None, None).unwrap();

        assert_relative_eq!(res.sample_usage[(4, 0)], 0.60, epsilon = 1e-12);
        assert_relative_eq!(res.mean_a[0], 0.13, epsilon = 1e-12);
        assert_relative_eq!(res.mean_b[0], 0.63, epsilon = 1e-12);
        // complete separation of 4 against 4: 2 of the 70 relabellings
        for j in 0..2 {
            assert_relative_eq!(res.pval[j], 2.0 / 70.0, epsilon = 1e-12);
            assert_relative_eq!(res.pval_perm[j], 2.0 / 70.0, epsilon = 1e-12);
            assert_relative_eq!(res.qval[j], 2.0 / 70.0, epsilon = 1e-12);
        }
    }

    /// Above `n_perm` the relabellings are drawn, reproducibly, with the
    /// add-one estimate.
    #[test]
    fn random_relabellings_are_seeded_and_close_to_exact() {
        let (usage, sample, group) = separated();
        let params = Some(UsageTestParams::new(60, false, 7));
        let a = usage_test(usage.as_ref(), &sample, &group, None, params).unwrap();
        let b = usage_test(usage.as_ref(), &sample, &group, None, params).unwrap();
        assert_eq!(a.pval, b.pval);
        // add-one estimate over 60 draws, so it is a multiple of 1 / 61
        assert_relative_eq!((a.pval[0] * 61.0).fract(), 0.0, epsilon = 1e-9);
        assert!(a.pval[0] > 0.0 && a.pval[0] < 0.2, "{}", a.pval[0]);
    }

    /// With `clr` the tested value is the centred log-ratio of the mean share.
    #[test]
    fn clr_compares_log_ratios() {
        let (usage, sample, group) = separated();
        let params = Some(UsageTestParams::new(20_000, true, 42));
        let res = usage_test(usage.as_ref(), &sample, &group, None, params).unwrap();
        let (x, y) = ((0.10_f64 + 1e-6).ln(), (0.90_f64 + 1e-6).ln());
        assert_relative_eq!(res.sample_usage[(0, 0)], (x - y) / 2.0, epsilon = 1e-12);
    }

    /// Small groups, unknown groups, misaligned cells and empty samples are
    /// errors.
    #[test]
    fn bad_inputs_are_refused() {
        let (usage, sample, group) = separated();
        let run = |s: &[usize], g: &[usize]| usage_test(usage.as_ref(), s, g, None, None);
        // three samples in group 1
        assert!(run(&sample, &[0, 0, 0, 0, 0, 1, 1, 1]).is_err());
        assert!(run(&sample, &[0, 0, 0, 0, 1, 1, 1, 2]).is_err());
        assert!(run(&sample[..15], &group).is_err());
        // sample 8 has no cells
        assert!(run(&sample, &[0, 0, 0, 0, 1, 1, 1, 1, 1]).is_err());
        // sample 7 is out of range
        assert!(run(&sample, &group[..7]).is_err());
    }

    /// Shares at the level of rounding noise are all tied.
    #[test]
    fn a_dead_programme_does_not_differ() {
        let (usage, sample, group) = separated();
        // the third programme is rounding noise, a little more of it in group 1
        let usage = Mat::from_fn(3, 16, |r, c| match r {
            2 => 1e-17 * (1 + c / 8) as f64,
            _ => usage[(r, c)],
        });
        let res = usage_test(usage.as_ref(), &sample, &group, None, None).unwrap();
        assert_eq!((res.pval[2], res.pval_perm[2]), (1.0, 1.0));
    }

    /// `n_perm` is capped, as the relabellings are held in memory.
    #[test]
    fn too_many_relabellings_are_refused() {
        let (usage, sample, group) = separated();
        let run = |n_perm| {
            let params = Some(UsageTestParams::new(n_perm, false, 42));
            usage_test(usage.as_ref(), &sample, &group, None, params)
        };
        assert!(run(1_000_000).is_ok());
        assert!(run(1_000_001).is_err());
    }

    /// Six donors, one cell per donor and condition: donor baselines are far
    /// apart, the shift within every donor is small.
    ///
    /// ### Returns
    ///
    /// Usage, sample of every cell, group and pair of every sample.
    fn paired() -> (Mat<f64>, Vec<usize>, Vec<usize>, Vec<usize>) {
        let base = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        let shift = [0.010, 0.012, 0.014, 0.016, 0.018, 0.020];
        let usage = Mat::from_fn(2, 12, |r, c| {
            let share = base[c / 2] + if c % 2 == 1 { shift[c / 2] } else { 0.0 };
            if r == 0 { share } else { 1.0 - share }
        });
        let sample = (0..12).collect();
        let group = (0..12).map(|s| s % 2).collect();
        let pair = (0..12).map(|s| s / 2).collect();
        (usage, sample, group, pair)
    }

    /// Pairing finds a small consistent shift that the unpaired test misses.
    #[test]
    fn pairs_are_compared_within_themselves() {
        let (usage, sample, group, pair) = paired();
        let run = |p| usage_test(usage.as_ref(), &sample, &group, p, None).unwrap();
        let res = run(Some(pair.as_slice()));
        // every donor moves the same way: 2 of the 64 sign flips
        for j in 0..2 {
            assert_relative_eq!(res.pval[j], 2.0 / 64.0, epsilon = 1e-12);
            assert_relative_eq!(res.pval_perm[j], 2.0 / 64.0, epsilon = 1e-12);
        }
        assert_relative_eq!(res.mean_b[0] - res.mean_a[0], 0.015, epsilon = 1e-12);
        assert!(run(None).pval[0] > 0.5);
    }

    /// Incomplete, crossed and too few pairs are errors.
    #[test]
    fn bad_pairs_are_refused() {
        let (usage, sample, group, pair) = paired();
        let run = |p: &[usize]| usage_test(usage.as_ref(), &sample, &group, Some(p), None);
        // two samples of one group in a pair
        let mut crossed = pair.clone();
        crossed.swap(1, 2);
        assert!(run(&crossed).is_err());
        assert!(run(&pair[..11]).is_err());
        // five pairs cannot reach p < 0.05
        assert!(
            usage_test(
                usage.as_ref().subcols(0, 10),
                &sample[..10],
                &group[..10],
                Some(&pair[..10]),
                None
            )
            .is_err()
        );
    }

    /// Means that differ only in the last bits rank as ties.
    #[test]
    fn identical_samples_are_tied_whatever_their_cell_numbers() {
        // every cell holds the same usage, group 1 has more cells per sample
        let sample: Vec<usize> = (0..12)
            .flat_map(|s| vec![s; if s < 6 { 3 } else { 7 }])
            .collect();
        let usage = Mat::from_fn(2, sample.len(), |r, _| if r == 0 { 0.1 } else { 0.9 });
        let group: Vec<usize> = (0..12).map(|s| s / 6).collect();
        let pair: Vec<usize> = (0..12).map(|s| s % 6).collect();
        for p in [None, Some(pair.as_slice())] {
            let res = usage_test(usage.as_ref(), &sample, &group, p, None).unwrap();
            assert_eq!(res.pval, vec![1.0, 1.0]);
        }
    }
}
