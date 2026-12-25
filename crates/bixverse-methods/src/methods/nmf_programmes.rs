//! Comparing the programmes of several NMF fits: matching two sets of spectra
//! and building meta-programmes across samples.
//!
//! The meta-programmes follow Gavish et al.: programmes are sets of top genes,
//! compared by the number of genes they share. The reference is the
//! `Generate_Meta_Programs.R` script of `tiroshlab/3ca` (MIT, notice below
//! the imports). One deviation: ties between equally connected seed
//! programmes go to the first one in the input, where the script orders them by
//! a dendrogram.

use faer::{Mat, MatRef};
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::methods::coremo::intersection_size_sorted;
use crate::prelude::*;
use bixverse_core::core::base::cors_similarity::cor_two_matrices;
use bixverse_core::core::math::vector_helpers::top_n;

// Meta-programmes: ported from tiroshlab/3ca, MIT License, Copyright (c) 2022
// Tirosh Lab
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions: The above copyright
// notice and this permission notice shall be included in all copies or
// substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS",
// WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
// TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
// NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
// FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
// TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR
// THE USE OR OTHER DEALINGS IN THE SOFTWARE.

////////////
// Consts //
////////////

/// Smallest correlation at which two programmes are paired. A constant column
/// keeps only the rounding noise of its mean, which correlates this close to 0.
const MIN_PAIR_SIMILARITY: f64 = 1e-12;

/// Largest score of a dead programme relative to the largest one of its sample.
/// An unused programme scores zero up to rounding.
const DEAD_SCORE_RATIO: f64 = 1e-12;

////////////
// Params //
////////////

/// Parameters of [meta_programmes]. The overlaps are numbers of shared genes
/// and only make sense relative to `n_top_genes`.
#[derive(Clone, Copy, Debug)]
pub struct MetaProgrammeParams {
    /// Genes that define a programme and a meta-programme.
    pub n_top_genes: usize,
    /// A programme is kept if another one of the same sample shares at least
    /// this many genes (it recurs across ranks).
    pub intra_min: usize,
    /// Within a sample, a programme sharing more than this with an already kept
    /// one is redundant.
    pub intra_max: usize,
    /// A programme is kept if one of another sample shares at least this many.
    pub inter_min: usize,
    /// Overlap that counts as a link when picking a seed and when a programme
    /// joins a cluster.
    pub min_overlap: usize,
    /// A seed needs more links than this to start a cluster.
    pub min_group_size: usize,
}

impl MetaProgrammeParams {
    /// Build the parameters.
    ///
    /// ### Params
    ///
    /// * `n_top_genes` - Genes per programme.
    /// * `intra_min` - Recurrence within the sample.
    /// * `intra_max` - Redundancy within the sample.
    /// * `inter_min` - Recurrence in another sample.
    /// * `min_overlap` - Overlap that links two programmes.
    /// * `min_group_size` - Links a seed must exceed.
    ///
    /// ### Returns
    ///
    /// The parameter set.
    pub fn new(
        n_top_genes: usize,
        intra_min: usize,
        intra_max: usize,
        inter_min: usize,
        min_overlap: usize,
        min_group_size: usize,
    ) -> Self {
        Self {
            n_top_genes,
            intra_min,
            intra_max,
            inter_min,
            min_overlap,
            min_group_size,
        }
    }
}

impl Default for MetaProgrammeParams {
    /// The values of the reference script.
    ///
    /// ### Returns
    ///
    /// The defaults.
    fn default() -> Self {
        Self::new(50, 35, 10, 10, 10, 5)
    }
}

/////////////
// Results //
/////////////

/// Result of [match_programmes].
#[derive(Clone, Debug)]
pub struct ProgrammeMatches {
    /// Pearson correlation of every programme of `a` with every one of `b`.
    pub similarity: Mat<f64>,
    /// Reciprocal best hits `(column of a, column of b)` with a correlation
    /// above [MIN_PAIR_SIMILARITY], in the order of `a`.
    pub pairs: Vec<(usize, usize)>,
}

/// Result of [meta_programmes]. Programmes are numbered sample by sample,
/// column by column, over the whole input.
#[derive(Clone, Debug)]
pub struct MetaProgrammes {
    /// Whether the programme passed the three filters.
    pub selected: Vec<bool>,
    /// Meta-programme of the programme, if it joined one.
    pub label: Vec<Option<usize>>,
    /// Genes of every meta-programme, most shared first.
    pub genes: Vec<Vec<usize>>,
}

/////////////
// Helpers //
/////////////

/// Position of the largest value, the first one on a tie.
///
/// ### Params
///
/// * `values` - Values in order of preference.
///
/// ### Returns
///
/// The position, or `None` for an empty iterator.
fn first_max<T: PartialOrd + Copy>(values: impl Iterator<Item = T>) -> Option<usize> {
    let mut best: Option<(usize, T)> = None;
    for (i, v) in values.enumerate() {
        if best.is_none_or(|(_, b)| v > b) {
            best = Some((i, v));
        }
    }
    best.map(|(i, _)| i)
}

/// An `InvalidArgument` of the core crate as a methods error.
///
/// ### Params
///
/// * `msg` - What is wrong.
///
/// ### Returns
///
/// The error.
pub(super) fn invalid(msg: &str) -> MethodsErrors {
    CoreErrors::InvalidArgument(msg.into()).into()
}

/// Genes of a growing cluster: most shared first, ties at the cut by the best
/// score any member gives the gene.
///
/// ### Params
///
/// * `counts` - In how many members every gene occurs.
/// * `top` - Genes to keep.
/// * `best_score` - Highest score of a gene over the members.
///
/// ### Returns
///
/// The genes, at most `top`.
fn consensus_genes(
    counts: &FxHashMap<usize, usize>,
    top: usize,
    best_score: impl Fn(usize) -> f64,
) -> Vec<usize> {
    let mut ranked: Vec<(usize, usize)> = counts.iter().map(|(&g, &n)| (g, n)).collect();
    ranked.sort_unstable_by_key(|&(g, n)| (std::cmp::Reverse(n), g));
    if ranked.len() <= top {
        return ranked.into_iter().map(|(g, _)| g).collect();
    }
    let cut = ranked[top - 1].1;
    let above = ranked.partition_point(|&(_, n)| n > cut);
    let tied = ranked[above..].partition_point(|&(_, n)| n == cut);
    let mut border: Vec<(f64, usize)> = ranked[above..above + tied]
        .iter()
        .map(|&(g, _)| (best_score(g), g))
        .collect();
    border.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    ranked[..above]
        .iter()
        .map(|&(g, _)| g)
        .chain(border.into_iter().map(|(_, g)| g))
        .take(top)
        .collect()
}

////////////////////
// match_programmes //
////////////////////

/// Match the programmes of two fits on shared genes.
///
/// ### Params
///
/// * `a` - Spectra or gene scores, `genes x k_a`.
/// * `b` - The same genes in the same order, `genes x k_b`.
///
/// ### Returns
///
/// The [ProgrammeMatches], or an error if the gene numbers differ, there are
/// fewer than two genes or a value is not finite. A constant column correlates
/// 0 up to rounding and is never paired.
pub fn match_programmes(a: MatRef<f64>, b: MatRef<f64>) -> Result<ProgrammeMatches, MethodsErrors> {
    if a.nrows() != b.nrows() || a.nrows() < 2 {
        return Err(invalid(
            "match_programmes needs the same two or more genes in both",
        ));
    }
    if !a.is_all_finite() || !b.is_all_finite() {
        return Err(invalid("programme values must be finite"));
    }
    let similarity = cor_two_matrices(&a, &b, false);
    let pairs = (0..a.ncols())
        .filter_map(|i| {
            let j = first_max((0..b.ncols()).map(|j| similarity[(i, j)]))?;
            let back = first_max((0..a.ncols()).map(|x| similarity[(x, j)]))?;
            (back == i && similarity[(i, j)] > MIN_PAIR_SIMILARITY).then_some((i, j))
        })
        .collect();
    Ok(ProgrammeMatches { similarity, pairs })
}

///////////////////
// meta_programmes //
///////////////////

/// Meta-programmes across samples, after Gavish et al.
///
/// Every sample brings the programmes of one or several ranks as columns of one
/// matrix. A programme is its `n_top_genes` highest scoring genes. Programmes
/// are filtered (recurring within the sample, not redundant there, seen in
/// another sample) and the survivors clustered greedily: the seed with most
/// links starts a cluster, which takes in the best overlapping programme while
/// the overlap is large enough, redefining its genes by frequency each time.
///
/// ### Params
///
/// * `scores` - One `genes x programmes` matrix per sample, on the same genes.
/// * `params` - Optional [MetaProgrammeParams].
///
/// ### Returns
///
/// The [MetaProgrammes], or an error for fewer than two samples, gene numbers
/// that differ, fewer genes than `n_top_genes` or a non-finite score.
///
/// ### References
///
/// Gavish et al., Nature, 2023.
pub fn meta_programmes(
    scores: &[MatRef<f64>],
    params: Option<MetaProgrammeParams>,
) -> Result<MetaProgrammes, MethodsErrors> {
    let p = params.unwrap_or_default();
    if scores.len() < 2 {
        return Err(invalid("meta_programmes needs at least two samples"));
    }
    let n_genes = scores[0].nrows();
    if p.n_top_genes == 0 || p.n_top_genes > n_genes {
        return Err(invalid(
            "n_top_genes must be between 1 and the number of genes",
        ));
    }
    if scores
        .iter()
        .any(|m| m.nrows() != n_genes || !m.is_all_finite())
    {
        return Err(invalid(
            "every sample needs finite scores on the same genes",
        ));
    }

    // programmes numbered over all samples
    let index: Vec<(usize, usize)> = scores
        .iter()
        .enumerate()
        .flat_map(|(s, m)| (0..m.ncols()).map(move |c| (s, c)))
        .collect();
    // largest score of every sample, the yardstick for a dead programme
    let scale: Vec<f64> = scores.iter().map(|m| m.norm_max()).collect();
    // sorted gene indices, as the intersection wants them
    let tops: Vec<Vec<usize>> = index
        .par_iter()
        .map(|&(s, c)| {
            let column: Vec<f64> = (0..n_genes).map(|g| scores[s][(g, c)]).collect();
            // a dead programme has no genes
            if column
                .iter()
                .all(|v| v.abs() <= DEAD_SCORE_RATIO * scale[s])
            {
                return Vec::new();
            }
            let mut top = top_n(&column, p.n_top_genes);
            top.sort_unstable();
            top
        })
        .collect();
    let overlap = |a: usize, b: usize| intersection_size_sorted(&tops[a], &tops[b]);
    let sample = |i: usize| index[i].0;

    // recurring within its sample; `intra_min` 0 asks for no recurrence at all
    let robust: Vec<usize> = (0..index.len())
        .into_par_iter()
        .filter(|&i| {
            p.intra_min == 0
                || (0..index.len())
                    .any(|j| j != i && sample(j) == sample(i) && overlap(i, j) >= p.intra_min)
        })
        .collect();

    // seen in another sample, then thinned within the sample, best seen first
    let mut selected = vec![false; index.len()];
    for s in 0..scores.len() {
        let mut candidates: Vec<(usize, usize)> = robust
            .par_iter()
            .filter(|&&i| sample(i) == s)
            .map(|&i| {
                let others = robust.iter().filter(|&&j| sample(j) != s);
                (i, others.map(|&j| overlap(i, j)).max().unwrap_or(0))
            })
            .filter(|&(_, best)| best >= p.inter_min)
            .collect();
        candidates.sort_by_key(|&(_, best)| std::cmp::Reverse(best));
        let mut kept: Vec<usize> = Vec::new();
        for (i, _) in candidates {
            if kept.iter().all(|&j| overlap(i, j) <= p.intra_max) {
                kept.push(i);
                selected[i] = true;
            }
        }
    }

    // greedy clustering
    let mut remaining: Vec<usize> = (0..index.len()).filter(|&i| selected[i]).collect();
    let mut label = vec![None; index.len()];
    let mut genes: Vec<Vec<usize>> = Vec::new();
    while !remaining.is_empty() {
        let links: Vec<usize> = remaining
            .par_iter()
            .map(|&i| {
                remaining
                    .iter()
                    .filter(|&&j| j != i && overlap(i, j) >= p.min_overlap)
                    .count()
            })
            .collect();
        let Some(at) = first_max(links.iter().copied()) else {
            break;
        };
        if links[at] <= p.min_group_size {
            break;
        }

        let seed = remaining.remove(at);
        let mut members = vec![seed];
        // the cluster's genes, most shared first, and the same sorted by index
        let mut ordered = tops[seed].clone();
        let mut programme = ordered.clone();
        let mut counts: FxHashMap<usize, usize> = programme.iter().map(|&g| (g, 1)).collect();
        loop {
            let shared = |i: usize| intersection_size_sorted(&programme, &tops[i]);
            let Some(best) = first_max(remaining.iter().map(|&i| shared(i))) else {
                break;
            };
            if shared(remaining[best]) < p.min_overlap {
                break;
            }
            let next = remaining.remove(best);
            members.push(next);
            for &g in &tops[next] {
                *counts.entry(g).or_insert(0) += 1;
            }
            ordered = consensus_genes(&counts, p.n_top_genes, |g| {
                members
                    .iter()
                    .map(|&i| scores[index[i].0][(g, index[i].1)])
                    .fold(f64::NEG_INFINITY, f64::max)
            });
            programme.clone_from(&ordered);
            programme.sort_unstable();
        }

        for i in members {
            label[i] = Some(genes.len());
        }
        genes.push(ordered);
    }

    Ok(MetaProgrammes {
        selected,
        label,
        genes,
    })
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    /// A `genes x programmes` matrix in which each programme scores its genes
    /// by the order they are listed in.
    ///
    /// ### Params
    ///
    /// * `n_genes` - Rows of the matrix.
    /// * `programmes` - Genes of each programme, highest scoring first.
    ///
    /// ### Returns
    ///
    /// The `n_genes x programmes.len()` scores.
    fn scores(n_genes: usize, programmes: &[Vec<usize>]) -> Mat<f64> {
        let mut m = Mat::<f64>::zeros(n_genes, programmes.len());
        for (c, genes) in programmes.iter().enumerate() {
            for (rank, &g) in genes.iter().enumerate() {
                m[(g, c)] = 100.0 - rank as f64;
            }
        }
        m
    }

    /// Shuffled columns find each other, a negated and a constant one stay
    /// alone.
    #[test]
    fn matching_recovers_a_permutation_and_ignores_anticorrelation() {
        let a = Mat::from_fn(20, 3, |i, j| ((i * (j + 3)) % 11) as f64);
        // b holds a's columns 2 and 0, the negative of column 1 and a constant
        let b = Mat::from_fn(20, 4, |i, j| match j {
            0 => 2.0 * a[(i, 2)] + 1.0,
            1 => -a[(i, 1)],
            2 => a[(i, 0)],
            _ => 5.0,
        });
        let res = match_programmes(a.as_ref(), b.as_ref()).unwrap();
        assert_eq!(res.pairs, vec![(0, 2), (2, 0)]);
        assert_relative_eq!(res.similarity[(2, 0)], 1.0, epsilon = 1e-12);
        assert_relative_eq!(res.similarity[(1, 1)], -1.0, epsilon = 1e-12);
        assert_eq!(res.similarity[(0, 3)], 0.0);
    }

    /// The rounding noise of a constant column is no similarity.
    #[test]
    fn constant_columns_are_not_paired_with_each_other() {
        // the mean of twenty times 0.1 is not exactly 0.1, so the centred
        // column is rounding noise that correlates positively with itself
        let a = Mat::from_fn(20, 1, |_, _| 0.1);
        let res = match_programmes(a.as_ref(), a.as_ref()).unwrap();
        assert!(res.pairs.is_empty(), "{}", res.similarity[(0, 0)]);
    }

    /// Two fits on different numbers of genes cannot be compared.
    #[test]
    fn matching_refuses_different_gene_numbers() {
        let a = Mat::<f64>::zeros(5, 2);
        let b = Mat::<f64>::zeros(6, 2);
        assert!(match_programmes(a.as_ref(), b.as_ref()).is_err());
    }

    /// Three samples sharing programmes A (genes 0..10) and B (10..20), each
    /// found at two ranks, plus one programme of its own.
    ///
    /// ### Returns
    ///
    /// One `60 x 5` score matrix per sample.
    fn planted() -> Vec<Mat<f64>> {
        (0..3)
            .map(|s| {
                let a: Vec<usize> = (0..10).collect();
                let b: Vec<usize> = (10..20).collect();
                let own: Vec<usize> = (20 + 10 * s..30 + 10 * s).collect();
                scores(60, &[a.clone(), a, b.clone(), b, own])
            })
            .collect()
    }

    /// Thresholds scaled down to programmes of ten genes.
    ///
    /// ### Returns
    ///
    /// The parameters, ready to pass to [meta_programmes].
    fn small_params() -> Option<MetaProgrammeParams> {
        Some(MetaProgrammeParams::new(10, 7, 2, 2, 2, 1))
    }

    /// The filters drop duplicates and private programmes, the clustering finds
    /// A and B.
    #[test]
    fn planted_programmes_are_filtered_and_clustered() {
        let owned = planted();
        let views: Vec<MatRef<f64>> = owned.iter().map(|m| m.as_ref()).collect();
        let res = meta_programmes(&views, small_params()).unwrap();

        // one of each duplicate survives, the private programme does not
        let kept = [true, false, true, false, false];
        assert_eq!(res.selected, [kept, kept, kept].concat());
        assert_eq!(res.genes.len(), 2);
        for s in 0..3 {
            assert_eq!(res.label[5 * s], res.label[0]);
            assert_eq!(res.label[5 * s + 2], res.label[2]);
            assert_eq!(res.label[5 * s + 4], None);
        }
        let mut first = res.genes[res.label[0].unwrap()].clone();
        first.sort_unstable();
        assert_eq!(first, (0..10).collect::<Vec<_>>());
    }

    /// The score decides which of several equally shared genes makes the cut.
    #[test]
    fn a_tie_at_the_last_gene_goes_to_the_highest_score() {
        // genes 0 and 1 are shared by all three, the third gene by none of them
        // twice; gene 4 carries the highest score among the three candidates
        let mut owned: Vec<Mat<f64>> = [2, 3, 4]
            .iter()
            .map(|&g| {
                let p = vec![0, 1, g];
                scores(8, &[p.clone(), p])
            })
            .collect();
        for c in 0..2 {
            owned[2][(4, c)] = 99.5;
        }
        let views: Vec<MatRef<f64>> = owned.iter().map(|m| m.as_ref()).collect();
        let params = Some(MetaProgrammeParams::new(3, 3, 0, 2, 2, 1));
        let res = meta_programmes(&views, params).unwrap();
        assert_eq!(res.genes, vec![vec![0, 1, 4]]);
    }

    /// One sample, unequal gene numbers and more top genes than genes are
    /// errors.
    #[test]
    fn meta_programmes_refuse_bad_inputs() {
        let owned = planted();
        let views: Vec<MatRef<f64>> = owned.iter().map(|m| m.as_ref()).collect();
        assert!(meta_programmes(&views[..1], small_params()).is_err());
        let short = Mat::<f64>::zeros(8, 2);
        assert!(meta_programmes(&[views[0], short.as_ref()], small_params()).is_err());
        // more genes per programme than there are
        let params = Some(MetaProgrammeParams::new(61, 7, 2, 2, 2, 1));
        assert!(meta_programmes(&views, params).is_err());
    }

    /// With one rank per sample no programme can recur, so 0 switches that
    /// filter off.
    #[test]
    fn intra_min_zero_keeps_the_only_programme_of_a_sample() {
        let owned: Vec<Mat<f64>> = (0..3).map(|_| scores(60, &[(0..10).collect()])).collect();
        let views: Vec<MatRef<f64>> = owned.iter().map(|m| m.as_ref()).collect();
        let params = Some(MetaProgrammeParams::new(10, 0, 2, 2, 2, 1));
        let res = meta_programmes(&views, params).unwrap();
        assert_eq!(res.selected, [true; 3]);
        assert_eq!(res.genes.len(), 1);
    }

    /// Dead programmes neither overlap nor cluster.
    #[test]
    fn a_programme_scoring_nothing_has_no_genes() {
        // one real programme and one dead one, zero up to rounding noise
        let owned: Vec<Mat<f64>> = (0..3)
            .map(|_| {
                let mut m = scores(60, &[(0..10).collect(), Vec::new()]);
                for g in 40..50 {
                    m[(g, 1)] = 1e-18;
                }
                m
            })
            .collect();
        let views: Vec<MatRef<f64>> = owned.iter().map(|m| m.as_ref()).collect();
        let params = Some(MetaProgrammeParams::new(10, 0, 2, 2, 2, 1));
        let res = meta_programmes(&views, params).unwrap();
        assert_eq!(res.genes.len(), 1);
        assert_eq!(res.selected, [true, false].repeat(3));
    }
}
