//! Differential gene expression for single cell via Mann Whitney U and AUCell
//! type enrichment of a bag of genes, see Aibar, et al., Nat Methods,
//! 2017.
//!
//! The Mann-Whitney path also reports the AUROC, which is the same U statistic
//! divided by `n1 * n2`. The two-group test reads cells. The multi-group entry
//! points, one-vs-rest for every group and one-vs-many marker discovery with
//! scran `scoreMarkers` style summaries, stream the gene store once instead
//! and get every comparison out of one sort per gene.

use rayon::prelude::*;
use serde::{Deserialize, Deserializer, de::Error as _};
use std::time::Instant;

use crate::prelude::*;
use crate::sc_analysis::fast_ranking::{
    GeneGroupStats, NO_GROUP, pack_two_group, rank_cell_into, rank_sum_two_groups, split_by_offsets,
};
use crate::sc_analysis::ucell::{check_gene_indices, signed_delta};
use crate::sc_analysis::vision::SignatureGenes;
use bixverse_core::core::math::stats::{p_adjust_fdr, z_scores_to_pval};

/////////
// DGE //
/////////

////////////////
// Structures //
////////////////

/// Structure to store the Mann Whitney U-based DGE results in
///
/// Every vector except `genes_to_keep` has one entry per *kept* gene, in
/// increasing original gene index. `genes_to_keep` spans the full gene
/// universe and is the mask that maps the results back onto it.
#[derive(Clone, Debug)]
pub struct DgeMannWhitneyRes {
    /// The calculated LFCs
    pub lfc: Vec<f32>,
    /// AUROC of group 1 against group 2, from the same rank sums as the
    /// Z-scores. `0.5` means no separation, `1.0` that every group 1 cell sits
    /// above every group 2 cell.
    pub auroc: Vec<f32>,
    /// Proportions of cells in group 1 expressing the gene.
    pub prop1: Vec<f32>,
    /// Proportions of cells in group 2 expressing the gene.
    pub prop2: Vec<f32>,
    /// The Z-scores based on the Mann-Whitney U test.
    pub z_scores: Vec<f64>,
    /// The p-values from the Mann-Whitney U test.
    pub p_vals: Vec<f64>,
    /// FDR values given the p-values.
    pub fdr: Vec<f64>,
    /// Boolean indicating if the gene was included in the analysis, i.e.,
    /// passed the proportion thresholds.
    pub genes_to_keep: Vec<bool>,
}

/// Structure to store one-vs-many AUROC DGE results in
///
/// Per-comparison fields hold one inner vector per comparison group, in the
/// order the groups were supplied. Every inner vector, and every summary
/// vector, has one entry per kept gene. `genes_to_keep` spans the full gene
/// universe, as in [DgeMannWhitneyRes].
#[derive(Clone, Debug)]
pub struct DgeAurocMultiRes {
    /// AUROC of the reference against each comparison group.
    pub auroc: Vec<Vec<f32>>,
    /// LFC of the reference against each comparison group.
    pub lfc: Vec<Vec<f32>>,
    /// Proportion of cells expressing the gene in each comparison group.
    pub prop_other: Vec<Vec<f32>>,
    /// Mann-Whitney Z-scores per comparison.
    pub z_scores: Vec<Vec<f64>>,
    /// P-values per comparison.
    pub p_vals: Vec<Vec<f64>>,
    /// FDR per comparison, over the kept gene set.
    pub fdr: Vec<Vec<f64>>,
    /// Proportion of reference cells expressing the gene.
    pub prop_ref: Vec<f32>,
    /// Median AUROC across comparisons. The statistic to sort markers on: it
    /// survives a single closely related rival, which `min_auroc` does not.
    pub median_auroc: Vec<f32>,
    /// Worst AUROC across comparisons, i.e. scran's `min.AUC`. Use it when the
    /// marker has to beat every rival unambiguously.
    pub min_auroc: Vec<f32>,
    /// Mean AUROC across comparisons.
    pub mean_auroc: Vec<f32>,
    /// Best AUROC across comparisons.
    pub max_auroc: Vec<f32>,
    /// Index of the comparison group achieving `min_auroc`, i.e. the rival the
    /// gene struggles hardest to separate the reference from.
    pub worst_comparison: Vec<usize>,
    /// Best rank the gene achieves in any single comparison when genes are
    /// ordered by descending AUROC. `1` means it is the single best
    /// discriminator against at least one rival.
    pub min_rank: Vec<usize>,
    /// Simes-combined p-value across comparisons, the "any" criterion.
    pub simes_p: Vec<f64>,
    /// FDR over `simes_p`.
    pub simes_fdr: Vec<f64>,
    /// Largest p-value across comparisons, the intersection-union test, i.e.
    /// the "all" criterion.
    pub max_p: Vec<f64>,
    /// FDR over `max_p`.
    pub max_p_fdr: Vec<f64>,
    /// Boolean indicating if the gene was included in the analysis, i.e.,
    /// passed the proportion thresholds in at least one group.
    pub genes_to_keep: Vec<bool>,
}

/////////////
// Helpers //
/////////////

/// Calculates the AUROC and the Mann Whitney Z-score
///
/// Both fall out of the same U statistic. The two-group path derives it from
/// the rank sums of its packed per-gene pass, the gene-wise scans read
/// it straight off [GeneGroupStats].
///
/// With `tie_correct`, the variance carries the standard tie correction
/// `var = (n1 n2 / 12) * ((n + 1) - S / (n (n - 1)))` with `S = sum(t^3 - t)`.
/// This matters a great deal here: the data is log-normalised counts, so the
/// implicit-zero block alone drops the variance by an order of magnitude on a
/// sparsely detected gene, and small integer counts collapse plenty of the non-zero
/// values into ties on top of that.
///
/// One consequence worth knowing: with the correction in place, AUROC and the
/// Z-score are no longer rank-equivalent. Two genes with identical AUROC get
/// different Z-scores depending on their tie structure, so sorting by effect
/// size and sorting by significance will disagree.
///
/// No continuity correction, matching scran. It is irrelevant beyond a few
/// hundred cells.
///
/// ### Params
///
/// * `u1` - Mann-Whitney U of group 1, ties counting a half.
/// * `tie_term` - `sum(t^3 - t)` over the gene's tie groups.
/// * `n1` - Number of cells in group 1.
/// * `n2` - Number of cells in group 2.
/// * `tie_correct` - Whether to apply the tie correction.
///
/// ### Returns
///
/// A tuple of `(AUROC of group 1, Z-score)`. A degenerate gene,
/// i.e. one constant across both groups, yields `(0.5, 0.0)` rather than a NaN;
/// an empty group yields `(NaN, 0.0)`.
fn mann_whitney_stats(
    u1: f64,
    tie_term: f64,
    n1: usize,
    n2: usize,
    tie_correct: bool,
) -> (f32, f64) {
    if n1 == 0 || n2 == 0 {
        return (f32::NAN, 0.0);
    }

    let n1 = n1 as f64;
    let n2 = n2 as f64;
    let n = n1 + n2;

    let auroc = (u1 / (n1 * n2)) as f32;

    if n < 2.0 {
        return (auroc, 0.0);
    }

    let tie_term = if tie_correct { tie_term } else { 0.0 };
    let variance = (n1 * n2 / 12.0) * ((n + 1.0) - tie_term / (n * (n - 1.0)));

    // Hits whenever a gene is constant across both groups, which the shared
    // gene filter in the one-vs-many path guarantees will happen
    let z = if variance <= 0.0 {
        0.0
    } else {
        (u1 - n1 * n2 / 2.0) / variance.sqrt()
    };

    (auroc, z)
}

/// Cells decoded per batch by the two-group test.
///
/// Each pass holds one batch as a norm-only CSR (8 bytes per non-zero) on top
/// of the packed entries. A power of two, as every cell batch: cells go by
/// count, since non-zeros per cell vary far less than per gene.
const TWO_GROUP_CELL_BATCH: usize = 1 << 16;

/// Gene pieces per rayon thread when filling the packed entries.
///
/// Each piece owns a contiguous run of kept genes and scans every row of the
/// batch for them. More pieces balance the dense genes better; each piece
/// pays two binary searches per row.
const FILL_PIECES_PER_THREAD: usize = 4;

/// Per-gene sums of the normalised values and non-zero counts over a set of
/// cells.
///
/// Reads the cells in batches of `batch` as norm-only CSR, so the peak is one
/// batch.
///
/// ### Params
///
/// * `reader` - Reader over the cell-based store
/// * `cells` - The cells
/// * `n_genes` - Genes in the store
/// * `batch` - Cells per read
///
/// ### Returns
///
/// `(sum, nnz)` per gene, the sums in `f64` as in the gene-wise scans.
fn group_sum_nnz<S: SingleCellReading>(
    reader: &S,
    cells: &[usize],
    n_genes: usize,
    batch: usize,
) -> Result<(Vec<f64>, Vec<u64>), ScErrors> {
    let mut sum = vec![0.0_f64; n_genes];
    let mut nnz = vec![0_u64; n_genes];
    let zeros = || (vec![0.0_f64; n_genes], vec![0_u64; n_genes]);

    for block in cells.chunks(batch) {
        let csr = reader.read_cells_sparse::<u32>(block, &DataLayerReturn::Norm)?;
        let norm = csr.data_2.as_deref().expect("norm layer requested");
        let rows_per_split = block.len().div_ceil(rayon::current_num_threads() * 4);

        let (s, c) = (0..block.len())
            .into_par_iter()
            .with_min_len(rows_per_split.max(1))
            .fold(zeros, |(mut s, mut c), row| {
                let range = csr.indptr[row] as usize..csr.indptr[row + 1] as usize;
                for (&gene, &value) in csr.indices[range.clone()].iter().zip(&norm[range]) {
                    s[gene as usize] += value as f64;
                    c[gene as usize] += 1;
                }
                (s, c)
            })
            .reduce(zeros, |(mut sa, mut ca), (sb, cb)| {
                sa.iter_mut().zip(&sb).for_each(|(a, b)| *a += b);
                ca.iter_mut().zip(&cb).for_each(|(a, b)| *a += b);
                (sa, ca)
            });

        sum.iter_mut().zip(&s).for_each(|(a, b)| *a += b);
        nnz.iter_mut().zip(&c).for_each(|(a, b)| *a += b);
    }

    Ok((sum, nnz))
}

/// Rank-sum statistics of two groups straight from the cell store.
///
/// The kept genes' non-zeros of both groups go into one flat buffer of packed
/// `u32` entries (value bits plus a group flag, see [pack_two_group]),
/// bucketed by gene: 4 bytes per kept non-zero, the only copy of the data.
/// The cells are read a second time in batches to fill it, the batch CSR
/// being the only other sizeable allocation. Each gene's bucket is then
/// ranked on its own, so neither the batch size nor the fill order changes a
/// result.
///
/// ### Params
///
/// * `reader` - Reader over the cell-based store
/// * `groups` - `(group 1, group 2)` cell indices
/// * `genes_kept` - Kept genes, ascending original indices
/// * `kept_nnz` - Non-zeros of both groups per kept gene
/// * `n_genes` - Genes in the store
/// * `batch` - Cells per read
///
/// ### Returns
///
/// One `(rank_sum_grp1, tie_term)` per kept gene.
fn two_group_rank_stats<S: SingleCellReading>(
    reader: &S,
    groups: (&[usize], &[usize]),
    genes_kept: &[usize],
    kept_nnz: &[usize],
    n_genes: usize,
    batch: usize,
) -> Result<Vec<(f64, f64)>, ScErrors> {
    let n_kept = genes_kept.len();
    if n_kept == 0 {
        return Ok(Vec::new());
    }
    let (n1, n2) = (groups.0.len(), groups.1.len());

    let mut offsets = Vec::with_capacity(n_kept + 1);
    offsets.push(0_usize);
    for &k in kept_nnz {
        offsets.push(offsets[offsets.len() - 1] + k);
    }
    let total = offsets[n_kept];

    let mut kept_idx = vec![u32::MAX; n_genes];
    for (k, &g) in genes_kept.iter().enumerate() {
        kept_idx[g] = k as u32;
    }

    let n_pieces = rayon::current_num_threads() * FILL_PIECES_PER_THREAD;
    let pieces = plan_nnz_ranges(kept_nnz, Some(total.div_ceil(n_pieces).max(1)));
    let piece_flat: Vec<usize> = std::iter::once(0)
        .chain(pieces.iter().map(|&(_, k1)| offsets[k1]))
        .collect();
    let piece_genes: Vec<usize> = std::iter::once(0)
        .chain(pieces.iter().map(|&(_, k1)| k1))
        .collect();

    let mut flat = vec![0_u32; total];
    let mut cursor: Vec<usize> = offsets[..n_kept].to_vec();

    for (cells, grp1) in [(groups.0, true), (groups.1, false)] {
        for block in cells.chunks(batch) {
            let csr = reader.read_cells_sparse::<u32>(block, &DataLayerReturn::Norm)?;
            let norm = csr.data_2.as_deref().expect("norm layer requested");
            // the packed entry keeps the group in the sign bit
            if !norm.par_iter().all(|&v| v >= 0.0) {
                return Err(CoreErrors::InvalidArgument(
                    "the two-group Wilcoxon needs non-negative normalised values".into(),
                )
                .into());
            }

            split_by_offsets(&mut flat, &piece_flat)
                .into_par_iter()
                .zip(split_by_offsets(&mut cursor, &piece_genes))
                .zip(pieces.par_iter())
                .for_each(|((flat_p, cur_p), &(k0, k1))| {
                    let base = offsets[k0];
                    let lo = genes_kept[k0] as u32;
                    let hi = genes_kept[k1 - 1] as u32 + 1;
                    for row in 0..block.len() {
                        let start = csr.indptr[row] as usize;
                        let idx = &csr.indices[start..csr.indptr[row + 1] as usize];
                        // gene indices ascend within a cell
                        let a = idx.partition_point(|&g| g < lo);
                        let z = a + idx[a..].partition_point(|&g| g < hi);
                        for i in start + a..start + z {
                            let k = kept_idx[csr.indices[i] as usize];
                            if k == u32::MAX {
                                continue;
                            }
                            let c = &mut cur_p[k as usize - k0];
                            flat_p[*c - base] = pack_two_group(norm[i], grp1);
                            *c += 1;
                        }
                    }
                });
        }
    }
    drop(cursor);

    Ok(split_by_offsets(&mut flat, &offsets)
        .into_par_iter()
        .map(|entries| rank_sum_two_groups(entries, n1, n1 + n2))
        .collect())
}

//////////
// Main //
//////////

/// Get differential expression based on Mann-Whitney
///
/// Reports the AUROC alongside the Z-score, since both derive from the same
/// rank sums. See `mann_whitney_stats` for the tie correction and why the two
/// do not order genes identically.
///
/// ### Params
///
/// * `reader` - Reader over the cell-based count store.
/// * `grp_1_indices` - The cell indices of group 1.
/// * `grp_2_indices` - The cell indices of group 2.
/// * `min_proportion` - The minimum proportion that a gene needs to be
///   expressed in at least one of the two groups.
/// * `alternative` - The test alternative. One of `"twosided"`, `"greater"`,
///   or `"less"`
/// * `tie_correct` - Whether to apply the tie correction to the variance.
///   `false` matches scanpy's `tie_correct=False`.
/// * `verbose` - If `0` -> silent or `1` for normal verbosity, `2` for detailed
///   verbosity.
///
/// ### Returns
///
/// The `DgeMannWhitneyRes` structure with results
pub fn calculate_dge_grps_mann_whitney<S: SingleCellReading>(
    reader: &S,
    grp_1_indices: &[usize],
    grp_2_indices: &[usize],
    min_proportion: f32,
    alternative: &str,
    tie_correct: bool,
    verbose: usize,
) -> Result<DgeMannWhitneyRes, ScErrors> {
    let verbosity = parse_verbosity_level(verbose);
    let no_genes = reader.dims().total_genes;
    let batch = TWO_GROUP_CELL_BATCH;

    let start_count = Instant::now();
    let (sum_1, nnz_1) = group_sum_nnz(reader, grp_1_indices, no_genes, batch)?;
    let (sum_2, nnz_2) = group_sum_nnz(reader, grp_2_indices, no_genes, batch)?;
    if verbosity.normal_verbosity() {
        println!("Counted expression per gene: {:.2?}", start_count.elapsed());
    }

    let n1 = grp_1_indices.len();
    let n2 = grp_2_indices.len();
    let mean = |sum: &[f64], n: usize| -> Vec<f64> { sum.iter().map(|&s| s / n as f64).collect() };
    let prop =
        |nnz: &[u64], n: usize| -> Vec<f32> { nnz.iter().map(|&c| c as f32 / n as f32).collect() };
    let (avg_exp_1, avg_exp_2) = (mean(&sum_1, n1), mean(&sum_2, n2));
    let (prop_1, prop_2) = (prop(&nnz_1, n1), prop(&nnz_2, n2));

    let genes_to_keep: Vec<bool> = prop_1
        .iter()
        .zip(prop_2.iter())
        .map(|(&p1, &p2)| p1 >= min_proportion || p2 >= min_proportion)
        .collect();

    let genes_kept: Vec<usize> = genes_to_keep
        .iter()
        .enumerate()
        .filter_map(|(i, &keep)| if keep { Some(i) } else { None })
        .collect();
    let kept_nnz: Vec<usize> = genes_kept
        .iter()
        .map(|&g| (nnz_1[g] + nnz_2[g]) as usize)
        .collect();

    let start_ranking = Instant::now();

    let rank_stats = two_group_rank_stats(
        reader,
        (grp_1_indices, grp_2_indices),
        &genes_kept,
        &kept_nnz,
        no_genes,
        batch,
    )?;

    let end_ranking = start_ranking.elapsed();

    if verbosity.normal_verbosity() {
        println!("Finished the ranking across cells: {:.2?}", end_ranking);
    }

    let start_calculations = Instant::now();

    let res: Vec<(f32, f32, f32, f32, f64)> = genes_kept
        .par_iter()
        .enumerate()
        .map(|(new_idx, &original_idx)| {
            let log_fc = (avg_exp_1[original_idx] - avg_exp_2[original_idx]) as f32;
            let prop1 = prop_1[original_idx];
            let prop2 = prop_2[original_idx];

            let (rank_sum, tie_term) = rank_stats[new_idx];
            let u1 = rank_sum - (n1 * (n1 + 1)) as f64 / 2.0;
            let (auroc, z) = mann_whitney_stats(u1, tie_term, n1, n2, tie_correct);

            (log_fc, auroc, prop1, prop2, z)
        })
        .collect();

    let mut log_fc = Vec::with_capacity(res.len());
    let mut auroc = Vec::with_capacity(res.len());
    let mut prop1 = Vec::with_capacity(res.len());
    let mut prop2 = Vec::with_capacity(res.len());
    let mut z_scores = Vec::with_capacity(res.len());

    for (log_fc_i, auroc_i, prop1_i, prop2_i, z_i) in res {
        log_fc.push(log_fc_i);
        auroc.push(auroc_i);
        prop1.push(prop1_i);
        prop2.push(prop2_i);
        z_scores.push(z_i);
    }

    let p_vals = z_scores_to_pval(&z_scores, alternative);
    let fdr = p_adjust_fdr(&p_vals);

    let end_calculations = start_calculations.elapsed();

    if verbosity.normal_verbosity() {
        println!("Finished DGE calculations: {:.2?}", end_calculations);
    }

    Ok(DgeMannWhitneyRes {
        lfc: log_fc,
        auroc,
        prop1,
        prop2,
        z_scores,
        p_vals,
        fdr,
        genes_to_keep,
    })
}

//////////////////
// One vs. many //
//////////////////

////////////////
// Structures //
////////////////

/// Per-gene summary across all comparisons, before transposing into
/// [DgeAurocMultiRes]'s column layout.
struct GeneSummary {
    /// Median AUROC across comparisons
    median_auroc: f32,
    /// Worst AUROC across comparisons
    min_auroc: f32,
    /// Mean AUROC across comparisons
    mean_auroc: f32,
    /// Best AUROC across comparisons
    max_auroc: f32,
    /// Comparison achieving `min_auroc`
    worst_comparison: usize,
    /// Best per-comparison AUROC rank the gene achieves anywhere
    min_rank: usize,
    /// Simes-combined p-value
    simes_p: f64,
    /// Largest p-value across comparisons
    max_p: f64,
}

/////////////
// Helpers //
/////////////

/// Median of a slice, taken by value
///
/// Uses `select_nth_unstable` rather than a full sort, and averages the two
/// central values for an even count.
///
/// ### Params
///
/// * `values` - The values to summarise. Reordered in place.
///
/// ### Returns
///
/// The median, or `NaN` for an empty slice.
fn median_in_place(values: &mut [f32]) -> f32 {
    let n = values.len();
    if n == 0 {
        return f32::NAN;
    }

    let mid = n / 2;
    let (lo, &mut upper, _) = values.select_nth_unstable_by(mid, f32::total_cmp);

    if n % 2 == 1 {
        upper
    } else {
        let lower = lo.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        (lower + upper) / 2.0
    }
}

/// Competition ranks by descending value
///
/// Rank 1 is the largest value. Tied values all take the block's lowest rank
/// and the following rank skips accordingly (`1, 2, 2, 4`), matching R's
/// `ties.method = "min"` and therefore scran's `computeMinRank`.
///
/// Midranks would be wrong here: the shared gene filter leaves a large block of
/// genes at an AUROC of exactly 0.5 in some comparisons, and averaging over
/// that block would push their rank up by half its size.
///
/// ### Params
///
/// * `values` - One value per gene.
///
/// ### Returns
///
/// The 1-based competition rank of each gene, in input order.
fn competition_ranks_desc(values: &[f32]) -> Vec<usize> {
    let n = values.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| values[b].total_cmp(&values[a]));

    let mut ranks = vec![0_usize; n];
    let mut i = 0;
    while i < n {
        let start = i;
        while i < n && values[order[i]] == values[order[start]] {
            i += 1;
        }
        for &idx in &order[start..i] {
            ranks[idx] = start + 1;
        }
    }

    ranks
}

/// Simes combination of p-values
///
/// `min_k (m / k) * p_(k)` over the ascending-sorted p-values. This is the
/// "any" criterion: it is small when the gene separates the reference from at
/// least one rival, and it is what scran's `combineMarkers` defaults to.
///
/// ### Params
///
/// * `p_vals` - The p-values to combine. Reordered in place.
///
/// ### Returns
///
/// The combined p-value. The `k = m` term is `max(p)`, so the result can never
/// exceed 1 on valid input; the clamp is defence against a caller passing
/// something that is not a p-value.
pub(crate) fn simes_combine(p_vals: &mut [f64]) -> f64 {
    let m = p_vals.len();
    if m == 0 {
        return f64::NAN;
    }

    p_vals.sort_unstable_by(f64::total_cmp);

    let combined = p_vals
        .iter()
        .enumerate()
        .map(|(k, &p)| (m as f64 / (k + 1) as f64) * p)
        .fold(f64::INFINITY, f64::min);

    combined.min(1.0)
}

/// Assemble one reference's [DgeAurocMultiRes] from its per-comparison columns
///
/// Computes the p-values and FDRs per comparison and the per-gene summaries
/// across comparisons.
///
/// ### Params
///
/// * `auroc` - AUROC per comparison, each over the kept genes.
/// * `lfc` - LFC per comparison.
/// * `z_scores` - Z-scores per comparison.
/// * `prop_ref` - Proportion of reference cells expressing each kept gene.
/// * `prop_other` - Proportion per comparison group.
/// * `alternative` - The test alternative.
/// * `genes_to_keep` - The gene mask over the full gene universe.
///
/// ### Returns
///
/// The finished [DgeAurocMultiRes].
fn build_auroc_multi_res(
    auroc: Vec<Vec<f32>>,
    lfc: Vec<Vec<f32>>,
    z_scores: Vec<Vec<f64>>,
    prop_ref: Vec<f32>,
    prop_other: Vec<Vec<f32>>,
    alternative: &str,
    genes_to_keep: Vec<bool>,
) -> DgeAurocMultiRes {
    let n_comparisons = auroc.len();
    let no_genes = prop_ref.len();

    if no_genes == 0 {
        return empty_auroc_multi_res(n_comparisons, genes_to_keep);
    }

    let p_vals: Vec<Vec<f64>> = z_scores
        .iter()
        .map(|z| z_scores_to_pval(z, alternative))
        .collect();
    let fdr: Vec<Vec<f64>> = p_vals.iter().map(|p| p_adjust_fdr(p)).collect();

    let per_comparison_ranks: Vec<Vec<usize>> = auroc
        .par_iter()
        .map(|a| competition_ranks_desc(a))
        .collect();

    let summaries: Vec<GeneSummary> = (0..no_genes)
        .into_par_iter()
        .map(|gene| {
            let mut gene_auroc: Vec<f32> = auroc.iter().map(|a| a[gene]).collect();
            let mut gene_p: Vec<f64> = p_vals.iter().map(|p| p[gene]).collect();

            let (worst_comparison, &min_auroc) = gene_auroc
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.total_cmp(b.1))
                .expect("at least one comparison group exists, checked on entry");
            let max_auroc = gene_auroc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mean_auroc =
                gene_auroc.iter().map(|&a| a as f64).sum::<f64>() / n_comparisons as f64;

            let min_rank = per_comparison_ranks
                .iter()
                .map(|r| r[gene])
                .min()
                .expect("at least one comparison group exists, checked on entry");

            let max_p = gene_p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let simes_p = simes_combine(&mut gene_p);

            // Takes &mut and reorders, so it goes last
            let median_auroc = median_in_place(&mut gene_auroc);

            GeneSummary {
                median_auroc,
                min_auroc,
                mean_auroc: mean_auroc as f32,
                max_auroc,
                worst_comparison,
                min_rank,
                simes_p,
                max_p,
            }
        })
        .collect();

    let mut median_auroc = Vec::with_capacity(no_genes);
    let mut min_auroc = Vec::with_capacity(no_genes);
    let mut mean_auroc = Vec::with_capacity(no_genes);
    let mut max_auroc = Vec::with_capacity(no_genes);
    let mut worst_comparison = Vec::with_capacity(no_genes);
    let mut min_rank = Vec::with_capacity(no_genes);
    let mut simes_p = Vec::with_capacity(no_genes);
    let mut max_p = Vec::with_capacity(no_genes);

    for summary in summaries {
        median_auroc.push(summary.median_auroc);
        min_auroc.push(summary.min_auroc);
        mean_auroc.push(summary.mean_auroc);
        max_auroc.push(summary.max_auroc);
        worst_comparison.push(summary.worst_comparison);
        min_rank.push(summary.min_rank);
        simes_p.push(summary.simes_p);
        max_p.push(summary.max_p);
    }

    let simes_fdr = p_adjust_fdr(&simes_p);
    let max_p_fdr = p_adjust_fdr(&max_p);

    DgeAurocMultiRes {
        auroc,
        lfc,
        prop_other,
        z_scores,
        p_vals,
        fdr,
        prop_ref,
        median_auroc,
        min_auroc,
        mean_auroc,
        max_auroc,
        worst_comparison,
        min_rank,
        simes_p,
        simes_fdr,
        max_p,
        max_p_fdr,
        genes_to_keep,
    }
}

/// Empty result for the case where no gene clears the proportion filter
///
/// ### Params
///
/// * `n_comparisons` - Number of comparison groups.
/// * `genes_to_keep` - The (all false) gene mask.
///
/// ### Returns
///
/// A [DgeAurocMultiRes] whose per-comparison vectors exist but hold no genes.
fn empty_auroc_multi_res(n_comparisons: usize, genes_to_keep: Vec<bool>) -> DgeAurocMultiRes {
    DgeAurocMultiRes {
        auroc: vec![Vec::new(); n_comparisons],
        lfc: vec![Vec::new(); n_comparisons],
        prop_other: vec![Vec::new(); n_comparisons],
        z_scores: vec![Vec::new(); n_comparisons],
        p_vals: vec![Vec::new(); n_comparisons],
        fdr: vec![Vec::new(); n_comparisons],
        prop_ref: Vec::new(),
        median_auroc: Vec::new(),
        min_auroc: Vec::new(),
        mean_auroc: Vec::new(),
        max_auroc: Vec::new(),
        worst_comparison: Vec::new(),
        min_rank: Vec::new(),
        simes_p: Vec::new(),
        simes_fdr: Vec::new(),
        max_p: Vec::new(),
        max_p_fdr: Vec::new(),
        genes_to_keep,
    }
}

///////////////////////
// Gene-wise scanner //
///////////////////////

/// Genes decoded per `read_gene_parallel` call in the likelihood-ratio scan.
///
/// Bounds the decoded chunks held at once; the per-gene work runs in parallel
/// within a block.
pub(crate) const GENE_CHUNK_SIZE: usize = 1_000;

/// Non-zeros decoded per batch in the Mann-Whitney gene-wise scans.
///
/// A batch is read norm-only (8 bytes per non-zero) and cut by
/// [plan_nnz_ranges] from the per-gene non-zeros, so on its own it does not
/// grow with the cell count, where a fixed gene count would on the dense
/// genes. [SCAN_GENES_PER_THREAD] can raise it.
const SCAN_GENE_BATCH_NNZ: usize = 1 << 24;

/// Genes per rayon thread every scan batch must be able to hold.
///
/// A gene is ranked and swept on one thread, so a batch of a handful of dense
/// genes leaves most threads idle; on a large store the nnz budget alone fits
/// only one or two of them. The budget is therefore raised to the summed nnz
/// of the `threads * SCAN_GENES_PER_THREAD` densest genes, which guarantees
/// that many genes per batch. That part of the batch does scale with the cell
/// count. Two per thread leaves enough slack for uneven gene sizes.
const SCAN_GENES_PER_THREAD: usize = 2;

/// Cell-to-group assignment for the gene-wise scans
pub(crate) struct GroupLayout {
    /// Group label per cell of the store, [NO_GROUP] outside every group
    pub(crate) lookup: Vec<u16>,
    /// Number of cells per group
    pub(crate) sizes: Vec<usize>,
}

/// Validate the cell groups and build the cell-to-group lookup
///
/// A cell present in two groups would contribute to both sides of a
/// comparison and quietly drag the AUROC toward 0.5, so it is rejected, and so
/// is a cell listed twice in one group.
///
/// ### Params
///
/// * `groups` - The cell indices of each group.
/// * `n_cells` - Total cells in the store.
///
/// ### Returns
///
/// The [GroupLayout].
pub(crate) fn build_group_layout(
    groups: &[Vec<usize>],
    n_cells: usize,
) -> Result<GroupLayout, ScErrors> {
    let n_groups = groups.len();
    if n_groups < 2 {
        return Err(ScErrors::DgeTooFewGroups { n_groups });
    }
    if n_groups >= NO_GROUP as usize {
        return Err(ScErrors::DgeTooManyGroups {
            n_groups,
            max: NO_GROUP as usize - 1,
        });
    }

    let mut lookup = vec![NO_GROUP; n_cells];
    for (group, cells) in groups.iter().enumerate() {
        if cells.is_empty() {
            return Err(ScErrors::DgeEmptyGroup { group });
        }
        for &cell in cells {
            if cell >= n_cells {
                return Err(ScErrors::DgeCellOutOfRange { cell, n_cells });
            }
            if lookup[cell] != NO_GROUP {
                return Err(ScErrors::DgeOverlappingGroups {
                    cell,
                    first: lookup[cell] as usize,
                    second: group,
                });
            }
            lookup[cell] = group as u16;
        }
    }

    Ok(GroupLayout {
        lookup,
        sizes: groups.iter().map(|g| g.len()).collect(),
    })
}

/// Stream the gene store once and hand every kept gene's statistics on
///
/// Reads genes in batches of about [SCAN_GENE_BATCH_NNZ] non-zeros, or the
/// nnz of the [SCAN_GENES_PER_THREAD] densest genes per thread if larger, norm
/// layer only. Within a batch, every gene is
/// gathered, filtered via `keep`, swept and reduced via `per_gene` in
/// parallel, each thread reusing one [GeneGroupStats] as scratch. The reduced
/// results are then handed to `consume` sequentially in gene order, so the
/// caller can push straight into its output columns.
///
/// ### Params
///
/// * `reader` - Reader over the gene-based store.
/// * `layout` - The cell groups.
/// * `keep` - Gene filter on the gathered counts, before the sort.
/// * `per_gene` - Reduction of a kept gene's swept statistics.
/// * `consume` - Sink for `(gene index, reduction)`, in gene order.
/// * `batch_nnz` - Non-zeros per batch before the per-thread floor,
///   [SCAN_GENE_BATCH_NNZ] outside tests.
/// * `verbosity` - Prints decile progress over the scanned genes at normal
///   verbosity or above.
///
/// ### Returns
///
/// The gene mask over the full gene universe.
fn scan_genes_by_group<S, T, K, F, C>(
    reader: &S,
    layout: &GroupLayout,
    keep: K,
    per_gene: F,
    mut consume: C,
    batch_nnz: usize,
    verbosity: Verbosity,
) -> Result<Vec<bool>, ScErrors>
where
    S: SingleCellReading,
    T: Send,
    K: Fn(&GeneGroupStats) -> bool + Sync,
    F: Fn(&GeneGroupStats) -> T + Sync,
    C: FnMut(usize, T),
{
    let n_genes = reader.dims().total_genes;
    let n_groups = layout.sizes.len();
    let gene_nnz = reader.get_all_gene_nnz()?;
    let mut genes_to_keep = Vec::with_capacity(n_genes);
    let start = Instant::now();
    let mut done = 0;

    // any window of `width` consecutive genes fits the budget, so every batch
    // but the last holds at least that many genes
    let width = rayon::current_num_threads() * SCAN_GENES_PER_THREAD;
    let mut densest = gene_nnz.clone();
    densest.sort_unstable_by(|a, b| b.cmp(a));
    let budget = batch_nnz.max(densest.iter().take(width).sum());

    for (g0, g1) in plan_nnz_ranges(&gene_nnz, Some(budget)) {
        if g0 == g1 {
            continue;
        }
        let block: Vec<usize> = (g0..g1).collect();
        let csc = reader.read_genes_sparse::<u32>(&block, None, &DataLayerReturn::Norm)?;
        let norm = csc.data_2.as_deref().expect("norm layer requested");

        let reduced: Vec<Option<T>> = (0..block.len())
            .into_par_iter()
            .map_init(
                || GeneGroupStats::new(n_groups),
                |stats, j| {
                    let range = csc.indptr[j] as usize..csc.indptr[j + 1] as usize;
                    stats.gather(&norm[range.clone()], &csc.indices[range], &layout.lookup);
                    if !keep(stats) {
                        return None;
                    }
                    stats.sweep(&layout.sizes);
                    Some(per_gene(stats))
                },
            )
            .collect();

        for (&gene, res) in block.iter().zip(reduced) {
            genes_to_keep.push(res.is_some());
            if let Some(res) = res {
                consume(gene, res);
            }
        }

        let prev = done;
        done += block.len();
        if verbosity.normal_verbosity() {
            report_decile_progress(done, prev, n_genes, "genes", start.elapsed());
        }
    }

    Ok(genes_to_keep)
}

/// One gene's one-vs-rest result for one arm: `(lfc, auroc, prop group,
/// prop rest, z)`.
type RestRow = (f32, f32, f32, f32, f64);

//////////
// Main //
//////////

/// Get one-vs-rest Mann-Whitney differential expression for every group
///
/// The marker table of a clustering: each group against all other grouped
/// cells pooled, in one pass over the gene store. U is additive over disjoint
/// groups, so every one-vs-rest statistic falls out of the pairwise sweep of
/// [GeneGroupStats], against the pooled tie structure of all grouped cells.
/// Peak memory is one gene batch, see `SCAN_GENE_BATCH_NNZ` and
/// `SCAN_GENES_PER_THREAD`.
///
/// Each arm filters on its own: a gene is tested for group `g` if it clears
/// `min_proportion` in `g` or in the rest, and the FDR is over that arm's
/// tested genes. That is exactly [calculate_dge_grps_mann_whitney] run on
/// `(g, rest)`, minus the repeated reads.
///
/// ### Params
///
/// * `reader` - Reader over the gene-based count store.
/// * `groups` - The cell indices of each group. Cells in no group are ignored.
/// * `min_proportion` - The minimum proportion that a gene needs to be
///   expressed in the group or in the rest.
/// * `alternative` - The test alternative. One of `"twosided"`, `"greater"`,
///   or `"less"`.
/// * `tie_correct` - Whether to apply the tie correction to the variance.
///   `false` matches scanpy's `tie_correct=False`.
/// * `verbose` - If `0` -> silent or `1` for normal verbosity, `2` for detailed
///   verbosity.
///
/// ### Returns
///
/// One [DgeMannWhitneyRes] per group, in input order. `prop1` is the group,
/// `prop2` the rest.
pub fn calculate_dge_one_vs_rest_mann_whitney<S: SingleCellReading>(
    reader: &S,
    groups: &[Vec<usize>],
    min_proportion: f32,
    alternative: &str,
    tie_correct: bool,
    verbose: usize,
) -> Result<Vec<DgeMannWhitneyRes>, ScErrors> {
    let verbosity = parse_verbosity_level(verbose);
    let header = reader.dims();
    let layout = build_group_layout(groups, header.total_cells)?;
    let n_groups = groups.len();
    let sizes = &layout.sizes;
    let n_total: usize = sizes.iter().sum();

    let start = Instant::now();

    let arm_props = |stats: &GeneGroupStats, g: usize| -> (f32, f32) {
        let nnz_total: u64 = stats.nnz.iter().sum();
        (
            stats.nnz[g] as f32 / sizes[g] as f32,
            (nnz_total - stats.nnz[g]) as f32 / (n_total - sizes[g]) as f32,
        )
    };
    let arm_kept = |(p1, p2): (f32, f32)| p1 >= min_proportion || p2 >= min_proportion;

    let keep = |stats: &GeneGroupStats| (0..n_groups).any(|g| arm_kept(arm_props(stats, g)));

    // one row per arm, None where the arm drops the gene
    let per_gene = |stats: &GeneGroupStats| -> Vec<Option<RestRow>> {
        let sum_total: f64 = stats.sum.iter().sum();
        let tie = stats.tie_pooled();

        (0..n_groups)
            .map(|g| {
                let props = arm_props(stats, g);
                if !arm_kept(props) {
                    return None;
                }
                let n_rest = n_total - sizes[g];
                let mean_grp = stats.sum[g] / sizes[g] as f64;
                let mean_rest = (sum_total - stats.sum[g]) / n_rest as f64;
                let (auroc, z) =
                    mann_whitney_stats(stats.u_rest(g), tie, sizes[g], n_rest, tie_correct);
                Some(((mean_grp - mean_rest) as f32, auroc, props.0, props.1, z))
            })
            .collect()
    };

    let mut arms: Vec<DgeMannWhitneyRes> = (0..n_groups)
        .map(|_| DgeMannWhitneyRes {
            lfc: Vec::new(),
            auroc: Vec::new(),
            prop1: Vec::new(),
            prop2: Vec::new(),
            z_scores: Vec::new(),
            p_vals: Vec::new(),
            fdr: Vec::new(),
            genes_to_keep: vec![false; header.total_genes],
        })
        .collect();

    scan_genes_by_group(
        reader,
        &layout,
        keep,
        per_gene,
        |gene, rows| {
            for (arm, row) in arms.iter_mut().zip(rows) {
                if let Some((lfc, auroc, prop1, prop2, z)) = row {
                    arm.lfc.push(lfc);
                    arm.auroc.push(auroc);
                    arm.prop1.push(prop1);
                    arm.prop2.push(prop2);
                    arm.z_scores.push(z);
                    arm.genes_to_keep[gene] = true;
                }
            }
        },
        SCAN_GENE_BATCH_NNZ,
        verbosity,
    )?;

    for arm in arms.iter_mut() {
        arm.p_vals = z_scores_to_pval(&arm.z_scores, alternative);
        arm.fdr = p_adjust_fdr(&arm.p_vals);
    }

    if verbosity.normal_verbosity() {
        println!(
            "One-vs-rest across {} groups: {:.2?}",
            n_groups,
            start.elapsed()
        );
    }

    Ok(arms)
}

/// Get one-vs-many AUROC-based differential expression
///
/// Scores each reference group against every other group separately and
/// summarises the results per gene. This is the marker question: a gene that
/// marks the reference has to hold up against every rival, which a single
/// pooled test cannot tell you because it is dominated by whichever rival
/// contributes the most cells.
///
/// AUROC rather than the p-value is what the summaries rank on. Group sizes
/// vary widely in practice, and p-values scale with `sqrt(n1 * n2)`, so a
/// large rival would otherwise crowd out a small one regardless of effect size.
///
/// Every reference arm comes out of one pass over the gene store: one sort per
/// gene gives all pairwise U statistics and tie terms, see [GeneGroupStats].
/// Peak memory is one gene batch (see `SCAN_GENE_BATCH_NNZ` and
/// `SCAN_GENES_PER_THREAD`) plus the results.
///
/// Genes are filtered once, globally: a gene is kept if it clears
/// `min_proportion` in any group. Since the rivals of every reference are all
/// the other groups, that is the same filter for every arm. Because each gene
/// is ranked independently of the others, the per-comparison statistics are
/// identical to what a per-pair filter would give; the only difference is that
/// every comparison's FDR is computed over the same gene set, which is what
/// makes the cross-comparison summaries well defined.
///
/// ### Params
///
/// * `reader` - Reader over the gene-based count store.
/// * `groups` - The cell indices of each group. Cells in no group are ignored.
/// * `references` - Indices into `groups` of the reference arms to report.
///   Each arm's comparisons are every other group, in group order.
/// * `min_proportion` - The minimum proportion that a gene needs to be
///   expressed in at least one of the groups.
/// * `alternative` - The test alternative. One of `"twosided"`, `"greater"`,
///   or `"less"`, with `"greater"` being the natural choice for markers.
/// * `tie_correct` - Whether to apply the tie correction to the variance.
///   `false` matches scanpy's `tie_correct=False`.
/// * `verbose` - If `0` -> silent or `1` for normal verbosity, `2` for detailed
///   verbosity.
///
/// ### Returns
///
/// One [DgeAurocMultiRes] per reference, in the order of `references`.
///
/// ### References
///
/// Soneson and Robinson, Nat Methods, 2018 (AUROC for scRNA-seq DGE);
/// Lun, et al., F1000Research, 2016 (scran `scoreMarkers` summaries)
pub fn calculate_dge_one_vs_many_auroc<S: SingleCellReading>(
    reader: &S,
    groups: &[Vec<usize>],
    references: &[usize],
    min_proportion: f32,
    alternative: &str,
    tie_correct: bool,
    verbose: usize,
) -> Result<Vec<DgeAurocMultiRes>, ScErrors> {
    let verbosity = parse_verbosity_level(verbose);
    let layout = build_group_layout(groups, reader.dims().total_cells)?;
    let n_groups = groups.len();
    let sizes = &layout.sizes;

    if let Some(&reference) = references.iter().find(|&&r| r >= n_groups) {
        return Err(ScErrors::DgeReferenceOutOfRange {
            reference,
            n_groups,
        });
    }

    let start = Instant::now();

    let keep = |stats: &GeneGroupStats| {
        (0..n_groups).any(|g| stats.nnz[g] as f32 / sizes[g] as f32 >= min_proportion)
    };

    // per-group proportions, then (auroc, lfc, z) reference-major, rivals in
    // group order
    let per_gene = |stats: &GeneGroupStats| -> (Vec<f32>, Vec<(f32, f32, f64)>) {
        let props: Vec<f32> = (0..n_groups)
            .map(|g| stats.nnz[g] as f32 / sizes[g] as f32)
            .collect();
        let means: Vec<f64> = (0..n_groups)
            .map(|g| stats.sum[g] / sizes[g] as f64)
            .collect();

        let mut rows = Vec::with_capacity(references.len() * (n_groups - 1));
        for &r in references {
            for k in (0..n_groups).filter(|&k| k != r) {
                let (auroc, z) = mann_whitney_stats(
                    stats.u_pair(r, k),
                    stats.tie_pair(r, k),
                    sizes[r],
                    sizes[k],
                    tie_correct,
                );
                rows.push((auroc, (means[r] - means[k]) as f32, z));
            }
        }

        (props, rows)
    };

    let n_rivals = n_groups - 1;
    let mut props: Vec<Vec<f32>> = vec![Vec::new(); n_groups];
    let mut auroc: Vec<Vec<Vec<f32>>> = vec![vec![Vec::new(); n_rivals]; references.len()];
    let mut lfc: Vec<Vec<Vec<f32>>> = vec![vec![Vec::new(); n_rivals]; references.len()];
    let mut z_scores: Vec<Vec<Vec<f64>>> = vec![vec![Vec::new(); n_rivals]; references.len()];

    let genes_to_keep = scan_genes_by_group(
        reader,
        &layout,
        keep,
        per_gene,
        |_, (p, rows)| {
            for (col, value) in props.iter_mut().zip(p) {
                col.push(value);
            }
            for (i, (a, l, z)) in rows.into_iter().enumerate() {
                let (arm, comparison) = (i / n_rivals, i % n_rivals);
                auroc[arm][comparison].push(a);
                lfc[arm][comparison].push(l);
                z_scores[arm][comparison].push(z);
            }
        },
        SCAN_GENE_BATCH_NNZ,
        verbosity,
    )?;

    if verbosity.normal_verbosity() {
        println!(
            "Scanned {} groups, {} reference arms: {:.2?}",
            n_groups,
            references.len(),
            start.elapsed()
        );
    }

    let res = references
        .iter()
        .zip(auroc.into_iter().zip(lfc).zip(z_scores))
        .map(|(&r, ((auroc_r, lfc_r), z_r))| {
            let prop_other = (0..n_groups)
                .filter(|&k| k != r)
                .map(|k| props[k].clone())
                .collect();
            build_auroc_multi_res(
                auroc_r,
                lfc_r,
                z_r,
                props[r].clone(),
                prop_other,
                alternative,
                genes_to_keep.clone(),
            )
        })
        .collect();

    Ok(res)
}

////////////
// AUCell //
////////////

///////////
// Enums //
///////////

/// Enum describing the type of AUC to calculate
///
/// All three consume the same within-cell ranking, but they weight it very
/// differently. [AucType::MannWhitney] is a pure function of the gene set's
/// rank sum, so it treats a gene at rank 2 and a gene at rank 200 as almost
/// interchangeable. The other two are top-heavy.
#[derive(Clone, Copy, Debug, Default)]
pub enum AucType {
    /// Recovery-curve AUC under a rank cutoff, i.e. the actual AUCell
    /// statistic of Aibar, et al., Nat Methods, 2017. Top-heavy: only genes
    /// inside the top `max_rank` of the cell contribute.
    #[default]
    Recovery,
    /// AUC derived from the Mann-Whitney U statistic over the full ranking.
    /// Answers "do genes in my set rank higher than genes not in my set?".
    /// Null sits at 0.5 for any gene set size.
    MannWhitney,
    /// Average precision, treating set membership as the positive label.
    /// The most top-heavy of the three, but its null tracks the gene set
    /// prevalence `m / n_genes`, so raw values are not comparable across gene
    /// sets of different size. See [AucellParams::standardise].
    AveragePrecision,
}

/// Parse the desired AUC type
///
/// Careful with `"auroc"`: it is a legacy alias for [AucType::Recovery], the
/// recovery-curve AUCell statistic, which is *not* an AUROC. The genuine
/// AUROC in this module is the gene-wise one reported by the DGE entry points.
/// The alias is kept because downstream callers use it.
///
/// ### Params
///
/// * `s` String specifying the desired AUC type.
///
/// ### Return
///
/// The Option of the `AucType`
pub fn parse_auc_type(s: &str) -> Option<AucType> {
    match s.to_lowercase().as_str() {
        "auroc" | "aucell" | "recovery" => Some(AucType::Recovery),
        "wilcox" | "mannwhitney" => Some(AucType::MannWhitney),
        "aupr" | "ap" => Some(AucType::AveragePrecision),
        _ => None,
    }
}

/// Deserialise the AUC type, checked through [parse_auc_type]
///
/// ### Params
///
/// * `d` - The deserialiser, holding `"recovery"`, `"wilcox"` or `"ap"`
///
/// ### Returns
///
/// The [AucType], or an error naming the unrecognised value.
pub fn de_auc_type<'de, D: Deserializer<'de>>(d: D) -> Result<AucType, D::Error> {
    let s = String::deserialize(d)?;
    parse_auc_type(&s).ok_or_else(|| {
        D::Error::custom(format!(
            "auc_type must be 'recovery', 'wilcox' or 'ap', got '{s}'"
        ))
    })
}

/// Deserialise an optional rank cutoff the R side hands over as a double
///
/// ### Params
///
/// * `d` - The deserialiser, holding a number or nothing
///
/// ### Returns
///
/// The cutoff truncated to a count, as the R binding reads it, or `None`.
pub fn de_max_rank<'de, D: Deserializer<'de>>(d: D) -> Result<Option<usize>, D::Error> {
    Ok(Option::<f64>::deserialize(d)?.map(|v| v as usize))
}

////////////
// Params //
////////////

/// Default `aucMaxRank` as a fraction of the gene universe.
///
/// Aibar, et al., Nat Methods, 2017 default to the top 5% of the ranking. On a
/// 20k gene universe that is the top 1,000 genes, which for typical scRNA-seq
/// detection depths sits inside the detected genes and therefore never touches
/// the tied block of implicit zeros.
const AUC_MAX_RANK_FRAC: f64 = 0.05;

/// Parameters for the AUCell-type scoring functions
///
/// The default is the recovery-curve AUC, i.e. AUCell as published.
/// Deserialises from the R `params_sc_aucell()` list; missing keys take the
/// defaults.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(default)]
pub struct AucellParams {
    /// Which statistic to compute.
    #[serde(deserialize_with = "de_auc_type")]
    pub auc_type: AucType,
    /// Rank cutoff for [AucType::Recovery], counted from the top of the
    /// within-cell ranking. `None` resolves to the top 5% of the gene
    /// universe, see `AUC_MAX_RANK_FRAC`. Ignored
    /// by the other two variants.
    #[serde(deserialize_with = "de_max_rank")]
    pub max_rank: Option<usize>,
    /// If true, z-score each gene set's scores across cells before returning.
    /// This is what makes [AucType::AveragePrecision] comparable across gene
    /// sets: its set-size dependency is a constant shift and scale per gene
    /// set, so standardising the row removes it exactly.
    pub standardise: bool,
    /// Weight of the negative half of a signed signature in the delta score,
    /// see [signed_delta]. Only read by [calculate_aucell_signed].
    pub w_neg: f32,
}

impl Default for AucellParams {
    /// The recovery-curve AUC, auto-picked cutoff, no standardisation,
    /// `w_neg = 1`.
    ///
    /// ### Returns
    ///
    /// The default [AucellParams]
    fn default() -> Self {
        Self {
            auc_type: AucType::default(),
            max_rank: None,
            standardise: false,
            w_neg: 1.0,
        }
    }
}

impl AucellParams {
    /// Construct the parameters.
    ///
    /// ### Params
    ///
    /// * `auc_type` - Which statistic to compute.
    /// * `max_rank` - Rank cutoff for the recovery-curve AUC. `None` auto-picks.
    /// * `standardise` - Z-score each gene set's scores across cells.
    /// * `w_neg` - Weight of the negative half of a signed signature.
    ///
    /// ### Returns
    ///
    /// The populated [AucellParams]
    pub fn new(auc_type: AucType, max_rank: Option<usize>, standardise: bool, w_neg: f32) -> Self {
        Self {
            auc_type,
            max_rank,
            standardise,
            w_neg,
        }
    }
}

/// Resolve the rank cutoff for the recovery-curve AUC
///
/// Heuristic lives here and nowhere else: absent an explicit value, take the
/// top [AUC_MAX_RANK_FRAC] of the gene universe, clamped into `1..=n_genes`.
///
/// ### Params
///
/// * `max_rank` - The user-supplied cutoff, if any.
/// * `n_genes` - Size of the gene universe.
///
/// ### Returns
///
/// The rank cutoff to use.
pub(crate) fn resolve_max_rank(max_rank: Option<usize>, n_genes: usize) -> usize {
    max_rank
        .unwrap_or_else(|| (AUC_MAX_RANK_FRAC * n_genes as f64).ceil() as usize)
        .clamp(1, n_genes.max(1))
}

/////////////
// Helpers //
/////////////

/// Calculate AUC based on ranks and gene set indices (Mann-Whitney version)
///
/// This uses the Mann Whitney statistic under the hood and calculates how
/// active the gene set is over a random gene set. Question asked:
/// "Do genes in my set rank higher than genes not in my set?"
///
/// ### Params
///
/// * `ranks` - The within cell ranked data.
/// * `gene_set` - Indices of the members of this gene set.
///
/// ### Returns
///
/// AUC for this gene set based on the Mann Whitney statistc.
pub fn calculate_auc_per_cell_mw(ranks: &[f32], gene_set: &[usize]) -> f32 {
    let n_genes = ranks.len();
    let n_in_set = gene_set.len();
    let n_not_in_set = n_genes - n_in_set;

    // f64 throughout: on a 20k gene universe the rank sum reaches ~4e8, where
    // f32 accumulation drifts far enough to move the third decimal of the AUC
    let rank_sum: f64 = gene_set.iter().map(|&idx| ranks[idx] as f64).sum();

    let n_in_set = n_in_set as f64;
    let u = rank_sum - n_in_set * (n_in_set + 1.0) / 2.0;

    (u / (n_in_set * n_not_in_set as f64)) as f32
}

/// Collect a gene set's ranks as descending ranks, sorted best-first
///
/// The ranking pipeline hands back ascending midranks (rank 1 = lowest
/// expression, `n_genes` = highest). Every top-heavy statistic here wants the
/// opposite convention, so flip via `n_genes + 1 - r`. Ranks stay `f32`
/// because averaged ties are not integral.
///
/// ### Params
///
/// * `ranks` - The within cell ranked data, ascending midranks.
/// * `gene_set` - Indices of the members of this gene set.
/// * `out` - Reused buffer, cleared and refilled.
///
/// ### Returns
///
/// Nothing; `out` holds the set's descending ranks, sorted ascending (i.e.
/// top-ranked gene first).
fn descending_ranks_into(ranks: &[f32], gene_set: &[usize], out: &mut Vec<f32>) {
    let n_genes = ranks.len() as f32;
    out.clear();
    out.extend(gene_set.iter().map(|&idx| n_genes + 1.0 - ranks[idx]));
    out.sort_unstable_by(|a, b| a.total_cmp(b));
}

/// Calculate the recovery-curve AUC for one cell (AUCell proper)
///
/// Area under the step function counting how many gene set members have been
/// recovered by each rank, truncated at `max_rank` and normalised by
/// `max_rank * gene_set.len()`. The cutoff is what makes this top-heavy:
/// a gene sitting below `max_rank` contributes nothing at all, so the score
/// answers "how enriched is my gene set at the very top of this cell's
/// ranking?".
///
/// Same formula as `calculate_auc_single` in `bixverse_methods::methods::cis_target`,
/// which is validated against RcisTarget. That one takes `i32` ranks from a
/// precomputed motif rank matrix, so it is not directly reusable here.
///
/// Note the normalisation constant is not attainable (a perfect set of `m`
/// genes tops out around `1 - m / (2 * max_rank)`), which matches the
/// reference implementation. Scores are meant to be compared across cells,
/// not read as a fraction.
///
/// ### Params
///
/// * `ranks` - The within cell ranked data, ascending midranks.
/// * `gene_set` - Indices of the members of this gene set.
/// * `max_rank` - Rank cutoff, counted from the top of the ranking.
///
/// ### Returns
///
/// Recovery-curve AUC for this gene set, `0.0` if no member clears the cutoff.
///
/// ### References
///
/// Aibar, et al., Nat Methods, 2017
pub fn calculate_auc_recovery(ranks: &[f32], gene_set: &[usize], max_rank: usize) -> f32 {
    auc_recovery_with(ranks, gene_set, max_rank, &mut Vec::new())
}

/// [calculate_auc_recovery] with a caller-owned buffer
///
/// ### Params
///
/// * `ranks` - The within cell ranked data, ascending midranks.
/// * `gene_set` - Indices of the members of this gene set.
/// * `max_rank` - Rank cutoff, counted from the top of the ranking.
/// * `hits` - Reused buffer
///
/// ### Returns
///
/// Recovery-curve AUC for this gene set.
fn auc_recovery_with(
    ranks: &[f32],
    gene_set: &[usize],
    max_rank: usize,
    hits: &mut Vec<f32>,
) -> f32 {
    if gene_set.is_empty() || max_rank == 0 {
        return 0.0;
    }

    let cutoff = max_rank as f32;
    descending_ranks_into(ranks, gene_set, hits);
    // Sorted ascending, so the members below the cutoff form a prefix
    hits.truncate(hits.partition_point(|&d| d < cutoff));

    if hits.is_empty() {
        return 0.0;
    }

    // Close the curve at the cutoff so the final plateau contributes its width
    hits.push(cutoff);

    let area: f64 = hits
        .windows(2)
        .enumerate()
        .map(|(i, w)| (w[1] - w[0]) as f64 * (i + 1) as f64)
        .sum();

    (area / (cutoff as f64 * gene_set.len() as f64)) as f32
}

/// Calculate the average precision for one cell
///
/// Treats gene set membership as the positive label and the within-cell
/// ranking as the score, then averages the precision at every hit:
/// `AP = (1 / m) * sum_k k / d_k`, with `d_k` the descending rank of the k-th
/// hit. Strongly top-heavy without needing a cutoff, since a hit at rank 1
/// contributes `1` while a hit at rank 5,000 contributes `k / 5000`.
///
/// The null expectation is roughly the prevalence `m / n_genes`, so raw values
/// shrink with small gene sets and are only comparable across cells within one
/// gene set. Standardising each gene set's scores across cells removes this
/// exactly, see [AucellParams::standardise].
///
/// ### Params
///
/// * `ranks` - The within cell ranked data, ascending midranks.
/// * `gene_set` - Indices of the members of this gene set.
///
/// ### Returns
///
/// Average precision for this gene set.
pub fn calculate_ap_per_cell(ranks: &[f32], gene_set: &[usize]) -> f32 {
    ap_with(ranks, gene_set, &mut Vec::new())
}

/// [calculate_ap_per_cell] with a caller-owned buffer
///
/// ### Params
///
/// * `ranks` - The within cell ranked data, ascending midranks.
/// * `gene_set` - Indices of the members of this gene set.
/// * `hits` - Reused buffer
///
/// ### Returns
///
/// Average precision for this gene set.
fn ap_with(ranks: &[f32], gene_set: &[usize], hits: &mut Vec<f32>) -> f32 {
    if gene_set.is_empty() {
        return 0.0;
    }

    descending_ranks_into(ranks, gene_set, hits);

    let sum: f64 = hits
        .iter()
        .enumerate()
        .map(|(k, &d)| (k + 1) as f64 / d as f64)
        .sum();

    (sum / hits.len() as f64) as f32
}

/// Z-score each gene set's scores across cells, in place
///
/// Operates on the `gene sets x cells` layout the entry points return. Rows
/// whose standard deviation is degenerate are zeroed rather than left as NaN.
///
/// ### Params
///
/// * `rows` - One row of per-cell scores per gene set, mutated in place.
pub(crate) fn standardise_rows(rows: &mut [Vec<f32>]) {
    rows.par_iter_mut().for_each(|row| {
        let n = row.len();
        if n < 2 {
            row.iter_mut().for_each(|v| *v = 0.0);
            return;
        }

        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
        let var = row
            .iter()
            .map(|&v| {
                let d = v as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / (n - 1) as f64;
        let sd = var.sqrt();

        if sd < 1e-12 {
            row.iter_mut().for_each(|v| *v = 0.0);
        } else {
            row.iter_mut()
                .for_each(|v| *v = ((*v as f64 - mean) / sd) as f32);
        }
    });
}

//////////
// Main //
//////////

/// Rank and score every cell without materialising the dense rank matrix
///
/// Each cell is ranked into a per-worker buffer and scored against all gene
/// sets sequentially, so parallelism is over cells only.
///
/// ### Params
///
/// * `cells` - The cell chunks
/// * `gene_sets` - Slice of Vecs indicating the indices of the gene sets.
/// * `auc_type` - Which statistic to compute.
/// * `max_rank` - Resolved rank cutoff, only used by [AucType::Recovery].
/// * `n_genes` - Total number of genes
///
/// ### Returns
///
/// One score per gene set for each cell.
fn score_cells_fused(
    cells: &[CsrCellChunk],
    gene_sets: &[Vec<usize>],
    auc_type: AucType,
    max_rank: usize,
    n_genes: usize,
) -> Vec<Vec<f32>> {
    cells
        .par_iter()
        .map_init(
            || {
                (
                    Vec::<f32>::new(),
                    Vec::<(u32, usize)>::new(),
                    Vec::<f32>::new(),
                )
            },
            |(ranks, sort_buf, hits), cell| {
                rank_cell_into(&cell.indices, &cell.data_norm, n_genes, ranks, sort_buf);
                gene_sets
                    .iter()
                    .map(|gene_set| match auc_type {
                        AucType::Recovery => auc_recovery_with(ranks, gene_set, max_rank, hits),
                        AucType::MannWhitney => calculate_auc_per_cell_mw(ranks, gene_set),
                        AucType::AveragePrecision => ap_with(ranks, gene_set, hits),
                    })
                    .collect()
            },
        )
        .collect()
}

/// Calculate AUCell
///
/// Scores every cell against every gene set. See [AucType] for what the three
/// statistics measure and when to pick which.
///
/// ### Params
///
/// * `reader` - Reader over the cell-based count store.
/// * `gene_sets` - Slice of Vecs indicating the indices of the gene sets
/// * `cells_to_keep` - Vector of indices with the cells to keep.
/// * `params` - Optional [AucellParams]. Defaults to the recovery-curve AUC
///   with an auto-picked rank cutoff.
/// * `verbose` - If `0` -> silent or `1` for normal verbosity, `2` for detailed
///   verbosity.
///
/// ### Returns
///
/// AUCell-type values in form gene set x cells.
///
/// ### References
///
/// Aibar, et al., Nat Methods, 2017
pub fn calculate_aucell<S: SingleCellReading>(
    reader: &S,
    gene_sets: &[Vec<usize>],
    cells_to_keep: &[usize],
    params: Option<AucellParams>,
    verbose: usize,
) -> Result<Vec<Vec<f32>>, ScErrors> {
    let verbosity = parse_verbosity_level(verbose);
    let params = params.unwrap_or_default();

    let start_read = Instant::now();
    let no_genes = reader.dims().total_genes;
    check_gene_indices(gene_sets.iter().flatten(), no_genes)?;
    let cell_chunks: Vec<CsrCellChunk> = reader.read_cells_parallel(cells_to_keep)?;
    let total_cells = cell_chunks.len();
    let end_read = start_read.elapsed();

    if verbosity.normal_verbosity() {
        println!("Loaded in data: {:.2?}", end_read);
    }

    let max_rank = resolve_max_rank(params.max_rank, no_genes);

    let start_auc = Instant::now();
    let per_cell = score_cells_fused(&cell_chunks, gene_sets, params.auc_type, max_rank, no_genes);
    drop(cell_chunks);
    let mut all_results: Vec<Vec<f32>> = vec![Vec::with_capacity(total_cells); gene_sets.len()];

    for aucs in per_cell {
        for (gene_set_idx, auc) in aucs.into_iter().enumerate() {
            all_results[gene_set_idx].push(auc);
        }
    }

    if params.standardise {
        standardise_rows(&mut all_results);
    }

    let end_auc = start_auc.elapsed();

    if verbosity.normal_verbosity() {
        println!("Ranked within cells and calculated AUCs {:.2?}", end_auc);
    }

    Ok(all_results)
}

/// Calculate AUCell (streaming)
///
/// As [calculate_aucell], but streams the data in chunks of 50,000 cells to
/// reduce memory pressure. Standardisation, if requested, is applied once at
/// the end across all chunks.
///
/// ### Params
///
/// * `reader` - Reader over the cell-based count store.
/// * `gene_sets` - Slice of Vecs indicating the indices of the gene sets
/// * `cells_to_keep` - Vector of indices with the cells to keep.
/// * `params` - Optional [AucellParams]. Defaults to the recovery-curve AUC
///   with an auto-picked rank cutoff.
/// * `verbose` - If `0` -> silent or `1` for normal verbosity, `2` for detailed
///   verbosity.
///
/// ### Returns
///
/// AUCell-type values in form gene set x cells.
///
/// ### References
///
/// Aibar, et al., Nat Methods, 2017
pub fn calculate_aucell_streaming<S: SingleCellReading>(
    reader: &S,
    gene_sets: &[Vec<usize>],
    cells_to_keep: &[usize],
    params: Option<AucellParams>,
    verbose: usize,
) -> Result<Vec<Vec<f32>>, ScErrors> {
    let verbosity = parse_verbosity_level(verbose);
    let params = params.unwrap_or_default();

    const CHUNK_SIZE: usize = 50000;

    let no_genes = reader.dims().total_genes;
    check_gene_indices(gene_sets.iter().flatten(), no_genes)?;
    let total_chunks = cells_to_keep.len().div_ceil(CHUNK_SIZE);
    let max_rank = resolve_max_rank(params.max_rank, no_genes);
    let mut all_results: Vec<Vec<f32>> =
        vec![Vec::with_capacity(cells_to_keep.len()); gene_sets.len()];

    for (chunk_idx, cell_indices_chunk) in cells_to_keep.chunks(CHUNK_SIZE).enumerate() {
        let start_chunk = Instant::now();

        let cell_chunks = reader.read_cells_parallel(cell_indices_chunk)?;
        let per_cell =
            score_cells_fused(&cell_chunks, gene_sets, params.auc_type, max_rank, no_genes);

        for aucs in per_cell {
            for (gene_set_idx, auc) in aucs.into_iter().enumerate() {
                all_results[gene_set_idx].push(auc);
            }
        }

        if verbosity.normal_verbosity() {
            let elapsed = start_chunk.elapsed();
            let pct_complete = ((chunk_idx + 1) as f32 / total_chunks as f32) * 100.0;
            println!(
                "Processing chunk {} out of {} (took {:.2?}, completed {:.1}%)",
                chunk_idx + 1,
                total_chunks,
                elapsed,
                pct_complete
            );
        }
    }

    if params.standardise {
        standardise_rows(&mut all_results);
    }

    Ok(all_results)
}

////////////
// Signed //
////////////

/// Flatten signed signatures into AUCell gene sets
///
/// Positive halves first, then the negative ones, so signature `i` reads rows
/// `i` and `m + i` of the scores.
///
/// ### Params
///
/// * `sigs` - The signed signatures
/// * `params` - The AUCell parameters; standardised scores leave `[0, 1]`, so
///   the delta score refuses them
///
/// ### Returns
///
/// The `2 m` gene sets, or [CoreErrors::InvalidArgument].
pub(crate) fn flatten_signed(
    sigs: &[SignatureGenes],
    params: &AucellParams,
) -> Result<Vec<Vec<usize>>, ScErrors> {
    if params.standardise {
        return Err(CoreErrors::InvalidArgument(
            "the signed AUCell delta needs scores in [0, 1]; switch standardise off".into(),
        )
        .into());
    }
    if params.w_neg.is_nan() || params.w_neg < 0.0 {
        return Err(CoreErrors::InvalidArgument("w_neg must be non-negative".into()).into());
    }
    Ok(sigs
        .iter()
        .map(|s| s.positive.clone())
        .chain(sigs.iter().map(|s| s.negative.clone()))
        .collect())
}

/// Combine the flattened AUCell rows into delta scores
///
/// An empty half counts as `0`, which also keeps the Mann-Whitney AUC of an
/// empty set (`0 / 0`) out of the result.
///
/// ### Params
///
/// * `scores` - The `2 m` rows from the gene sets of [flatten_signed]
/// * `sigs` - The signed signatures
/// * `w_neg` - Weight of the negative half
///
/// ### Returns
///
/// One row of delta scores per signature.
pub(crate) fn combine_signed(
    scores: Vec<Vec<f32>>,
    sigs: &[SignatureGenes],
    w_neg: f32,
) -> Vec<Vec<f32>> {
    let m = sigs.len();
    let (pos, neg) = scores.split_at(m);
    sigs.par_iter()
        .zip(pos.par_iter().zip(neg))
        .map(|(sig, (p, n))| {
            p.iter()
                .zip(n)
                .map(|(&p, &n)| {
                    let p = if sig.positive.is_empty() { 0.0 } else { p };
                    let n = if sig.negative.is_empty() { 0.0 } else { n };
                    signed_delta(p, n, w_neg)
                })
                .collect()
        })
        .collect()
}

/// Calculate AUCell delta scores of signed signatures
///
/// UCell v2's delta score on top of AUCell: each half is scored as its own
/// gene set in one pass, then combined as `max(0, pos - w_neg * neg)`, see
/// [signed_delta]. Every [AucType] works; `standardise` does not.
///
/// ### Params
///
/// * `reader` - Reader over the cell-based count store.
/// * `sigs` - The signed signatures.
/// * `cells_to_keep` - Indices of the cells to score.
/// * `params` - Optional [AucellParams]; `w_neg` weighs the negative half.
/// * `streaming` - Read the cells in chunks, see [calculate_aucell_streaming].
/// * `verbose` - If `0` -> silent or `1` for normal verbosity, `2` for detailed
///   verbosity.
///
/// ### Returns
///
/// Delta scores in the form signatures x cells.
///
/// ### References
///
/// Aibar, et al., Nat Methods, 2017; Andreatta and Carmona, Bioinformatics,
/// 2026
pub fn calculate_aucell_signed<S: SingleCellReading>(
    reader: &S,
    sigs: &[SignatureGenes],
    cells_to_keep: &[usize],
    params: Option<AucellParams>,
    streaming: bool,
    verbose: usize,
) -> Result<Vec<Vec<f32>>, ScErrors> {
    let params = params.unwrap_or_default();
    let sets = flatten_signed(sigs, &params)?;
    let scores = if streaming {
        calculate_aucell_streaming(reader, &sets, cells_to_keep, Some(params), verbose)?
    } else {
        calculate_aucell(reader, &sets, cells_to_keep, Some(params), verbose)?
    };
    Ok(combine_signed(scores, sigs, params.w_neg))
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use bixverse_sc_data::store::gene_file::write_gene_file;
    use bixverse_sc_data::store::v4::ChunkCodec;
    use bixverse_sc_data::store::writer::CellGeneSparseWriter;
    use tempfile::{NamedTempFile, TempPath};

    /// Open a reader over a freshly written cell-based store.
    ///
    /// ### Params
    ///
    /// * `temp` - Guard owning the path
    /// * `dense` - `dense[cell][gene]` raw counts
    ///
    /// ### Returns
    ///
    /// The reader.
    fn reader_for(temp: &TempPath, dense: &[Vec<u32>]) -> ParallelSparseReader {
        let n_cells = dense.len();
        let n_genes = dense[0].len();
        let mut writer =
            CellGeneSparseWriter::new(temp.to_str().unwrap(), true, n_cells, n_genes, 1e4)
                .expect("writer opens");

        for (cell_idx, cell) in dense.iter().enumerate() {
            let mut raw = Vec::new();
            let mut indices: Vec<u32> = Vec::new();
            for (gene, &value) in cell.iter().enumerate() {
                if value > 0 {
                    raw.push(value);
                    indices.push(gene as u32);
                }
            }

            writer
                .write_cell_chunk(CsrCellChunk::from_data(&raw, &indices, cell_idx, 1e4, true))
                .expect("write cell chunk");
        }

        writer.finalise().expect("finalise");
        ParallelSparseReader::new(temp.to_str().unwrap()).expect("reader opens")
    }

    /// Identity ascending ranks: gene index `i` has ascending rank `i + 1`,
    /// i.e. descending rank `n - i`.
    fn identity_ranks(n: usize) -> Vec<f32> {
        (1..=n).map(|r| r as f32).collect()
    }

    /// Gene indices whose ascending ranks are the given values.
    fn genes_with_asc_ranks(asc: &[usize]) -> Vec<usize> {
        asc.iter().map(|&r| r - 1).collect()
    }

    /// A gene set sitting at the very top of the ranking scores 1.0, one at the bottom 0.0.
    #[test]
    fn test_mw_auc_perfect_separation() {
        let ranks = identity_ranks(10);

        let top = vec![7, 8, 9];
        assert_relative_eq!(calculate_auc_per_cell_mw(&ranks, &top), 1.0);

        let bottom = vec![0, 1, 2];
        assert_relative_eq!(calculate_auc_per_cell_mw(&ranks, &bottom), 0.0);
    }

    /// Pins the recovery AUC to a hand-computed area, plus the case where nothing clears the cutoff.
    #[test]
    fn test_recovery_auc_known_value() {
        let ranks = identity_ranks(10);

        // Descending ranks {1, 3}, cutoff 4: area = (3-1)*1 + (4-3)*2 = 4,
        // normalised by 4 * 2.
        let gene_set = genes_with_asc_ranks(&[10, 8]);
        assert_relative_eq!(calculate_auc_recovery(&ranks, &gene_set, 4), 0.5);

        // Descending ranks {8, 9}: nothing clears a cutoff of 4.
        let deep = genes_with_asc_ranks(&[3, 2]);
        assert_relative_eq!(calculate_auc_recovery(&ranks, &deep, 4), 0.0);
    }

    /// Regression: rank sum alone cannot separate a top-heavy set from a spread one, the cutoff can.
    #[test]
    fn test_recovery_auc_distinguishes_top_heavy() {
        // Regression guard. Both sets have an identical rank sum of 30, so the
        // Mann-Whitney AUC cannot tell them apart. `concentrated` holds the
        // single top-ranked gene, `spread` sits mid-table. Only a statistic
        // with a rank cutoff separates them.
        let ranks = identity_ranks(20);
        let spread = genes_with_asc_ranks(&[16, 14]);
        let concentrated = genes_with_asc_ranks(&[20, 10]);

        let mw_spread = calculate_auc_per_cell_mw(&ranks, &spread);
        let mw_concentrated = calculate_auc_per_cell_mw(&ranks, &concentrated);
        assert_relative_eq!(mw_spread, 0.75);
        assert_relative_eq!(mw_concentrated, 0.75);

        // Descending {5, 7} both clear the cutoff: area = 2*8 - 12 = 4.
        assert_relative_eq!(calculate_auc_recovery(&ranks, &spread, 8), 4.0 / 16.0);
        // Descending {1, 11}: only the top gene clears, area = 8 - 1 = 7.
        assert_relative_eq!(calculate_auc_recovery(&ranks, &concentrated, 8), 7.0 / 16.0);
    }

    /// Average precision weights hits by depth, so it splits the two sets the Mann-Whitney AUC ties.
    #[test]
    fn test_ap_distinguishes_top_heavy() {
        let ranks = identity_ranks(20);
        let spread = genes_with_asc_ranks(&[16, 14]);
        let concentrated = genes_with_asc_ranks(&[20, 10]);

        // (1/5 + 2/7) / 2
        assert_relative_eq!(
            calculate_ap_per_cell(&ranks, &spread),
            0.242_857_15,
            epsilon = 1e-6
        );
        // (1/1 + 2/11) / 2
        assert_relative_eq!(
            calculate_ap_per_cell(&ranks, &concentrated),
            0.590_909_1,
            epsilon = 1e-6
        );
    }

    /// The rank cutoff clamps to the gene universe and never drops below one.
    #[test]
    fn test_resolve_max_rank() {
        assert_eq!(resolve_max_rank(None, 20_000), 1_000);
        assert_eq!(resolve_max_rank(Some(50), 20_000), 50);
        assert_eq!(resolve_max_rank(Some(0), 20_000), 1);
        assert_eq!(resolve_max_rank(Some(99_999), 20_000), 20_000);
        // Ceiling keeps tiny universes at a usable cutoff
        assert_eq!(resolve_max_rank(None, 3), 1);
    }

    /// Rows are z-scored in place, with zero-variance rows collapsing to zero rather than NaN.
    #[test]
    fn test_standardise_rows() {
        let mut rows = vec![vec![1.0, 2.0, 3.0], vec![5.0, 5.0, 5.0], vec![7.0]];
        standardise_rows(&mut rows);

        assert_relative_eq!(rows[0][0], -1.0);
        assert_relative_eq!(rows[0][1], 0.0);
        assert_relative_eq!(rows[0][2], 1.0);
        // Degenerate rows collapse to zero rather than NaN
        assert_eq!(rows[1], vec![0.0, 0.0, 0.0]);
        assert_eq!(rows[2], vec![0.0]);
    }

    /// Every accepted alias maps to its variant and anything unknown returns `None`.
    #[test]
    fn test_auroc_perfect_separation() {
        // n1 = n2 = 3, group 1 holds the top ranks 4, 5, 6
        let (auroc, z) = mann_whitney_stats(9.0, 0.0, 3, 3, true);
        assert_relative_eq!(auroc, 1.0);
        assert!(z > 0.0);

        // Group 1 holds the bottom ranks 1, 2, 3
        let (auroc, z) = mann_whitney_stats(0.0, 0.0, 3, 3, true);
        assert_relative_eq!(auroc, 0.0);
        assert!(z < 0.0);
    }

    /// Fully interleaved groups give AUROC 0.5 and z of zero.
    #[test]
    fn test_auroc_no_separation() {
        // n1 = n2 = 2, group 1 holds ranks 1 and 4, so U = 5 - 3
        let (auroc, _) = mann_whitney_stats(2.0, 0.0, 2, 2, true);
        assert_relative_eq!(auroc, 0.5);
    }

    /// On untied data the z and the AUROC are related by a function of the two
    /// group sizes alone, so their signs must agree.
    #[test]
    fn test_auroc_z_orientation() {
        // On untied data the two are related by a function of n1 and n2 alone
        let (n1, n2) = (3_usize, 3_usize);
        let (auroc, z) = mann_whitney_stats(9.0, 0.0, n1, n2, true);

        let n = (n1 + n2) as f64;
        let expected = (auroc as f64 - 0.5) * (12.0 * n1 as f64 * n2 as f64 / (n + 1.0)).sqrt();

        assert_relative_eq!(z, expected, epsilon = 1e-12);
        assert!(z > 0.0 && auroc > 0.5);
    }

    /// The variance correction sums `t^3 - t` over every tie group.
    #[test]
    fn test_tie_correction_known_value() {
        // Three tied plus two tied over n = 6: S = (27 - 3) + (8 - 2) = 30.
        // var = (9/12) * (7 - 30/30) = 4.5, against an untied 5.25.
        let (auroc, z) = mann_whitney_stats(6.0, 30.0, 3, 3, true);

        assert_relative_eq!(auroc, 6.0 / 9.0);
        assert_relative_eq!(z, 1.5 / 4.5_f64.sqrt(), epsilon = 1e-12);
    }

    /// Distinct values leave nothing to correct, so the term is exactly zero.
    #[test]
    fn test_tie_correction_no_ties() {
        // Same U, no ties: the variance falls back to n1 n2 (n + 1) / 12
        let (_, z) = mann_whitney_stats(6.0, 0.0, 3, 3, true);
        assert_relative_eq!(z, 1.5 / 5.25_f64.sqrt(), epsilon = 1e-12);
        // and `tie_correct = false` ignores the ties of the case above
        let (_, off) = mann_whitney_stats(6.0, 30.0, 3, 3, false);
        assert_eq!(off, z);
    }

    /// A gene tied across every cell has zero corrected variance, which must
    /// give z of zero rather than a NaN division.
    #[test]
    fn test_constant_gene_degenerate() {
        // Every cell tied: U is n1 n2 / 2 and S = n^3 - n, so the corrected
        // variance is exactly zero. Must not produce a NaN.
        let (auroc, z) = mann_whitney_stats(4.5, 210.0, 3, 3, true);
        assert_relative_eq!(auroc, 0.5);
        assert_eq!(z, 0.0);
    }

    /// An empty group has no AUROC to report, so it is NaN rather than a silent
    /// 0.5.
    #[test]
    fn test_mann_whitney_stats_empty_group() {
        let (auroc, z) = mann_whitney_stats(0.0, 0.0, 0, 5, true);
        assert!(auroc.is_nan());
        assert_eq!(z, 0.0);
    }

    /// Competition ranking gives a tied block the lowest rank and skips the
    /// next, and returns ranks in input order rather than sorted order.
    #[test]
    fn test_min_rank_competition_ties() {
        // Competition ranking: the tied block takes the lowest rank and the
        // next rank skips over it
        let ranks = competition_ranks_desc(&[0.9, 0.7, 0.7, 0.5]);
        assert_eq!(ranks, vec![1, 2, 2, 4]);

        // Input order is preserved, not sorted order
        let ranks = competition_ranks_desc(&[0.5, 0.9, 0.7]);
        assert_eq!(ranks, vec![3, 1, 2]);
    }

    /// Simes takes the minimum of the scaled ordered p-values, and its last
    /// term is `max(p)`, so a set of large p-values collapses to that.
    #[test]
    fn test_simes_and_max_p() {
        // m = 3: min(3/1 * 0.01, 3/2 * 0.04, 3/3 * 0.30) = 0.03
        let mut p = vec![0.01, 0.30, 0.04];
        let max_p = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert_relative_eq!(simes_combine(&mut p), 0.03, epsilon = 1e-12);
        assert_relative_eq!(max_p, 0.30);

        // The k = m term is max(p), so a set of large p-values collapses to it
        let mut p = vec![0.9, 0.95];
        assert_relative_eq!(simes_combine(&mut p), 0.95, epsilon = 1e-12);
    }

    /// Odd, even and single-element medians, the even case being the mean of
    /// the middle pair.
    #[test]
    fn test_median_in_place() {
        let mut odd = [3.0, 1.0, 2.0];
        assert_relative_eq!(median_in_place(&mut odd), 2.0);

        let mut even = [4.0, 1.0, 3.0, 2.0];
        assert_relative_eq!(median_in_place(&mut even), 2.5);

        let mut single = [7.0];
        assert_relative_eq!(median_in_place(&mut single), 7.0);
    }

    /// Every rejection path of the group layout check, asserted by error
    /// variant, and the lookup it builds on success.
    #[test]
    fn test_build_group_layout() {
        assert!(matches!(
            build_group_layout(&[vec![0]], 4),
            Err(ScErrors::DgeTooFewGroups { n_groups: 1 })
        ));
        assert!(matches!(
            build_group_layout(&[vec![0], vec![]], 4),
            Err(ScErrors::DgeEmptyGroup { group: 1 })
        ));
        assert!(matches!(
            build_group_layout(&[vec![0], vec![4]], 4),
            Err(ScErrors::DgeCellOutOfRange {
                cell: 4,
                n_cells: 4
            })
        ));
        assert!(matches!(
            build_group_layout(&[vec![0, 1], vec![2, 1]], 4),
            Err(ScErrors::DgeOverlappingGroups {
                cell: 1,
                first: 0,
                second: 1
            })
        ));
        // A duplicate inside one group is just as wrong
        assert!(matches!(
            build_group_layout(&[vec![0, 0], vec![1]], 4),
            Err(ScErrors::DgeOverlappingGroups {
                cell: 0,
                first: 0,
                second: 0
            })
        ));

        let layout = build_group_layout(&[vec![3], vec![0, 2]], 4).expect("valid layout");
        assert_eq!(layout.lookup, vec![1, NO_GROUP, 1, 0]);
        assert_eq!(layout.sizes, vec![1, 2]);
    }

    /// Regression: the rank sum reaches 1.95e7 at 20k genes, past exact f32
    /// integer accumulation, so an f32 sum drifts off the exact 1.0.
    #[test]
    fn test_auc_per_cell_mw_precision() {
        // 20k genes, the top 1000 forming the set. The exact answer is 1.0,
        // but the rank sum reaches 1.95e7, past the point where f32 can
        // accumulate integers exactly, so an f32 sum drifts visibly.
        let n_genes = 20_000;
        let ranks = identity_ranks(n_genes);
        let gene_set: Vec<usize> = (n_genes - 1_000..n_genes).collect();

        assert_relative_eq!(calculate_auc_per_cell_mw(&ranks, &gene_set), 1.0);
    }

    /// Twelve cells over six genes: cells 0-3 are the reference, 4-7 rival A,
    /// 8-11 rival B. Gene 5 is filler that pins every library size to 100, so
    /// a normalised value depends only on the raw count and the intended ties
    /// survive exactly.
    ///
    /// * gene 0 - reference only, so a perfect marker against both rivals
    /// * gene 1 - shared with rival A, so it only separates the reference from B
    /// * gene 2 - rival A only, i.e. a down-marker
    /// * gene 3 - constant everywhere, the degenerate zero-variance case
    /// * gene 4 - never expressed, so it must be filtered out
    /// * gene 5 - filler, higher in B than in the reference
    ///
    /// ### Returns
    ///
    /// `dense[cell][gene]` raw counts.
    fn one_vs_many_counts() -> Vec<Vec<u32>> {
        let mut dense = Vec::with_capacity(12);

        // Reference: gene 0 expressed, gene 1 shared with rival A
        for &g0 in &[10_u32, 12, 11, 13] {
            dense.push(vec![g0, 20, 0, 5, 0, 75 - g0]);
        }
        // Rival A: gene 1 shared with the reference, gene 2 its own
        for &g2 in &[10_u32, 12, 11, 13] {
            dense.push(vec![0, 20, g2, 5, 0, 75 - g2]);
        }
        // Rival B: nothing but the constant gene and filler
        for _ in 0..4 {
            dense.push(vec![0, 0, 0, 5, 0, 95]);
        }

        dense
    }

    /// The full one-vs-many path on a fixture where the marker genes are known
    /// by construction.
    #[test]
    fn test_one_vs_many_auroc_end_to_end() {
        let cells = NamedTempFile::with_suffix(".bin").unwrap().into_temp_path();
        let genes = NamedTempFile::with_suffix(".bin").unwrap().into_temp_path();
        let (_, reader) = readers_for(&cells, &genes, &one_vs_many_counts());

        let res = calculate_dge_one_vs_many_auroc(
            &reader,
            &three_groups(),
            &[0],
            0.5,
            "greater",
            true,
            0,
        )
        .expect("one-vs-many runs")
        .remove(0);

        // Gene 4 is never expressed, so it is the only one dropped
        assert_eq!(res.genes_to_keep, vec![true, true, true, true, false, true]);

        // Kept gene order is 0, 1, 2, 3, 5
        assert_eq!(res.auroc[0], vec![1.0, 0.5, 0.0, 0.5, 0.5]);
        assert_eq!(res.auroc[1], vec![1.0, 1.0, 0.5, 0.5, 0.0]);

        assert_eq!(res.median_auroc, vec![1.0, 0.75, 0.25, 0.5, 0.25]);
        assert_eq!(res.min_auroc, vec![1.0, 0.5, 0.0, 0.5, 0.0]);
        assert_eq!(res.max_auroc, vec![1.0, 1.0, 0.5, 0.5, 0.5]);

        // Gene 1 is only let down by rival A, gene 5 only by rival B
        assert_eq!(res.worst_comparison[1], 0);
        assert_eq!(res.worst_comparison[4], 1);

        // Competition ranks per comparison are [1,2,5,2,2] and [1,1,3,3,5]
        assert_eq!(res.min_rank, vec![1, 1, 3, 2, 2]);

        // Genes constant across a pair must not produce NaN Z-scores
        assert_eq!(res.z_scores[0][1], 0.0);
        assert_eq!(res.z_scores[0][3], 0.0);
        assert_eq!(res.z_scores[1][2], 0.0);
        assert!(res.z_scores.iter().flatten().all(|z| z.is_finite()));

        // Gene 0 is the only unambiguous marker, and it is the top one
        assert!(res.median_auroc[0] > res.median_auroc[1]);
        assert!(res.simes_p[0] < res.simes_p[2]);
        assert!(res.max_p[0] < res.max_p[1]);

        // Detection proportions are reported over the kept genes
        assert_eq!(res.prop_ref, vec![1.0, 1.0, 0.0, 1.0, 1.0]);
        assert_eq!(res.prop_other[0], vec![0.0, 1.0, 1.0, 1.0, 1.0]);
    }

    /// The three groups of [one_vs_many_counts]: reference, rival A, rival B.
    fn three_groups() -> Vec<Vec<usize>> {
        vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7], vec![8, 9, 10, 11]]
    }

    /// Open readers over a cell store and its gene store transpose.
    ///
    /// ### Params
    ///
    /// * `cells` - Guard owning the cell store path
    /// * `genes` - Guard owning the gene store path
    /// * `dense` - `dense[cell][gene]` raw counts
    ///
    /// ### Returns
    ///
    /// `(cell reader, gene reader)`.
    fn readers_for(
        cells: &TempPath,
        genes: &TempPath,
        dense: &[Vec<u32>],
    ) -> (ParallelSparseReader, ParallelSparseReader) {
        let cell_reader = reader_for(cells, dense);
        write_gene_file(
            cells.to_str().unwrap(),
            genes.to_str().unwrap(),
            None,
            ChunkCodec::Lz4,
            false,
        )
        .expect("gene file");
        let gene_reader = ParallelSparseReader::new(genes.to_str().unwrap()).expect("reader opens");
        (cell_reader, gene_reader)
    }

    /// Against a single rival the one-vs-many arm must agree bit for bit with
    /// the pairwise entry point, which ranks the cell store with its own
    /// kernel.
    #[test]
    fn test_one_vs_many_matches_pairwise() {
        let cells = NamedTempFile::with_suffix(".bin").unwrap().into_temp_path();
        let genes = NamedTempFile::with_suffix(".bin").unwrap().into_temp_path();
        let (cell_reader, gene_reader) = readers_for(&cells, &genes, &one_vs_many_counts());
        let groups = three_groups();

        let multi = calculate_dge_one_vs_many_auroc(
            &gene_reader,
            &groups[..2],
            &[0],
            0.5,
            "greater",
            true,
            0,
        )
        .expect("one-vs-many runs")
        .remove(0);

        let pairwise = calculate_dge_grps_mann_whitney(
            &cell_reader,
            &groups[0],
            &groups[1],
            0.5,
            "greater",
            true,
            0,
        )
        .expect("pairwise runs");

        assert_eq!(multi.genes_to_keep, pairwise.genes_to_keep);
        assert_eq!(multi.auroc[0], pairwise.auroc);
        assert_eq!(multi.z_scores[0], pairwise.z_scores);
        assert_eq!(multi.lfc[0], pairwise.lfc);
        assert_eq!(multi.prop_ref, pairwise.prop1);
        assert_eq!(multi.prop_other[0], pairwise.prop2);
    }

    /// Every reference arm out of one scan: each comparison matches the
    /// pairwise test on its own two groups, where both keep the gene, and
    /// swapping the roles mirrors the AUROC.
    #[test]
    fn test_one_vs_many_all_references() {
        let cells = NamedTempFile::with_suffix(".bin").unwrap().into_temp_path();
        let genes = NamedTempFile::with_suffix(".bin").unwrap().into_temp_path();
        let (cell_reader, gene_reader) = readers_for(&cells, &genes, &one_vs_many_counts());
        let groups = three_groups();

        let res = calculate_dge_one_vs_many_auroc(
            &gene_reader,
            &groups,
            &[0, 1, 2],
            0.0,
            "twosided",
            true,
            0,
        )
        .expect("one-vs-many runs");
        assert_eq!(res.len(), 3);

        for (r, arm) in res.iter().enumerate() {
            let rivals: Vec<usize> = (0..3).filter(|&k| k != r).collect();
            for (c, &k) in rivals.iter().enumerate() {
                let pairwise = calculate_dge_grps_mann_whitney(
                    &cell_reader,
                    &groups[r],
                    &groups[k],
                    0.0,
                    "twosided",
                    true,
                    0,
                )
                .expect("pairwise runs");

                // min_proportion 0 keeps every gene on both sides
                assert_eq!(arm.auroc[c], pairwise.auroc, "ref {r} vs {k}");
                assert_eq!(arm.z_scores[c], pairwise.z_scores, "ref {r} vs {k}");
                assert_eq!(arm.lfc[c], pairwise.lfc, "ref {r} vs {k}");

                let mirror = &res[k];
                let c_back = (0..3).filter(|&j| j != k).position(|j| j == r).unwrap();
                for (a, b) in arm.auroc[c].iter().zip(&mirror.auroc[c_back]) {
                    assert_relative_eq!(*a, 1.0 - *b, epsilon = 1e-6);
                }
            }
        }
    }

    /// Filtering out every gene is an empty result rather than an error or a
    /// panic.
    #[test]
    fn test_one_vs_many_all_genes_filtered() {
        let cells = NamedTempFile::with_suffix(".bin").unwrap().into_temp_path();
        let genes = NamedTempFile::with_suffix(".bin").unwrap().into_temp_path();
        let (_, reader) = readers_for(&cells, &genes, &one_vs_many_counts());

        // Nothing clears a proportion above 1.0
        let res = calculate_dge_one_vs_many_auroc(
            &reader,
            &three_groups(),
            &[0],
            1.5,
            "greater",
            true,
            0,
        )
        .expect("one-vs-many runs")
        .remove(0);

        assert!(res.genes_to_keep.iter().all(|&keep| !keep));
        assert_eq!(res.auroc.len(), 2);
        assert!(res.auroc.iter().all(|a| a.is_empty()));
        assert!(res.median_auroc.is_empty());
    }

    /// An out-of-range reference arm is an error, not a panic.
    #[test]
    fn test_one_vs_many_reference_out_of_range() {
        let cells = NamedTempFile::with_suffix(".bin").unwrap().into_temp_path();
        let genes = NamedTempFile::with_suffix(".bin").unwrap().into_temp_path();
        let (_, reader) = readers_for(&cells, &genes, &one_vs_many_counts());

        assert!(matches!(
            calculate_dge_one_vs_many_auroc(
                &reader,
                &three_groups(),
                &[3],
                0.5,
                "greater",
                true,
                0
            ),
            Err(ScErrors::DgeReferenceOutOfRange {
                reference: 3,
                n_groups: 3
            })
        ));
    }

    /// Each one-vs-rest arm is the pairwise test of that group against all
    /// other grouped cells, including the per-arm gene filter. Cells in no
    /// group are ignored on both sides.
    #[test]
    fn test_one_vs_rest_matches_pairwise() {
        let cells = NamedTempFile::with_suffix(".bin").unwrap().into_temp_path();
        let genes = NamedTempFile::with_suffix(".bin").unwrap().into_temp_path();
        let (cell_reader, gene_reader) = readers_for(&cells, &genes, &one_vs_many_counts());

        // cell 3 and cell 11 sit in no group
        let groups = vec![vec![0, 1, 2], vec![4, 5, 6, 7], vec![8, 9, 10]];

        let res =
            calculate_dge_one_vs_rest_mann_whitney(&gene_reader, &groups, 0.6, "greater", true, 0)
                .expect("one-vs-rest runs");
        assert_eq!(res.len(), 3);

        for (g, arm) in res.iter().enumerate() {
            let rest: Vec<usize> = groups
                .iter()
                .enumerate()
                .filter(|&(h, _)| h != g)
                .flat_map(|(_, cells)| cells.iter().copied())
                .collect();
            let pairwise = calculate_dge_grps_mann_whitney(
                &cell_reader,
                &groups[g],
                &rest,
                0.6,
                "greater",
                true,
                0,
            )
            .expect("pairwise runs");

            assert_eq!(arm.genes_to_keep, pairwise.genes_to_keep, "group {g}");
            assert_eq!(arm.auroc, pairwise.auroc, "group {g}");
            assert_eq!(arm.z_scores, pairwise.z_scores, "group {g}");
            assert_eq!(arm.prop1, pairwise.prop1, "group {g}");
            assert_eq!(arm.prop2, pairwise.prop2, "group {g}");
            assert_eq!(arm.fdr, pairwise.fdr, "group {g}");
            // the rest mean comes from a subtraction rather than a direct sum
            for (a, b) in arm.lfc.iter().zip(&pairwise.lfc) {
                assert_relative_eq!(*a, *b, epsilon = 1e-6);
            }
        }
    }

    /// The gene scan hands on the same genes, statistics and mask whether it
    /// reads the store in one batch or in batches of two genes.
    #[test]
    fn test_scan_genes_batch_invariant() {
        let cells = NamedTempFile::with_suffix(".bin").unwrap().into_temp_path();
        let genes = NamedTempFile::with_suffix(".bin").unwrap().into_temp_path();
        let (_, reader) = readers_for(&cells, &genes, &one_vs_many_counts());
        let layout = build_group_layout(&three_groups(), reader.dims().total_cells).unwrap();

        let scan = |batch_nnz: usize| {
            let mut out = Vec::new();
            let mask = scan_genes_by_group(
                &reader,
                &layout,
                |s| s.nnz[0] > 0,
                |s| (s.nnz.clone(), s.sum.clone(), s.u_rest(0)),
                |gene, row| out.push((gene, row)),
                batch_nnz,
                Verbosity::Quiet,
            )
            .unwrap();
            (mask, out)
        };
        // one thread, so the floor is the two densest genes per batch
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let (one, many) = pool.install(|| (scan(usize::MAX), scan(1)));
        assert!(one.0.iter().any(|&k| !k));
        assert_eq!(one, many);
    }

    /// The streamed two-group statistics do not depend on the cell batch, and
    /// equal the rank sums of the two groups concatenated into one CSR.
    #[test]
    fn test_two_group_rank_stats_batch_invariant() {
        use crate::sc_analysis::fast_ranking::csr_rank_sum_stats_two_groups;

        // 40 cells x 12 genes, small counts so ties are plentiful
        let mut state = 0x2545_f491_u64;
        let dense: Vec<Vec<u32>> = (0..40)
            .map(|_| {
                (0..12)
                    .map(|_| {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let r = (state >> 33) % 7;
                        if r < 3 { 0 } else { r as u32 - 2 }
                    })
                    .collect()
            })
            .collect();
        let cells = NamedTempFile::with_suffix(".bin").unwrap().into_temp_path();
        let reader = reader_for(&cells, &dense);

        // unsorted on purpose; cells 0 and 39 sit in no group
        let g1: Vec<usize> = vec![17, 3, 25, 8, 30, 11, 1, 22];
        let g2: Vec<usize> = (2..39).filter(|c| !g1.contains(c)).rev().collect();
        // gene 5 dropped
        let genes_kept: Vec<usize> = (0..12).filter(|&g| g != 5).collect();

        let mut indptr = vec![0_usize];
        let mut indices: Vec<u32> = Vec::new();
        let mut data: Vec<f32> = Vec::new();
        for chunk in reader
            .read_cells_parallel(&[g1.clone(), g2.clone()].concat())
            .unwrap()
        {
            for (&g, &v) in chunk.indices.iter().zip(&chunk.data_norm) {
                if g != 5 {
                    indices.push(if g > 5 { g - 1 } else { g });
                    data.push(v);
                }
            }
            indptr.push(indices.len());
        }
        let n = g1.len() + g2.len();
        let expected = csr_rank_sum_stats_two_groups(&indptr, &indices, &data, g1.len(), n, 11);

        let mut kept_nnz = vec![0_usize; 11];
        for &g in &indices {
            kept_nnz[g as usize] += 1;
        }

        for batch in [1, 3, 7, 1 << 16] {
            let got = two_group_rank_stats(&reader, (&g1, &g2), &genes_kept, &kept_nnz, 12, batch)
                .unwrap();
            assert_eq!(got, expected, "batch {batch}");
        }
    }

    /// The scans need the gene store, so a cell store is a mode error.
    #[test]
    fn test_one_vs_rest_rejects_cell_store() {
        let cells = NamedTempFile::with_suffix(".bin").unwrap().into_temp_path();
        let reader = reader_for(&cells, &one_vs_many_counts());

        assert!(matches!(
            calculate_dge_one_vs_rest_mann_whitney(
                &reader,
                &three_groups(),
                0.5,
                "greater",
                true,
                0
            ),
            Err(ScErrors::ScData(ScDataErrors::ReaderModeMismatch { .. }))
        ));
    }

    /// String round trips for the AUC type, including the unrecognised case.
    #[test]
    fn test_parse_auc_type() {
        assert!(matches!(parse_auc_type("AUROC"), Some(AucType::Recovery)));
        assert!(matches!(parse_auc_type("aucell"), Some(AucType::Recovery)));
        assert!(matches!(
            parse_auc_type("wilcox"),
            Some(AucType::MannWhitney)
        ));
        assert!(matches!(
            parse_auc_type("aupr"),
            Some(AucType::AveragePrecision)
        ));
        assert!(parse_auc_type("nonsense").is_none());
    }

    /// The signed path equals two plain AUCell runs combined by hand, for
    /// every statistic, streaming or not; an empty half counts as zero.
    #[test]
    fn test_aucell_signed_matches_two_runs() {
        let dense: Vec<Vec<u32>> = vec![
            vec![5, 0, 3, 0, 11, 0, 2, 1],
            vec![0, 7, 0, 1, 0, 4, 0, 9],
            vec![1, 1, 0, 0, 6, 0, 0, 2],
            vec![3, 2, 8, 0, 0, 1, 4, 0],
        ];
        let temp = NamedTempFile::new().unwrap().into_temp_path();
        let reader = reader_for(&temp, &dense);
        let cells: Vec<usize> = (0..dense.len()).collect();

        let sigs = vec![
            SignatureGenes {
                positive: vec![0, 4],
                negative: vec![1, 7],
            },
            SignatureGenes {
                positive: vec![2, 6],
                negative: vec![],
            },
            SignatureGenes {
                positive: vec![],
                negative: vec![3],
            },
        ];

        for auc_type in [
            AucType::Recovery,
            AucType::MannWhitney,
            AucType::AveragePrecision,
        ] {
            let params = AucellParams::new(auc_type, Some(3), false, 0.5);
            let pos: Vec<Vec<usize>> = sigs.iter().map(|s| s.positive.clone()).collect();
            let neg: Vec<Vec<usize>> = sigs.iter().map(|s| s.negative.clone()).collect();
            let p = calculate_aucell(&reader, &pos, &cells, Some(params), 0).unwrap();
            let n = calculate_aucell(&reader, &neg, &cells, Some(params), 0).unwrap();

            for streaming in [false, true] {
                let got =
                    calculate_aucell_signed(&reader, &sigs, &cells, Some(params), streaming, 0)
                        .unwrap();
                for (i, sig) in sigs.iter().enumerate() {
                    for c in 0..cells.len() {
                        let pv = if sig.positive.is_empty() {
                            0.0
                        } else {
                            p[i][c]
                        };
                        let nv = if sig.negative.is_empty() {
                            0.0
                        } else {
                            n[i][c]
                        };
                        assert_relative_eq!(got[i][c], (pv - 0.5 * nv).max(0.0), epsilon = 1e-7);
                    }
                }
            }
        }
    }

    /// Standardised scores leave [0, 1], so the delta refuses them.
    #[test]
    fn test_aucell_signed_refuses_standardise() {
        let params = AucellParams::new(AucType::Recovery, None, true, 1.0);
        assert!(flatten_signed(&[], &params).is_err());
    }
}
