//! UCell signature scores (Andreatta and Carmona, Comput Struct Biotechnol J,
//! 2021; v2 in Bioinformatics, 2026), plus the two pieces UCell v2 introduced
//! that work for other scores as well: the signed delta score and the kNN
//! smoothing of per-cell scores.
//!
//! UCell is a Mann-Whitney U over the within-cell ranks, with the ranks capped
//! at `max_rank`. Only the stored values are ranked: undetected genes always
//! sit at `max_rank`, even in a cell with fewer than `max_rank` detected genes.
//! That is why this does not reuse the dense midranks of the AUCell path, where
//! the tied block of zeros can rank above the cap.

use rayon::prelude::*;
use serde::de::Error as _;
use serde::{Deserialize, Deserializer};
use std::time::Instant;

use crate::prelude::*;

////////////
// Consts //
////////////

/// Default rank cap. UCell's choice for 10x Chromium data, roughly the median
/// number of detected genes per cell; targeted panels and ADT data want it
/// lower.
const DEFAULT_MAX_RANK: usize = 1500;

/// Cells per read when streaming. Bounds the decoded cells held at once.
const STREAM_CHUNK_SIZE: usize = 50_000;

///////////
// Enums //
///////////

/// What to do with signature genes absent from the store
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MissingGenes {
    /// Count them as undetected, i.e. at the rank cap. Right for processed
    /// data where lowly detected genes were filtered out.
    #[default]
    Impute,
    /// Drop them from the signature. Right for targeted panels, where the
    /// gene was never measured.
    Skip,
}

/// Parse the missing gene handling
///
/// ### Params
///
/// * `s` - `"impute"` or `"skip"`
///
/// ### Returns
///
/// The [MissingGenes], or `None` for anything else.
pub fn parse_missing_genes(s: &str) -> Option<MissingGenes> {
    match s.to_lowercase().as_str() {
        "impute" => Some(MissingGenes::Impute),
        "skip" => Some(MissingGenes::Skip),
        _ => None,
    }
}

/// Deserialise the missing gene handling, checked through
/// [parse_missing_genes]
///
/// ### Params
///
/// * `d` - The deserialiser, holding `"impute"` or `"skip"`
///
/// ### Returns
///
/// The [MissingGenes], or an error naming the unrecognised value.
pub fn de_missing_genes<'de, D: Deserializer<'de>>(d: D) -> Result<MissingGenes, D::Error> {
    let s = String::deserialize(d)?;
    parse_missing_genes(&s).ok_or_else(|| {
        D::Error::custom(format!(
            "missing_genes must be 'impute' or 'skip', got '{s}'"
        ))
    })
}

////////////
// Params //
////////////

/// Parameters for UCell
///
/// Deserialises from the Python `UcellParams` bundle; missing keys take the
/// defaults.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(default)]
pub struct UcellParams {
    /// Rank cap. Ranks past it, and every undetected gene, count as
    /// `max_rank`.
    pub max_rank: usize,
    /// Weight of the negative half of a signature in the delta score, see
    /// [signed_delta].
    pub w_neg: f32,
    /// What to do with signature genes absent from the store.
    #[serde(deserialize_with = "de_missing_genes")]
    pub missing_genes: MissingGenes,
}

impl Default for UcellParams {
    /// UCell's defaults: a cap of 1500, `w_neg = 1`, missing genes imputed.
    ///
    /// ### Returns
    ///
    /// The default [UcellParams]
    fn default() -> Self {
        Self {
            max_rank: DEFAULT_MAX_RANK,
            w_neg: 1.0,
            missing_genes: MissingGenes::default(),
        }
    }
}

impl UcellParams {
    /// Construct the parameters.
    ///
    /// ### Params
    ///
    /// * `max_rank` - Rank cap.
    /// * `w_neg` - Weight of the negative half of a signature.
    /// * `missing_genes` - What to do with genes absent from the store.
    ///
    /// ### Returns
    ///
    /// The populated [UcellParams]
    pub fn new(max_rank: usize, w_neg: f32, missing_genes: MissingGenes) -> Self {
        Self {
            max_rank,
            w_neg,
            missing_genes,
        }
    }
}

/// A UCell signature: gene indices of both halves plus how many requested
/// genes of each half the store does not have.
#[derive(Clone, Debug, Default)]
pub struct UcellSignature {
    /// Gene indices of the positive half
    pub positive: Vec<usize>,
    /// Gene indices of the negative half
    pub negative: Vec<usize>,
    /// Positive genes absent from the store; imputed or ignored per
    /// [MissingGenes]
    pub n_missing_pos: usize,
    /// Negative genes absent from the store; imputed or ignored per
    /// [MissingGenes]
    pub n_missing_neg: usize,
}

/////////////
// Helpers //
/////////////

/// The delta score of a signed signature
///
/// The single definition of UCell v2's combination of a positive and a
/// negative score, shared with signed AUCell. Clipped at zero, so it only
/// makes sense for scores in `[0, 1]`.
///
/// ### Params
///
/// * `pos` - Score of the positive half, `0` if it is empty
/// * `neg` - Score of the negative half, `0` if it is empty
/// * `w_neg` - Weight of the negative half
///
/// ### Returns
///
/// `max(0, pos - w_neg * neg)`
#[inline]
pub fn signed_delta(pos: f32, neg: f32, w_neg: f32) -> f32 {
    (pos - w_neg * neg).max(0.0)
}

/// Check every signature index against the gene axis
///
/// The kernel indexes a dense row directly, so an out of range gene has to
/// error here rather than panic inside a rayon worker.
///
/// ### Params
///
/// * `sigs` - The signatures
/// * `n_genes` - Number of genes, the exclusive bound
///
/// ### Returns
///
/// `Ok(())`, or [CoreErrors::SliceIndexOutOfBounds] for the first offending
/// index.
fn validate_signatures(sigs: &[UcellSignature], n_genes: usize) -> Result<(), ScErrors> {
    for sig in sigs {
        if let Some(&gene) = sig
            .positive
            .iter()
            .chain(&sig.negative)
            .find(|&&g| g >= n_genes)
        {
            return Err(CoreErrors::SliceIndexOutOfBounds {
                index: gene,
                len: n_genes,
            }
            .into());
        }
    }
    Ok(())
}

/// Write one cell's capped descending midranks into the dense rank row
///
/// `entries` holds `(sort key, gene)` of the stored values, the key being
/// monotone in the value (raw counts as `u32`, or the bits of a non-negative
/// `f32`). Tie blocks get the average of the ranks they span. A block whose
/// average lands past the cap is left at the cap, which is
/// `min(midrank, max_rank)`, and since blocks come out in rank order the scan
/// stops at the first one.
///
/// ### Params
///
/// * `entries` - The cell's stored values, sorted in place
/// * `max_rank` - Rank cap
/// * `ranks` - Dense row, `max_rank` everywhere on entry; the written genes
///   are pushed to `touched`
/// * `touched` - Genes written, so the caller can reset them
fn rank_cell_capped(
    entries: &mut [(u32, u32)],
    max_rank: f64,
    ranks: &mut [f64],
    touched: &mut Vec<u32>,
) {
    entries.sort_unstable_by_key(|e| std::cmp::Reverse(e.0));

    let n = entries.len();
    let mut i = 0;
    while i < n {
        let start = i;
        let key = entries[i].0;
        while i < n && entries[i].0 == key {
            i += 1;
        }
        let midrank = (start + 1 + i) as f64 / 2.0;
        if midrank > max_rank {
            break;
        }
        for &(_, gene) in &entries[start..i] {
            ranks[gene as usize] = midrank;
            touched.push(gene);
        }
    }
}

/// UCell score of one half of a signature
///
/// `1 - (sum r - n(n + 1) / 2) / (n * max_rank - n(n + 1) / 2)`, the U
/// statistic normalised by its attainable maximum, in `f64`.
///
/// ### Params
///
/// * `ranks` - The cell's capped ranks
/// * `genes` - Gene indices of the half
/// * `n_imputed` - Genes counted at the cap on top of `genes`
/// * `max_rank` - Rank cap
///
/// ### Returns
///
/// The score, `0` for an empty half or when the normaliser is zero.
fn half_score(ranks: &[f64], genes: &[usize], n_imputed: usize, max_rank: f64) -> f32 {
    let n = (genes.len() + n_imputed) as f64;
    let s_min = n * (n + 1.0) / 2.0;
    let s_max = n * max_rank;
    if s_max == s_min {
        return 0.0;
    }

    let rank_sum = genes.iter().map(|&g| ranks[g]).sum::<f64>() + n_imputed as f64 * max_rank;

    (1.0 - (rank_sum - s_min) / (s_max - s_min)) as f32
}

/// Per-thread scratch of the UCell kernel
struct UcellScratch {
    /// `(sort key, gene)` of the cell's stored values
    entries: Vec<(u32, u32)>,
    /// Dense capped ranks, `max_rank` outside `touched`
    ranks: Vec<f64>,
    /// Genes written into `ranks` by the current cell
    touched: Vec<u32>,
}

impl UcellScratch {
    /// Allocate the scratch for one thread.
    ///
    /// ### Params
    ///
    /// * `n_genes` - Size of the gene axis
    /// * `max_rank` - Rank cap, the resting value of `ranks`
    ///
    /// ### Returns
    ///
    /// The scratch
    fn new(n_genes: usize, max_rank: f64) -> Self {
        Self {
            entries: Vec::new(),
            ranks: vec![max_rank; n_genes],
            touched: Vec::new(),
        }
    }
}

/// Score one cell against every signature
///
/// The caller fills `scratch.entries`; everything else is reset before
/// returning.
///
/// ### Params
///
/// * `scratch` - The thread's scratch, `entries` holding the cell
/// * `sigs` - The signatures
/// * `params` - The UCell parameters
///
/// ### Returns
///
/// One delta score per signature.
fn score_cell(
    scratch: &mut UcellScratch,
    sigs: &[UcellSignature],
    params: &UcellParams,
) -> Vec<f32> {
    let max_rank = params.max_rank as f64;
    rank_cell_capped(
        &mut scratch.entries,
        max_rank,
        &mut scratch.ranks,
        &mut scratch.touched,
    );

    let impute = params.missing_genes == MissingGenes::Impute;
    let scores = sigs
        .iter()
        .map(|sig| {
            let (miss_pos, miss_neg) = if impute {
                (sig.n_missing_pos, sig.n_missing_neg)
            } else {
                (0, 0)
            };
            let pos = half_score(&scratch.ranks, &sig.positive, miss_pos, max_rank);
            let neg = half_score(&scratch.ranks, &sig.negative, miss_neg, max_rank);
            signed_delta(pos, neg, params.w_neg)
        })
        .collect();

    for &gene in &scratch.touched {
        scratch.ranks[gene as usize] = max_rank;
    }
    scratch.touched.clear();

    scores
}

/// Check the parameters
///
/// ### Params
///
/// * `params` - The UCell parameters
///
/// ### Returns
///
/// `Ok(())`, or [CoreErrors::InvalidArgument].
fn validate_params(params: &UcellParams) -> Result<(), ScErrors> {
    if params.max_rank == 0 {
        return Err(CoreErrors::InvalidArgument("max_rank must be at least 1".into()).into());
    }
    if params.w_neg.is_nan() || params.w_neg < 0.0 {
        return Err(CoreErrors::InvalidArgument("w_neg must be non-negative".into()).into());
    }
    Ok(())
}

/// Transpose cells x signatures into signatures x cells, appending
///
/// ### Params
///
/// * `per_cell` - One score per signature for each cell
/// * `out` - One row per signature, extended in place
fn append_by_signature(per_cell: Vec<Vec<f32>>, out: &mut [Vec<f32>]) {
    for cell in per_cell {
        for (row, score) in out.iter_mut().zip(cell) {
            row.push(score);
        }
    }
}

//////////
// Main //
//////////

/// Calculate UCell scores over a cell-based store
///
/// Ranks each cell's raw counts (the within-cell order of the raw and the
/// log-normalised counts is the same) and scores every signature. A
/// signature with a negative half returns the delta score, see
/// [signed_delta]. Parallel over cells.
///
/// ### Params
///
/// * `reader` - Reader over the cell-based count store
/// * `sigs` - The signatures; every index must address a gene of the store
/// * `cells_to_keep` - Indices of the cells to score
/// * `params` - Optional [UcellParams], defaults if `None`
/// * `streaming` - Read the cells in chunks of 50,000
/// * `verbose` - If `0` -> silent or `1` for normal verbosity, `2` for
///   detailed verbosity.
///
/// ### Returns
///
/// UCell scores in the form signatures x cells.
///
/// ### References
///
/// Andreatta and Carmona, Comput Struct Biotechnol J, 2021; Andreatta and
/// Carmona, Bioinformatics, 2026
pub fn calculate_ucell<S: SingleCellReading>(
    reader: &S,
    sigs: &[UcellSignature],
    cells_to_keep: &[usize],
    params: Option<UcellParams>,
    streaming: bool,
    verbose: usize,
) -> Result<Vec<Vec<f32>>, ScErrors> {
    let verbosity = parse_verbosity_level(verbose);
    let params = params.unwrap_or_default();
    validate_params(&params)?;

    let n_genes = reader.dims().total_genes;
    validate_signatures(sigs, n_genes)?;

    let chunk_size = if streaming {
        STREAM_CHUNK_SIZE
    } else {
        cells_to_keep.len().max(1)
    };
    let total_chunks = cells_to_keep.len().div_ceil(chunk_size);
    let max_rank = params.max_rank as f64;
    let mut results: Vec<Vec<f32>> = vec![Vec::with_capacity(cells_to_keep.len()); sigs.len()];

    for (chunk_idx, chunk) in cells_to_keep.chunks(chunk_size).enumerate() {
        let start = Instant::now();
        let cells = reader.read_cells_parallel(chunk)?;

        let per_cell: Vec<Vec<f32>> = cells
            .par_iter()
            .map_init(
                || UcellScratch::new(n_genes, max_rank),
                |scratch, cell| {
                    scratch.entries.clear();
                    scratch.entries.extend(
                        (0..cell.indices.len()).map(|i| (cell.data_raw.get(i), cell.indices[i])),
                    );
                    score_cell(scratch, sigs, &params)
                },
            )
            .collect();
        append_by_signature(per_cell, &mut results);

        if verbosity.normal_verbosity() {
            println!(
                "UCell: chunk {} of {} (took {:.2?})",
                chunk_idx + 1,
                total_chunks,
                start.elapsed()
            );
        }
    }

    Ok(results)
}

/// Calculate UCell scores on in-memory counts, e.g. meta cells
///
/// Ranks `data_2`, which has to hold non-negative counts (raw meta cell
/// counts, as the Python and R bindings hand them over). Same kernel as
/// [calculate_ucell].
///
/// ### Params
///
/// * `matrix` - Sparse matrix (cells x genes), CSR or CSC; `data_2` holds the
///   counts to rank
/// * `sigs` - The signatures; every index must address a column
/// * `params` - Optional [UcellParams], defaults if `None`
/// * `verbose` - If `0` -> silent, else prints the runtime
///
/// ### Returns
///
/// UCell scores in the form signatures x cells.
///
/// ### References
///
/// Andreatta and Carmona, Bioinformatics, 2026
pub fn calculate_ucell_in_memory<T>(
    matrix: &CompressedSparseData2<T, f32>,
    sigs: &[UcellSignature],
    params: Option<UcellParams>,
    verbose: usize,
) -> Result<Vec<Vec<f32>>, ScErrors>
where
    T: BixverseNumeric,
{
    let verbosity = parse_verbosity_level(verbose);
    let params = params.unwrap_or_default();
    validate_params(&params)?;

    let start = Instant::now();
    let csr = match matrix.cs_type {
        CompressedSparseFormat::Csr => std::borrow::Cow::Borrowed(matrix),
        CompressedSparseFormat::Csc => std::borrow::Cow::Owned(matrix.transform()),
    };
    let (n_cells, n_genes) = csr.shape;
    validate_signatures(sigs, n_genes)?;
    let data = csr.data_2.as_ref().ok_or(CoreErrors::Data2NotAvailable)?;
    let max_rank = params.max_rank as f64;

    let per_cell: Vec<Vec<f32>> = (0..n_cells)
        .into_par_iter()
        .map_init(
            || UcellScratch::new(n_genes, max_rank),
            |scratch, row| {
                let (lo, hi) = (csr.indptr[row] as usize, csr.indptr[row + 1] as usize);
                scratch.entries.clear();
                // non-negative f32 bits sort like the values
                scratch
                    .entries
                    .extend((lo..hi).map(|i| (data[i].to_bits(), csr.indices[i])));
                score_cell(scratch, sigs, &params)
            },
        )
        .collect();

    let mut results: Vec<Vec<f32>> = vec![Vec::with_capacity(n_cells); sigs.len()];
    append_by_signature(per_cell, &mut results);

    if verbosity.normal_verbosity() {
        println!("UCell: scored {} cells in {:.2?}", n_cells, start.elapsed());
    }

    Ok(results)
}

/// Smooth per-cell scores over a kNN graph
///
/// UCell v2's kNN smoothing, for any score: each cell becomes the weighted
/// mean of itself and its first `k` neighbours, the `r`-th neighbour weighted
/// `(1 - decay)^r` and the cell itself `1`. `decay = 0` is the plain mean over
/// the neighbourhood, `decay = 1` leaves the scores alone. Parallel over
/// cells.
///
/// ### Params
///
/// * `scores` - Row-major scores, cells x score columns
/// * `n_cols` - Number of score columns
/// * `knn` - Row-major neighbour indices, cells x `k_knn`, nearest first, self
///   excluded
/// * `k_knn` - Neighbours per row in `knn`
/// * `k` - Neighbours to use, at most `k_knn`
/// * `decay` - Weight decay per neighbour rank, in `[0, 1]`
/// * `up_only` - Keep the larger of the original and the smoothed score
///
/// ### Returns
///
/// The smoothed scores, same layout as `scores`.
///
/// ### References
///
/// Andreatta and Carmona, Bioinformatics, 2026
pub fn smooth_scores_knn<T>(
    scores: &[T],
    n_cols: usize,
    knn: &[u32],
    k_knn: usize,
    k: usize,
    decay: f64,
    up_only: bool,
) -> Result<Vec<T>, ScErrors>
where
    T: BixverseFloat + Send + Sync,
{
    let n_cells = scores.len().checked_div(n_cols).unwrap_or(0);
    let n_knn_rows = knn.len().checked_div(k_knn).unwrap_or(0);
    if n_cells != n_knn_rows {
        return Err(ScErrors::ScoreKnnRowMismatch {
            n_cells,
            n_knn_rows,
        });
    }
    if k > k_knn {
        return Err(CoreErrors::InvalidArgument(format!(
            "k ({k}) exceeds the neighbours in the kNN ({k_knn})"
        ))
        .into());
    }
    if !(0.0..=1.0).contains(&decay) {
        return Err(
            CoreErrors::InvalidArgument(format!("decay must lie in [0, 1], got {decay}")).into(),
        );
    }
    if let Some(&bad) = knn.iter().find(|&&j| j as usize >= n_cells) {
        return Err(CoreErrors::SliceIndexOutOfBounds {
            index: bad as usize,
            len: n_cells,
        }
        .into());
    }

    // powi(0) is 1, so decay = 1 keeps the cell alone rather than 0/0
    let weights: Vec<T> = (0..=k)
        .map(|r| T::from_f64((1.0 - decay).powi(r as i32)).expect("finite weight"))
        .collect();
    let total = weights.iter().fold(T::zero(), |acc, &w| acc + w);

    let mut out = vec![T::zero(); scores.len()];
    out.par_chunks_mut(n_cols.max(1))
        .enumerate()
        .for_each(|(cell, row)| {
            let own = &scores[cell * n_cols..(cell + 1) * n_cols];
            for (acc, &v) in row.iter_mut().zip(own) {
                *acc = weights[0] * v;
            }
            for (r, &nb) in knn[cell * k_knn..cell * k_knn + k].iter().enumerate() {
                let w = weights[r + 1];
                let nb = nb as usize;
                for (acc, &v) in row.iter_mut().zip(&scores[nb * n_cols..(nb + 1) * n_cols]) {
                    *acc += w * v;
                }
            }
            for (acc, &v) in row.iter_mut().zip(own) {
                *acc /= total;
                if up_only && v > *acc {
                    *acc = v;
                }
            }
        });

    Ok(out)
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    /// Score one cell given as a dense count row, the kernel's own path.
    fn score_dense(row: &[u32], sigs: &[UcellSignature], params: &UcellParams) -> Vec<f32> {
        let mut scratch = UcellScratch::new(row.len(), params.max_rank as f64);
        scratch.entries.extend(
            row.iter()
                .enumerate()
                .filter(|(_, v)| **v > 0)
                .map(|(g, &v)| (v, g as u32)),
        );
        score_cell(&mut scratch, sigs, params)
    }

    /// Reference capped rank of one gene, straight off the definition.
    fn reference_rank(row: &[u32], gene: usize, max_rank: f64) -> f64 {
        let v = row[gene];
        if v == 0 {
            return max_rank;
        }
        let above = row.iter().filter(|&&x| x > v).count();
        let tied = row.iter().filter(|&&x| x == v).count();
        let midrank = above as f64 + (tied as f64 + 1.0) / 2.0;
        midrank.min(max_rank)
    }

    /// Reference half score from the definition.
    fn reference_half(row: &[u32], genes: &[usize], n_imputed: usize, max_rank: f64) -> f32 {
        let n = (genes.len() + n_imputed) as f64;
        let s_min = n * (n + 1.0) / 2.0;
        let s_max = n * max_rank;
        if s_max == s_min {
            return 0.0;
        }
        let sum: f64 = genes
            .iter()
            .map(|&g| reference_rank(row, g, max_rank))
            .sum::<f64>()
            + n_imputed as f64 * max_rank;
        (1.0 - (sum - s_min) / (s_max - s_min)) as f32
    }

    /// A signature with nothing missing.
    fn sig(pos: &[usize], neg: &[usize]) -> UcellSignature {
        UcellSignature {
            positive: pos.to_vec(),
            negative: neg.to_vec(),
            ..Default::default()
        }
    }

    /// Ties straddling the cap and zeros pinned at the cap, against the
    /// definition.
    #[test]
    fn test_ucell_matches_the_definition() {
        // descending: 9 (rank 1), three 5s (ranks 2-4, midrank 3), two 3s
        // (ranks 5-6, midrank 5.5), then zeros
        let row = [5, 0, 9, 3, 5, 0, 3, 5, 0, 0];
        let sigs = [
            sig(&[2, 0], &[]),
            sig(&[3, 6, 1], &[]),
            sig(&[1, 8, 9], &[]),
            sig(&[0, 2, 4, 7], &[]),
        ];

        for max_rank in [2_usize, 3, 5, 6, 8, 20] {
            let params = UcellParams::new(max_rank, 1.0, MissingGenes::Impute);
            let got = score_dense(&row, &sigs, &params);
            for (s, &score) in sigs.iter().zip(&got) {
                // a set larger than the cap flips the normaliser negative;
                // the delta clips it, as pyUCell does
                let expected = reference_half(&row, &s.positive, 0, max_rank as f64).max(0.0);
                assert_relative_eq!(score, expected, epsilon = 1e-6);
            }
        }
    }

    /// A gene at the top scores 1, undetected genes score 0, and with fewer
    /// detected genes than the cap the zeros still sit at the cap.
    #[test]
    fn test_ucell_extremes_and_sparse_cell() {
        let row = [0, 7, 0, 0];
        let params = UcellParams::new(100, 1.0, MissingGenes::Impute);
        let got = score_dense(&row, &[sig(&[1], &[]), sig(&[0, 2], &[])], &params);
        assert_relative_eq!(got[0], 1.0, epsilon = 1e-6);
        assert_relative_eq!(got[1], 0.0, epsilon = 1e-6);
    }

    /// Imputed genes enter `n` and the rank sum at the cap; skipped ones do
    /// not.
    #[test]
    fn test_ucell_missing_genes_impute_vs_skip() {
        let row = [4, 2, 0, 1];
        let mut s = sig(&[0, 1], &[]);
        s.n_missing_pos = 2;

        let impute = UcellParams::new(3, 1.0, MissingGenes::Impute);
        let skip = UcellParams::new(3, 1.0, MissingGenes::Skip);

        assert_relative_eq!(
            score_dense(&row, std::slice::from_ref(&s), &impute)[0],
            reference_half(&row, &[0, 1], 2, 3.0),
            epsilon = 1e-6
        );
        assert_relative_eq!(
            score_dense(&row, std::slice::from_ref(&s), &skip)[0],
            reference_half(&row, &[0, 1], 0, 3.0),
            epsilon = 1e-6
        );
    }

    /// The delta clips at zero and weighs the negative half.
    #[test]
    fn test_ucell_signed_delta() {
        let row = [9, 8, 1, 2, 0, 0];
        let params = UcellParams::new(4, 0.5, MissingGenes::Impute);
        let got = score_dense(
            &row,
            &[sig(&[0, 1], &[2, 3]), sig(&[2, 3], &[0, 1]), sig(&[], &[0])],
            &params,
        );

        let top = reference_half(&row, &[0, 1], 0, 4.0);
        let low = reference_half(&row, &[2, 3], 0, 4.0);
        assert_relative_eq!(got[0], (top - 0.5 * low).max(0.0), epsilon = 1e-6);
        assert_relative_eq!(got[1], (low - 0.5 * top).max(0.0), epsilon = 1e-6);
        assert_eq!(got[2], 0.0);
    }

    /// `n * max_rank == n(n + 1) / 2` has no range to normalise by.
    #[test]
    fn test_ucell_degenerate_normaliser() {
        let params = UcellParams::new(1, 1.0, MissingGenes::Impute);
        assert_eq!(score_dense(&[3, 1], &[sig(&[0], &[])], &params)[0], 0.0);
    }

    /// The scratch is reused across cells and must not leak ranks.
    #[test]
    fn test_ucell_scratch_is_left_clean() {
        let params = UcellParams::new(3, 1.0, MissingGenes::Impute);
        let sigs = [sig(&[0, 1], &[])];
        let mut scratch = UcellScratch::new(4, 3.0);

        for row in [[5_u32, 4, 3, 2], [0, 0, 0, 1]] {
            scratch.entries.clear();
            scratch.entries.extend(
                row.iter()
                    .enumerate()
                    .filter(|(_, v)| **v > 0)
                    .map(|(g, &v)| (v, g as u32)),
            );
            let got = score_cell(&mut scratch, &sigs, &params);
            assert_relative_eq!(
                got[0],
                reference_half(&row, &[0, 1], 0, 3.0),
                epsilon = 1e-6
            );
            assert!(scratch.ranks.iter().all(|&r| r == 3.0));
        }
    }

    /// Write a cell-based store from dense raw counts and open it.
    fn reader_for(temp: &tempfile::TempPath, dense: &[Vec<u32>]) -> ParallelSparseReader {
        let (n_cells, n_genes) = (dense.len(), dense[0].len());
        let mut writer = bixverse_sc_data::store::writer::CellGeneSparseWriter::new(
            temp.to_str().unwrap(),
            true,
            n_cells,
            n_genes,
            1e4,
        )
        .expect("writer opens");
        for (cell_idx, row) in dense.iter().enumerate() {
            let idx: Vec<u32> = (0..n_genes as u32)
                .filter(|&g| row[g as usize] > 0)
                .collect();
            let raw: Vec<u32> = idx.iter().map(|&g| row[g as usize]).collect();
            writer
                .write_cell_chunk(CsrCellChunk::from_data(&raw, &idx, cell_idx, 1e4, true))
                .expect("write cell chunk");
        }
        writer.finalise().expect("finalise");
        ParallelSparseReader::new(temp.to_str().unwrap()).expect("reader opens")
    }

    /// The store path (streaming or not) and the in-memory path agree with
    /// the kernel on dense rows, in the order of `cells_to_keep`.
    #[test]
    fn test_ucell_store_and_in_memory_agree() {
        let dense: Vec<Vec<u32>> = vec![
            vec![5, 0, 3, 0, 11, 0, 2, 5],
            vec![0, 7, 0, 1, 0, 4, 0, 9],
            vec![1, 1, 0, 0, 6, 0, 0, 2],
            vec![0, 0, 0, 0, 0, 0, 0, 0],
        ];
        let mut s = sig(&[0, 4, 7], &[1, 5]);
        s.n_missing_pos = 1;
        let sigs = vec![s, sig(&[2, 3], &[])];
        let params = UcellParams::new(3, 1.0, MissingGenes::Impute);

        let temp = tempfile::NamedTempFile::new().unwrap().into_temp_path();
        let reader = reader_for(&temp, &dense);
        let cells = vec![2, 0, 3, 1];

        let mut indptr = vec![0_u64];
        let (mut indices, mut data) = (Vec::new(), Vec::new());
        for row in &dense {
            for (g, &v) in row.iter().enumerate().filter(|(_, v)| **v > 0) {
                indices.push(g as u32);
                data.push(v as f32);
            }
            indptr.push(indices.len() as u64);
        }
        let csr = CompressedSparseData2::from_parts(
            data.iter().map(|&v| v as u32).collect(),
            indices,
            indptr,
            Some(data),
            CompressedSparseFormat::Csr,
            (dense.len(), 8),
        );
        let in_memory = calculate_ucell_in_memory(&csr, &sigs, Some(params), 0).unwrap();

        for streaming in [false, true] {
            let got = calculate_ucell(&reader, &sigs, &cells, Some(params), streaming, 0).unwrap();
            for (pos, &cell) in cells.iter().enumerate() {
                let expected = score_dense(&dense[cell], &sigs, &params);
                for (j, &e) in expected.iter().enumerate() {
                    assert_relative_eq!(got[j][pos], e, epsilon = 1e-7);
                    assert_relative_eq!(in_memory[j][cell], e, epsilon = 1e-7);
                }
            }
        }

        let bad = vec![sig(&[8], &[])];
        assert!(calculate_ucell(&reader, &bad, &cells, Some(params), false, 0).is_err());
    }

    /// Dense `W S` reference for the smoother.
    fn reference_smooth(
        scores: &[f64],
        n_cols: usize,
        knn: &[u32],
        k_knn: usize,
        k: usize,
        decay: f64,
    ) -> Vec<f64> {
        let n = scores.len() / n_cols;
        let mut out = vec![0.0; scores.len()];
        for i in 0..n {
            let mut w_sum = 1.0;
            for c in 0..n_cols {
                out[i * n_cols + c] = scores[i * n_cols + c];
            }
            for r in 0..k {
                let w = (1.0 - decay).powi(r as i32 + 1);
                w_sum += w;
                let j = knn[i * k_knn + r] as usize;
                for c in 0..n_cols {
                    out[i * n_cols + c] += w * scores[j * n_cols + c];
                }
            }
            for c in 0..n_cols {
                out[i * n_cols + c] /= w_sum;
            }
        }
        out
    }

    /// Five cells, two score columns, three neighbours each.
    fn toy_knn() -> (Vec<f64>, Vec<u32>) {
        let scores = vec![0.1, 1.0, 0.5, 0.0, 0.9, 0.2, 0.3, 0.7, 0.0, 0.4];
        let knn = vec![1, 2, 3, 0, 4, 2, 4, 1, 0, 2, 0, 1, 3, 2, 1];
        (scores, knn)
    }

    /// Matches the dense reference, using fewer neighbours than cached.
    #[test]
    fn test_smooth_scores_match_reference() {
        let (scores, knn) = toy_knn();
        for (k, decay) in [(3, 0.1), (2, 0.5), (1, 0.0)] {
            let got = smooth_scores_knn(&scores, 2, &knn, 3, k, decay, false).unwrap();
            let expected = reference_smooth(&scores, 2, &knn, 3, k, decay);
            for (g, e) in got.iter().zip(&expected) {
                assert_relative_eq!(*g, *e, epsilon = 1e-12);
            }
        }
    }

    /// `decay = 1` is the identity; `up_only` never lowers a score.
    #[test]
    fn test_smooth_scores_identity_and_up_only() {
        let (scores, knn) = toy_knn();
        let same = smooth_scores_knn(&scores, 2, &knn, 3, 3, 1.0, false).unwrap();
        assert_eq!(same, scores);

        let up = smooth_scores_knn(&scores, 2, &knn, 3, 3, 0.1, true).unwrap();
        let plain = smooth_scores_knn(&scores, 2, &knn, 3, 3, 0.1, false).unwrap();
        for ((u, p), s) in up.iter().zip(&plain).zip(&scores) {
            assert_eq!(*u, p.max(*s));
        }
    }

    /// Shape, `k`, `decay` and index problems are errors, not panics.
    #[test]
    fn test_smooth_scores_rejects_bad_input() {
        let (scores, knn) = toy_knn();
        assert!(matches!(
            smooth_scores_knn(&scores, 2, &knn[..12], 3, 3, 0.1, false),
            Err(ScErrors::ScoreKnnRowMismatch {
                n_cells: 5,
                n_knn_rows: 4
            })
        ));
        assert!(smooth_scores_knn(&scores, 2, &knn, 3, 4, 0.1, false).is_err());
        assert!(smooth_scores_knn(&scores, 2, &knn, 3, 3, 1.5, false).is_err());
        let mut bad = knn.clone();
        bad[0] = 5;
        assert!(smooth_scores_knn(&scores, 2, &bad, 3, 3, 0.1, false).is_err());
    }
}
