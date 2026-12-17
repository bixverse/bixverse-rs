//! Single-cell module eigengenes and kME from a store: the parts of hdWGCNA's
//! `ModuleEigengenes` and `ModuleConnectivity` that read cells.
//!
//! Everything that only needs labels and a kME matrix is in
//! `bixverse_methods::methods::module_programmes`. Harmony-corrected eigengenes (`group.by.vars`)
//! are optional, see [`BatchCorrection`]. Not covered: `vars.to.regress`.
//!
//! Both functions stream over the cells and keep only sparse entries of the `data` layer, never a
//! cells x genes matrix. `ScaleData` stays sparse because a gene's zeros all take the value
//! `z0 = -mean / sd`, which the upper clip cannot reach, so only the non-zero entries differ from
//! it. The PCA then needs only the genes x genes cross-product of the scaled block.

use faer::{Mat, MatRef, Side};
use rayon::prelude::*;

use bixverse_core::errors::CoreErrors;

use crate::prelude::*;
use crate::sc_batch_correction::harmony_v2::{HarmonyParamsV2, harmony_v2};

/// Unassigned gene.
const NONE: u32 = u32::MAX;

/// A sparse data column whose variance, taken as `sum x^2 - n mean^2`, is below this share of
/// `sum x^2` is constant: the subtraction cancels to rounding noise, and the dense two-pass
/// computation reports such a column as constant too.
const CONSTANT_TOL: f64 = 1e-12;

/// An eigengene is centred in two passes, so only a variance at rounding level (`n eps^2` of its
/// mean square) means a constant column. A real signal on a large offset stays valid.
const EIGENGENE_CONSTANT_TOL: f64 = 1e-24;

/// Invalid-argument error in the single cell error type.
///
/// ### Params
///
/// * `msg` - What was wrong with the input
///
/// ### Returns
///
/// `ScErrors` wrapping `CoreErrors::InvalidArgument`.
fn invalid(msg: String) -> ScErrors {
    CoreErrors::InvalidArgument(msg).into()
}

/// Refuses a scale that is not a positive finite number: NaN passes every `<=` test, so it would
/// otherwise flow into the output as NaN.
///
/// ### Params
///
/// * `name` - Parameter name for the message
/// * `value` - The value to check
///
/// ### Returns
///
/// `Ok(())` when `value` is finite and positive.
fn check_positive_finite(name: &str, value: f64) -> Result<(), ScErrors> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(invalid(format!(
            "{name} must be positive and finite, got {value}"
        )))
    }
}

//////////////////////
// Shared streaming //
//////////////////////

/// Cells visited by a pass: the first `n` of the store, or an explicit list.
#[derive(Clone, Copy)]
enum Cells<'a> {
    /// Store cells `0..n`, without an index list.
    All(usize),
    /// Store indices in visiting order.
    Subset(&'a [usize]),
}

impl Cells<'_> {
    /// Number of visited cells.
    fn len(&self) -> usize {
        match self {
            Cells::All(n) => *n,
            Cells::Subset(cells) => cells.len(),
        }
    }

    /// Store index of the i-th visited cell.
    fn at(&self, i: usize) -> usize {
        match self {
            Cells::All(_) => i,
            Cells::Subset(cells) => cells[i],
        }
    }
}

/// Gene -> slot map, slots numbered module by module.
struct Layout {
    /// Slot of every gene on the store's gene axis, `NONE` for genes outside every set.
    slot: Vec<u32>,
    /// Module of every slot.
    module_of: Vec<u32>,
    /// First slot of every module, one past the last at the end.
    start: Vec<usize>,
}

impl Layout {
    /// Number the genes of the sets module by module.
    ///
    /// ### Params
    ///
    /// * `gene_sets` - Gene indices of every module
    /// * `n_genes` - Size of the store's gene axis
    ///
    /// ### Returns
    ///
    /// The layout, or an error for an out-of-range or repeated gene.
    fn new(gene_sets: &[Vec<usize>], n_genes: usize) -> Result<Self, ScErrors> {
        let mut slot = vec![NONE; n_genes];
        let mut module_of = Vec::new();
        let mut start = vec![0];
        for (module, genes) in gene_sets.iter().enumerate() {
            for &g in genes {
                if g >= n_genes {
                    return Err(invalid(format!(
                        "gene index {g} is out of range for {n_genes} genes"
                    )));
                }
                if slot[g] != NONE {
                    return Err(invalid(format!("gene {g} is in more than one gene set")));
                }
                slot[g] = module_of.len() as u32;
                module_of.push(module as u32);
            }
            start.push(module_of.len());
        }
        Ok(Self {
            slot,
            module_of,
            start,
        })
    }
}

/// `data` layer entries of one cell on the slotted genes, `ln(1 + x / total * target_size)` with
/// the total over all genes, sorted by slot. A cell without counts has no entries.
///
/// ### Params
///
/// * `reader` - Cell-major raw counts
/// * `cell` - Cell to read
/// * `slot` - Slot of every gene, `NONE` to skip it
/// * `target_size` - `scale.factor` of `NormalizeData`
/// * `out` - Cleared and filled with `(slot, value)`; reused across cells to avoid allocation
fn data_entries<S: SingleCellReading>(
    reader: &S,
    cell: usize,
    slot: &[u32],
    target_size: f64,
    out: &mut Vec<(u32, f64)>,
) -> Result<(), ScErrors> {
    out.clear();
    let chunk = reader.read_cell_raw(cell)?;
    let raw = |i: usize| f64::from(chunk.data_raw.get(i));
    let total: f64 = (0..chunk.indices.len()).map(raw).sum();
    if total == 0.0 {
        return Ok(());
    }
    for (i, &gene) in chunk.indices.iter().enumerate() {
        let s = slot[gene as usize];
        if s != NONE {
            out.push((s, (raw(i) / total * target_size).ln_1p()));
        }
    }
    out.sort_unstable_by_key(|e| e.0);
    Ok(())
}

/// Parallel fold over all cells with per-thread accumulators and a per-thread entry buffer.
///
/// ### Params
///
/// * `reader` - Cell-major raw counts
/// * `cells` - Cells to visit
/// * `slot` - Slot of every gene, `NONE` to skip it
/// * `target_size` - `scale.factor` of `NormalizeData`
/// * `init` - Fresh accumulator
/// * `step` - Folds the entries of the i-th visited cell into an accumulator
/// * `merge` - Combines two accumulators
///
/// ### Returns
///
/// The merged accumulator.
fn fold_cells<S, A>(
    reader: &S,
    cells: Cells<'_>,
    slot: &[u32],
    target_size: f64,
    init: impl Fn() -> A + Sync + Send,
    step: impl Fn(&mut A, usize, &[(u32, f64)]) + Sync + Send,
    merge: impl Fn(A, A) -> A + Sync + Send,
) -> Result<A, ScErrors>
where
    S: SingleCellReading,
    A: Send,
{
    (0..cells.len())
        .into_par_iter()
        .try_fold(
            || (init(), Vec::new()),
            |(mut acc, mut entries), i| {
                data_entries(reader, cells.at(i), slot, target_size, &mut entries)?;
                step(&mut acc, i, &entries);
                Ok::<_, ScErrors>((acc, entries))
            },
        )
        .map(|r| r.map(|(acc, _)| acc))
        .try_reduce_with(|a, b| Ok(merge(a, b)))
        .unwrap_or_else(|| Ok(init()))
}

/// Memory of the per-thread cross-product accumulators of `single_cell_module_eigengenes`.
///
/// Every thread of the fold holds one `m x m` matrix of `f64` per module of size `m`, so the
/// largest module dominates; the final reduction briefly holds a second set, which is not counted.
///
/// ### Params
///
/// * `gene_sets` - Gene indices of every programme
/// * `n_threads` - Rayon threads that fold cells
///
/// ### Returns
///
/// Estimated bytes, saturating.
fn cross_product_bytes(gene_sets: &[Vec<usize>], n_threads: usize) -> usize {
    gene_sets
        .iter()
        .map(|set| set.len().saturating_mul(set.len()).saturating_mul(8))
        .fold(0usize, usize::saturating_add)
        .saturating_mul(n_threads)
}

/// Elementwise `a += b`.
///
/// ### Params
///
/// * `a` - Accumulator, consumed
/// * `b` - Addend of the same length
///
/// ### Returns
///
/// `a` with `b` added.
fn add_into(mut a: Vec<f64>, b: Vec<f64>) -> Vec<f64> {
    a.iter_mut().zip(&b).for_each(|(x, y)| *x += y);
    a
}

////////////////
// Eigengenes //
////////////////

/// Most PCs per module handed to Harmony: the cap of Seurat's `RunPCA` (`npcs = 50`).
const MAX_HARMONY_PCS: usize = 50;

/// Fewest PCs that make a module eligible for Harmony. With `d_m = min(50, m - 1)` this excludes
/// modules under 3 genes (hdWGCNA's `RunHarmony` on a one-column embedding is degenerate).
const MIN_HARMONY_PCS: usize = 2;

/// Batch variables for Harmony-corrected eigengenes, hdWGCNA's `group.by.vars`.
///
/// ### Fields
///
/// * `labels` - One label vector per variable, each of length `n_cells` in store cell order. Values are level indices below `n_cells` (gaps are allowed, a hash or an id is not: Harmony sizes its tables by the largest label) with at least two levels used
/// * `params` - Harmony parameters, passed to [`harmony_v2`] unchanged. `None` takes the defaults with `k = min(round(n_cells / 30), 100)` (floor 1), as `RunHarmony` does; a given value is used as is, `k` included, so `HarmonyParamsV2::default()` (`k = 100`) fails on fewer than 100 cells. `k` of 0 is an error
/// * `seed` - Harmony seed, at most `u32::MAX`; module `p` runs with `seed + p`
pub struct BatchCorrection<'a> {
    /// One label vector per variable.
    pub labels: &'a [Vec<usize>],
    /// Harmony parameters, `None` for the defaults.
    pub params: Option<HarmonyParamsV2>,
    /// Harmony seed.
    pub seed: usize,
}

/// Module eigengenes of every cell, with the Harmony-corrected ones when batches were given.
///
/// ### Fields
///
/// * `uncorrected` - Cells x programmes, `ModuleEigengenes` without `group.by.vars`
/// * `corrected` - Same shape and column order, `Some` only when a [`BatchCorrection`] was given. Harmony works in f32, so these columns carry about 1e-7 relative rounding that `uncorrected` does not. A programme listed in `not_corrected` has its uncorrected column here
/// * `not_corrected` - Programmes left uncorrected because Harmony cannot act on them: fewer than 3 genes, or a constant eigengene
pub struct ModuleEigengenes {
    /// Cells x programmes.
    pub uncorrected: Mat<f64>,
    /// Same shape, `Some` when batches were given.
    pub corrected: Option<Mat<f64>>,
    /// Programmes Harmony did not act on.
    pub not_corrected: Vec<usize>,
}

impl ModuleEigengenes {
    /// The eigengenes kME, reassignment and hubs use: the corrected ones when they exist, as
    /// hdWGCNA does (`ModuleConnectivity(harmonized = TRUE)`).
    pub fn for_kme(&self) -> &Mat<f64> {
        self.corrected.as_ref().unwrap_or(&self.uncorrected)
    }
}

/// `min(round(n_cells / 30), 100)` clusters, floored at one.
fn default_harmony_k(n_cells: usize) -> usize {
    ((n_cells as f64 / 30.0).round() as usize).clamp(1, 100)
}

/// Check the batch labels, seed and Harmony parameters before any pass over the cells.
///
/// Harmony sizes its per-level tables by the largest label and adds offsets to the seed, so the
/// labels must be level indices below `n_cells` and the seed must fit in 32 bits; otherwise it
/// aborts in the allocator or overflows.
fn check_batch(batch: &BatchCorrection<'_>, n_cells: usize) -> Result<(), ScErrors> {
    if batch.labels.is_empty() {
        return Err(invalid("batch needs at least one variable".to_owned()));
    }
    if batch.seed > u32::MAX as usize {
        return Err(invalid(format!(
            "batch seed must fit in 32 bits, got {}",
            batch.seed
        )));
    }
    if batch.params.as_ref().is_some_and(|p| p.k == 0) {
        return Err(invalid(
            "Harmony k must be at least 1 (clusters), got 0".to_owned(),
        ));
    }
    for (v, labels) in batch.labels.iter().enumerate() {
        if labels.len() != n_cells {
            return Err(invalid(format!(
                "batch variable {v} has {} labels, expected n_cells = {n_cells}",
                labels.len()
            )));
        }
        if let Some(&top) = labels.iter().max().filter(|&&top| top >= n_cells) {
            return Err(invalid(format!(
                "batch variable {v} has label {top}, labels are level indices below n_cells = {n_cells}"
            )));
        }
        let mut seen = labels.clone();
        seen.sort_unstable();
        seen.dedup();
        if seen.len() < 2 {
            return Err(invalid(format!("batch variable {v} has a single level")));
        }
    }
    Ok(())
}

/// Module eigengenes of every cell, `ModuleEigengenes` of hdWGCNA with optional `group.by.vars`.
///
/// Per gene set the `data` layer (`ln(1 + x / total * target_size)`, the total over all genes) is
/// centred, scaled by the sample sd and clipped above at `scale_max` (Seurat `ScaleData`, no lower
/// clip), then the first principal component is taken without re-centring and multiplied by its
/// singular value. The sign is fixed by the correlation with the per-cell mean of the unscaled
/// data; a correlation of exactly zero keeps the eigenvector's own sign.
///
/// A gene with constant data gets no scale (`z = 0`), as `ScaleData` does for an all-zero gene. A
/// cell without counts counts as all zeros. An empty gene set gives a zero column, so columns stay
/// aligned with `gene_sets`. The gene sets must not overlap.
///
/// Results are reproducible to rounding, not bit for bit: the per-thread f64 reductions merge in a
/// scheduling-dependent order (relative differences near 1e-14). A module whose genes are all
/// constant has an eigengene of rounding noise, about 1e-15 in absolute value.
///
/// Memory is the genes x genes cross-product of every gene set per thread; the cells are streamed
/// three times (moments, cross-product, projections). Seurat's irlba PC1 and this exact one agree
/// to the irlba tolerance, measured in the tests.
///
/// ### Params
///
/// * `reader` - Cell-major raw counts
/// * `gene_sets` - Gene indices of every programme, grey included; see `module_gene_sets`
/// * `target_size` - `scale.factor` of `NormalizeData`
/// * `scale_max` - `scale.max` of `ScaleData`, `10` by default in Seurat
/// * `max_memory_bytes` - Budget for the cross-products (and, with `batch`, the PC embedding) as estimated below, `None` for no limit. It is not a bound on the process's peak memory: reading buffers, the output matrices and Harmony's own working copies are outside it. The estimate is
///   `8 * sum(m^2)` bytes per rayon thread over the module sizes `m`; the call returns an error
///   before reading any cell when it exceeds the budget, so the caller can split the module,
///   lower the thread count or raise the budget. With `batch` the budget also covers the PC
///   embedding of every module, `8 * n_cells * sum(d_m)` bytes with `d_m = min(50, m - 1)`; above
///   it the call returns an error naming the budget and the bytes needed
/// * `batch` - Batch variables, hdWGCNA's `group.by.vars`. Each module's PCs (up to 50, the
///   `RunPCA` default) go to [`harmony_v2`] as one embedding, and corrected PC1 is the module's
///   eigengene, signed like its uncorrected one. `None` gives no corrected eigengenes and the same
///   computation as before
///
/// ### Returns
///
/// [`ModuleEigengenes`], columns in the order of `gene_sets`.
pub fn single_cell_module_eigengenes<S: SingleCellReading>(
    reader: &S,
    gene_sets: &[Vec<usize>],
    target_size: f64,
    scale_max: f64,
    max_memory_bytes: Option<usize>,
    batch: Option<&BatchCorrection<'_>>,
) -> Result<ModuleEigengenes, ScErrors> {
    let dims = reader.dims();
    let n_cells = dims.total_cells;
    if n_cells < 2 {
        return Err(invalid("eigengenes need at least two cells".to_owned()));
    }
    check_positive_finite("target_size", target_size)?;
    // +inf is allowed: it switches the clip off
    if scale_max.is_nan() || scale_max <= 0.0 {
        return Err(invalid(format!(
            "scale_max must be positive, got {scale_max}"
        )));
    }
    let layout = Layout::new(gene_sets, dims.total_genes)?;
    if let Some(budget) = max_memory_bytes {
        let estimate = cross_product_bytes(gene_sets, rayon::current_num_threads());
        if estimate > budget {
            return Err(invalid(format!(
                "the cross-products need about {estimate} bytes, over the budget of {budget}"
            )));
        }
    }
    let (n_slots, n_programmes) = (layout.module_of.len(), gene_sets.len());
    let n = n_cells as f64;
    if let Some(batch) = batch {
        check_batch(batch, n_cells)?;
    }
    // PCs kept per module: one without batches, `min(50, m - 1)` (and below the cell count) with.
    let n_pcs: Vec<usize> = gene_sets
        .iter()
        .map(|set| match batch {
            None => 1,
            Some(_) => MAX_HARMONY_PCS
                .min(set.len().saturating_sub(1))
                .min(n_cells - 1)
                .max(1),
        })
        .collect();
    if let (Some(budget), Some(_)) = (max_memory_bytes, batch) {
        // shortcut: every module's PCs are held at once, so a budget below this fails; grouping the
        // modules with one extra pass over the cells per group would lift it (TODO, not built).
        // The budget is not a process bound: Harmony's own copies of the embedding, the f32 copy and
        // the output matrices are outside this estimate (measured in `dev/hdwgcna/benchmarks.md`)
        let need = 8usize
            .saturating_mul(n_cells)
            .saturating_mul(n_pcs.iter().sum::<usize>());
        if need > budget {
            return Err(invalid(format!(
                "the Harmony PC embedding needs {need} bytes, over the budget of {budget}"
            )));
        }
    }

    // Pass 1: moments of the data layer. Zeros add nothing, so sparse sums are exact.
    let (sum, sum_sq) = fold_cells(
        reader,
        Cells::All(n_cells),
        &layout.slot,
        target_size,
        || (vec![0.0; n_slots], vec![0.0; n_slots]),
        |(s, q), _, entries| {
            for &(j, x) in entries {
                s[j as usize] += x;
                q[j as usize] += x * x;
            }
        },
        |a, b| (add_into(a.0, b.0), add_into(a.1, b.1)),
    )?;
    let mean: Vec<f64> = sum.iter().map(|s| s / n).collect();
    let sd: Vec<f64> = (0..n_slots)
        .map(|j| {
            let ss = sum_sq[j] - sum[j] * mean[j];
            if ss <= CONSTANT_TOL * sum_sq[j] {
                1.0
            } else {
                (ss / (n - 1.0)).sqrt()
            }
        })
        .collect();
    let zero: Vec<f64> = (0..n_slots).map(|j| -mean[j] / sd[j]).collect();
    // A non-zero entry's departure from its gene's zero value after the clip.
    let shift = |j: u32, x: f64| {
        let j = j as usize;
        ((x - mean[j]) / sd[j]).min(scale_max) - zero[j]
    };

    // Pass 2: Z'Z of z = zero + shift, as n zero zero' + zero S' + S zero' + sum shift shift'.
    let sizes: Vec<usize> = layout.start.windows(2).map(|w| w[1] - w[0]).collect();
    let (mut gram, total_shift) = fold_cells(
        reader,
        Cells::All(n_cells),
        &layout.slot,
        target_size,
        || {
            (
                sizes.iter().map(|&m| vec![0.0; m * m]).collect::<Vec<_>>(),
                vec![0.0; n_slots],
            )
        },
        |(gram, total), _, entries| {
            for run in entries
                .chunk_by(|a, b| layout.module_of[a.0 as usize] == layout.module_of[b.0 as usize])
            {
                let module = layout.module_of[run[0].0 as usize] as usize;
                let (offset, m) = (layout.start[module], sizes[module]);
                for &(a, x) in run {
                    let sa = shift(a, x);
                    total[a as usize] += sa;
                    let row = &mut gram[module][(a as usize - offset) * m..][..m];
                    for &(b, y) in run {
                        row[b as usize - offset] += sa * shift(b, y);
                    }
                }
            }
        },
        |a, b| {
            let grams =
                a.0.into_iter()
                    .zip(b.0)
                    .map(|(x, y)| add_into(x, y))
                    .collect();
            (grams, add_into(a.1, b.1))
        },
    )?;

    // Top right singular vectors of every module (`n_pcs` of them, largest first) and their
    // centring constants. Column `k` of module `p` lives at `pc_start[p] + k`; `loading[k]` holds
    // that PC's loading on every slot.
    let pc_start: Vec<usize> = n_pcs
        .iter()
        .scan(0, |acc, &d| {
            let start = *acc;
            *acc += d;
            Some(start)
        })
        .collect();
    let total_pcs: usize = n_pcs.iter().sum();
    let mut loading = vec![vec![0.0; n_slots]; n_pcs.iter().copied().max().unwrap_or(1).max(1)];
    let mut constant = vec![0.0; total_pcs];
    let mut flat = vec![false; n_programmes];
    for module in 0..n_programmes {
        let (offset, m) = (layout.start[module], sizes[module]);
        if m == 0 {
            continue;
        }
        let g = &mut gram[module];
        for a in 0..m {
            for b in 0..m {
                g[a * m + b] += n * zero[offset + a] * zero[offset + b]
                    + zero[offset + a] * total_shift[offset + b]
                    + total_shift[offset + a] * zero[offset + b];
            }
        }
        let eig = Mat::from_fn(m, m, |a, b| g[a * m + b])
            .self_adjoint_eigen(Side::Lower)
            .map_err(|_| CoreErrors::FaerEigenError)?;
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &b| eig.S()[b].total_cmp(&eig.S()[a]));
        // a module of constant genes has a gram at rounding level, well below one unit-variance gene
        flat[module] = eig.S()[order[0]] <= CONSTANT_TOL * n;
        for (k, &col) in order.iter().take(n_pcs[module]).enumerate() {
            for a in 0..m {
                loading[k][offset + a] = eig.U()[(a, col)];
            }
            constant[pc_start[module] + k] = (0..m)
                .map(|a| zero[offset + a] * loading[k][offset + a])
                .sum();
        }
    }

    // Pass 3: u_k * d_k = Z v_k per cell for every kept PC, and the mean unscaled expression for
    // the sign. Without batches the layout is the programme scores, then the means.
    let width = total_pcs + n_programmes;
    let mut rows = vec![0.0; n_cells * width];
    rows.par_chunks_mut(width.max(1))
        .enumerate()
        .try_for_each_init(Vec::new, |entries, (cell, row)| -> Result<(), ScErrors> {
            data_entries(reader, cell, &layout.slot, target_size, entries)?;
            row[..total_pcs].copy_from_slice(&constant);
            for &(j, x) in entries.iter() {
                let module = layout.module_of[j as usize] as usize;
                let s = shift(j, x);
                for k in 0..n_pcs[module] {
                    row[pc_start[module] + k] += s * loading[k][j as usize];
                }
                row[total_pcs + module] += x / sizes[module] as f64;
            }
            Ok(())
        })?;

    let sign: Vec<f64> = (0..n_programmes)
        .map(|p| {
            let me = |c: usize| rows[c * width + pc_start[p]];
            let avg = |c: usize| rows[c * width + total_pcs + p];
            let (mean_me, mean_avg) = (
                (0..n_cells).map(me).sum::<f64>() / n,
                (0..n_cells).map(avg).sum::<f64>() / n,
            );
            let cov: f64 = (0..n_cells)
                .map(|c| (me(c) - mean_me) * (avg(c) - mean_avg))
                .sum();
            if cov < 0.0 { -1.0 } else { 1.0 }
        })
        .collect();
    let uncorrected = Mat::from_fn(n_cells, n_programmes, |c, p| {
        sign[p] * rows[c * width + pc_start[p]]
    });
    let Some(batch) = batch else {
        return Ok(ModuleEigengenes {
            uncorrected,
            corrected: None,
            not_corrected: Vec::new(),
        });
    };

    // Harmony per module on its whole PC embedding (RunHarmony on the `ME` reduction); corrected
    // PC1 takes the uncorrected eigengene's sign, which is R's `pca_cor < 0` flip.
    let default_params;
    let params = match &batch.params {
        Some(given) => given,
        None => {
            default_params = HarmonyParamsV2 {
                k: default_harmony_k(n_cells),
                ..HarmonyParamsV2::default()
            };
            &default_params
        }
    };
    let mut corrected = uncorrected.clone();
    let mut not_corrected = Vec::new();
    for p in 0..n_programmes {
        if n_pcs[p] < MIN_HARMONY_PCS || flat[p] {
            not_corrected.push(p);
            continue;
        }
        let embedding = Mat::<f32>::from_fn(n_cells, n_pcs[p], |c, k| {
            rows[c * width + pc_start[p] + k] as f32
        });
        let harmonised = harmony_v2(embedding.as_ref(), batch.labels, params, batch.seed + p, 0)?;
        for c in 0..n_cells {
            corrected[(c, p)] = sign[p] * f64::from(harmonised[(c, 0)]);
        }
    }
    Ok(ModuleEigengenes {
        uncorrected,
        corrected: Some(corrected),
        not_corrected,
    })
}

/////////
// kME //
/////////

/// Pearson correlation of the `data` layer of `genes` with every eigengene over `cells`, in one
/// sparse pass (no cells x genes matrix is built). `cells` is hdWGCNA's `group.by` / `group_name`
/// selection: `ModuleConnectivity` correlates over those cells only, with the library size still
/// taken over all genes of each cell.
///
/// Zero where the gene is constant (variance below `1e-12` of its sum of squares) or the eigengene
/// is constant at rounding level (variance below `1e-24` of its mean square): no correlation
/// exists there. Eigengenes may sit on a large offset; their resolution is that of `f64`.
///
/// ### Params
///
/// * `reader` - Cell-major raw counts
/// * `cells` - Distinct store indices of the cells to correlate over
/// * `eigengenes` - `cells.len()` x programmes, row i belonging to `cells[i]`
/// * `genes` - Distinct gene indices to return, in output row order
/// * `target_size` - `scale.factor` of `NormalizeData`
///
/// ### Returns
///
/// Genes x programmes.
pub fn kme_from_store<S: SingleCellReading>(
    reader: &S,
    cells: &[usize],
    eigengenes: MatRef<'_, f64>,
    genes: &[usize],
    target_size: f64,
) -> Result<Mat<f64>, ScErrors> {
    let dims = reader.dims();
    let n_cells = cells.len();
    if eigengenes.nrows() != n_cells {
        return Err(CoreErrors::LengthMismatch {
            name: "eigengenes rows",
            expected: n_cells,
            found: eigengenes.nrows(),
        }
        .into());
    }
    if n_cells < 2 {
        return Err(invalid("kME needs at least two cells".to_owned()));
    }
    check_positive_finite("target_size", target_size)?;
    let mut seen = vec![false; dims.total_cells];
    for &c in cells.iter().filter(|&&c| c < dims.total_cells) {
        if std::mem::replace(&mut seen[c], true) {
            return Err(invalid(format!("cell {c} is listed more than once")));
        }
    }
    if let Some((c, q)) = (0..n_cells)
        .flat_map(|c| (0..eigengenes.ncols()).map(move |q| (c, q)))
        .find(|&(c, q)| !eigengenes[(c, q)].is_finite())
    {
        return Err(invalid(format!(
            "eigengene {q} is not finite at row {c}: {}",
            eigengenes[(c, q)]
        )));
    }
    if let Some(&c) = cells.iter().find(|&&c| c >= dims.total_cells) {
        return Err(invalid(format!(
            "cell index {c} is out of range for {} cells",
            dims.total_cells
        )));
    }
    let (k, p) = (genes.len(), eigengenes.ncols());
    let layout = Layout::new(std::slice::from_ref(&genes.to_vec()), dims.total_genes)?;
    let n = n_cells as f64;

    // Centred eigengenes: sum (x - mean_x)(e - mean_e) = sum x (e - mean_e), the zeros drop out.
    let mean_e: Vec<f64> = (0..p)
        .map(|q| {
            let mean = (0..n_cells).map(|c| eigengenes[(c, q)]).sum::<f64>() / n;
            // Corrected two-pass: removes the rounding left in the first mean.
            mean + (0..n_cells).map(|c| eigengenes[(c, q)] - mean).sum::<f64>() / n
        })
        .collect();
    let (var_e, sq_e): (Vec<f64>, Vec<f64>) = (0..p)
        .map(|q| {
            let ss: f64 = (0..n_cells)
                .map(|c| (eigengenes[(c, q)] - mean_e[q]).powi(2))
                .sum();
            (ss, ss + n * mean_e[q] * mean_e[q])
        })
        .unzip();

    let (sum, sum_sq, cross) = fold_cells(
        reader,
        Cells::Subset(cells),
        &layout.slot,
        target_size,
        || (vec![0.0; k], vec![0.0; k], vec![0.0; k * p]),
        |(s, q, cross), i, entries| {
            for &(j, x) in entries {
                let j = j as usize;
                s[j] += x;
                q[j] += x * x;
                for e in 0..p {
                    cross[j * p + e] += x * (eigengenes[(i, e)] - mean_e[e]);
                }
            }
        },
        |a, b| (add_into(a.0, b.0), add_into(a.1, b.1), add_into(a.2, b.2)),
    )?;

    // `layout.slot` numbers the genes in the order given, so slot j is output row j.
    Ok(Mat::from_fn(k, p, |j, e| {
        let var_x = sum_sq[j] - sum[j] * sum[j] / n;
        if var_x <= CONSTANT_TOL * sum_sq[j] || var_e[e] <= EIGENGENE_CONSTANT_TOL * sq_e[e] {
            0.0
        } else {
            cross[j * p + e] / (var_x * var_e[e]).sqrt()
        }
    }))
}
