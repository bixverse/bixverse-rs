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
//! it. The PCA then needs only the genes x genes cross-product of the scaled block, accumulated as
//! a packed lower triangle.

use std::ops::Range;

use faer::{Mat, MatRef, Side};
use rayon::prelude::*;

use bixverse_core::core::math::sparse::thread_chunks;
use bixverse_core::core::math::vector_helpers::mean_sd_f64;
use bixverse_core::errors::CoreErrors;
use bixverse_sc_data::store::chunk::norm_value;

use crate::mc_generation::hdwgcna_prep::check_cells;
use crate::prelude::*;
use crate::sc_batch_correction::harmony_v2::{HarmonyParamsV2, harmony_v2};
use crate::sc_processing::utils_doublets::CELL_SCAN_BLOCK;

/// Unassigned gene.
const NONE: u32 = u32::MAX;

/// A sparse data column whose variance, taken as `sum x^2 - n mean^2`, is below this share of
/// `sum x^2` is constant: the subtraction cancels to rounding noise, and the dense two-pass
/// computation reports such a column as constant too.
const CONSTANT_TOL: f64 = 1e-12;

/// An eigengene is centred in two passes, so only a variance at rounding level (`n eps^2` of its
/// mean square) means a constant column. A real signal on a large offset stays valid.
const EIGENGENE_CONSTANT_TOL: f64 = 1e-24;

/// Most PCs per module handed to Harmony: the cap of Seurat's `RunPCA` (`npcs = 50`).
const MAX_HARMONY_PCS: usize = 50;

/// Fewest PCs that make a module eligible for Harmony. With `d_m = min(50, m - 1)` this excludes
/// modules under 3 genes (hdWGCNA's `RunHarmony` on a one-column embedding is degenerate).
const MIN_HARMONY_PCS: usize = 2;

/// Cells per cluster in `RunHarmony`'s default `k = min(round(n_cells / 30), 100)`.
const HARMONY_CELLS_PER_CLUSTER: f64 = 30.0;

/// Most clusters in `RunHarmony`'s default `k`.
const HARMONY_MAX_CLUSTERS: usize = 100;

/// Bytes of per-cell projections (PC scores and mean expression, `f64`) held at once in the
/// projection pass. Modules are projected in groups under this size, one pass over the cells per
/// group, so memory does not grow with the number of modules. A smaller `max_memory_bytes`
/// lowers it; a single module is never split, so it is a soft cap for one very wide module.
const PROJECTION_BLOCK_BYTES: usize = 256 << 20;

/// `m x m` matrices alive while the widest module is decomposed: the dense copy, the eigenvectors
/// and about two more of solver workspace. The workspace is faer's own and is not exposed here,
/// so this is an estimate, not a bound.
const EIGEN_COPIES: usize = 4;

/// Cells read and shifted ahead of each round of cross-product updates. It bounds the entry
/// buffers (16 bytes per entry and cell) while keeping every round large enough to feed all
/// threads; it does not change the result.
const GRAM_TILE_CELLS: usize = 256;

/// Packed entries of a cross-product that one task updates (whole rows): 128 KiB of `f64`, so a
/// block stays in a core's L2 cache while the tile of cells goes over it. Smaller blocks balance
/// the threads better, larger ones scan the tile fewer times; the value is not tuned.
const GRAM_BLOCK_ELEMENTS: usize = 1 << 14;

/// Bytes of one `(slot, value)` entry of a tile, with alignment padding.
const TILE_ENTRY_BYTES: usize = std::mem::size_of::<(u32, f64)>();

/// Bytes of one `f64`, the unit of every accumulator and projection buffer here.
const F64_BYTES: usize = std::mem::size_of::<f64>();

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
        Err(
            CoreErrors::InvalidArgument(format!("{name} must be positive and finite, got {value}"))
                .into(),
        )
    }
}

//////////////////////
// Shared streaming //
//////////////////////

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
                    return Err(CoreErrors::InvalidArgument(format!(
                        "gene index {g} is out of range for {n_genes} genes"
                    ))
                    .into());
                }
                if slot[g] != NONE {
                    return Err(CoreErrors::InvalidArgument(format!(
                        "gene {g} is in more than one gene set"
                    ))
                    .into());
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

/// `data` layer entries of one cell on the slotted genes, `norm_value(x, total, target_size)` with
/// the total over all genes, sorted by slot. A cell without counts has no entries.
///
/// The value is the store's single definition of the normalised layer (`f64` `log1p` rounded to
/// `f32`, library size as stored), so on a log-CPM store these entries equal what `read_cell`
/// returns, without decoding the norm. The store's norm kind is not read: a TF-IDF store's
/// feature weights are ignored and a store without a norm still gets log-CPM values.
///
/// ### Params
///
/// * `reader` - Cell-major raw counts
/// * `cell` - Cell to read
/// * `slot` - Slot of every gene, `NONE` to skip it
/// * `target_size` - `scale.factor` of `NormalizeData`, taken as `f32` like the store's
/// * `out` - Cleared and filled with `(slot, value)`; reused across cells to avoid allocation
///
/// ### Returns
///
/// `Ok(())` once `out` holds the cell's entries.
fn data_entries<S: SingleCellReading>(
    reader: &S,
    cell: usize,
    slot: &[u32],
    target_size: f64,
    out: &mut Vec<(u32, f64)>,
) -> Result<(), ScErrors> {
    out.clear();
    let chunk = reader.read_cell_raw(cell)?;
    if chunk.library_size == 0 {
        return Ok(());
    }
    let (total, target) = (chunk.library_size as f32, target_size as f32);
    for (i, &gene) in chunk.indices.iter().enumerate() {
        let s = slot[gene as usize];
        if s != NONE {
            let x = chunk.data_raw.get(i) as f32;
            out.push((s, f64::from(norm_value(x, total, target))));
        }
    }
    out.sort_unstable_by_key(|e| e.0);
    Ok(())
}

/// Parallel sum over cells of a flat `f64` accumulator, one accumulator per chunk.
///
/// The cells are cut into the contiguous ranges of [`thread_chunks`], each folded sequentially into
/// its own accumulator, and the accumulators are then added in chunk order, so the sum is the same
/// bits for the same thread count. At most `thread_chunks(n).len()` accumulators are alive at any
/// time, which is what the memory budget of `single_cell_module_eigengenes` counts. (A rayon `fold`
/// creates one per work split, which is not bounded by the thread count.) Each chunk announces its
/// cells to the store in blocks of [`CELL_SCAN_BLOCK`] before reading them.
///
/// ### Params
///
/// * `reader` - Cell-major raw counts
/// * `cells` - Store indices of the cells to visit, in visiting order
/// * `slot` - Slot of every gene, `NONE` to skip it
/// * `target_size` - `scale.factor` of `NormalizeData`
/// * `acc_len` - Length of the accumulator, zero-initialised
/// * `step` - Adds the entries of the i-th visited cell to an accumulator
///
/// ### Returns
///
/// The summed accumulator.
fn fold_cells<S: SingleCellReading>(
    reader: &S,
    cells: &[usize],
    slot: &[u32],
    target_size: f64,
    acc_len: usize,
    step: impl Fn(&mut [f64], usize, &[(u32, f64)]) + Sync,
) -> Result<Vec<f64>, ScErrors> {
    let accumulators = thread_chunks(cells.len())
        .into_par_iter()
        .map(|(start, end)| {
            let mut acc = vec![0.0; acc_len];
            let mut entries = Vec::new();
            let mut i = start;
            for block in cells[start..end].chunks(CELL_SCAN_BLOCK) {
                reader.prefetch_cells(block);
                for &cell in block {
                    data_entries(reader, cell, slot, target_size, &mut entries)?;
                    step(&mut acc, i, &entries);
                    i += 1;
                }
            }
            Ok::<_, ScErrors>(acc)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(accumulators
        .into_iter()
        .reduce(|mut total, acc| {
            total.iter_mut().zip(&acc).for_each(|(t, a)| *t += a);
            total
        })
        .unwrap_or_else(|| vec![0.0; acc_len]))
}

/// Length of the packed lower triangle of an `m x m` matrix.
///
/// ### Params
///
/// * `m` - Matrix size
///
/// ### Returns
///
/// `m (m + 1) / 2`; entry `(a, b)` with `b <= a` sits at `a (a + 1) / 2 + b`.
fn packed_len(m: usize) -> usize {
    m * (m + 1) / 2
}

/// A run of rows of one module's packed cross-product, updated by one task.
struct GramBlock {
    /// Module the rows belong to.
    module: usize,
    /// Rows within the module, `first..end`.
    rows: Range<usize>,
}

/// Cut every module's packed cross-product into blocks of about `block_elements` entries, whole
/// rows each. The blocks follow the slot order, so their slices of the shift totals are
/// consecutive.
///
/// ### Params
///
/// * `sizes` - Genes of every module
/// * `block_elements` - Target packed entries per block; a row is never split
///
/// ### Returns
///
/// The blocks, module after module, rows in order.
fn gram_blocks(sizes: &[usize], block_elements: usize) -> Vec<GramBlock> {
    let mut blocks = Vec::new();
    for (module, &m) in sizes.iter().enumerate() {
        let (mut first, mut held) = (0, 0);
        for a in 0..m {
            held += a + 1;
            if held >= block_elements {
                blocks.push(GramBlock {
                    module,
                    rows: first..a + 1,
                });
                (first, held) = (a + 1, 0);
            }
        }
        if first < m {
            blocks.push(GramBlock {
                module,
                rows: first..m,
            });
        }
    }
    blocks
}

/// Lower triangle of `sum_cells shift shift'` per module, and `sum_cells shift` per gene.
///
/// The cells go through in tiles of [`GRAM_TILE_CELLS`], announced to the store in blocks of
/// [`CELL_SCAN_BLOCK`]: a tile is read and shifted in parallel, then every block of rows of every
/// cross-product is updated by one task from all cells of the tile. Each entry of the result is
/// therefore a sum over the cells in visiting order, whatever the thread count, and the
/// cross-products exist once, not once per thread.
///
/// ### Params
///
/// * `reader` - Cell-major raw counts
/// * `cells` - Store indices of the cells to visit, in visiting order
/// * `layout` - Slot of every gene and the module of every slot
/// * `sizes` - Genes of every module
/// * `target_size` - `scale.factor` of `NormalizeData`
/// * `shift` - A non-zero entry's departure from its gene's zero value, from `(slot, value)`
/// * `block_elements` - Target packed entries per block, see [`gram_blocks`]
///
/// ### Returns
///
/// The packed lower triangles, one vector per module, and the shift totals per slot.
fn cross_products<S: SingleCellReading>(
    reader: &S,
    cells: &[usize],
    layout: &Layout,
    sizes: &[usize],
    target_size: f64,
    shift: impl Fn(u32, f64) -> f64 + Sync,
    block_elements: usize,
) -> Result<(Vec<Vec<f64>>, Vec<f64>), ScErrors> {
    let blocks = gram_blocks(sizes, block_elements);
    let mut grams: Vec<Vec<f64>> = sizes.iter().map(|&m| vec![0.0; packed_len(m)]).collect();
    let mut total = vec![0.0; layout.module_of.len()];
    let mut tile: Vec<Vec<(u32, f64)>> = vec![Vec::new(); GRAM_TILE_CELLS.min(cells.len())];
    for scan in cells.chunks(CELL_SCAN_BLOCK) {
        reader.prefetch_cells(scan);
        for tile_cells in scan.chunks(GRAM_TILE_CELLS) {
            let n = tile_cells.len();
            tile[..n].par_iter_mut().zip(tile_cells).try_for_each(
                |(entries, &cell)| -> Result<(), ScErrors> {
                    data_entries(reader, cell, &layout.slot, target_size, entries)?;
                    entries.iter_mut().for_each(|e| e.1 = shift(e.0, e.1));
                    Ok(())
                },
            )?;
            // One disjoint slice of the cross-products and the totals per block.
            let mut gram_rest: Vec<&mut [f64]> = grams.iter_mut().map(Vec::as_mut_slice).collect();
            let mut total_rest = total.as_mut_slice();
            let mut jobs = Vec::with_capacity(blocks.len());
            for block in &blocks {
                let elements = packed_len(block.rows.end) - packed_len(block.rows.start);
                let (gram, rest) =
                    std::mem::take(&mut gram_rest[block.module]).split_at_mut(elements);
                gram_rest[block.module] = rest;
                let (totals, rest) = std::mem::take(&mut total_rest).split_at_mut(block.rows.len());
                total_rest = rest;
                jobs.push((block, gram, totals));
            }
            let tile = &tile[..n];
            jobs.into_par_iter().for_each(|(block, gram, totals)| {
                let offset = layout.start[block.module];
                let slot_range =
                    |rows: &Range<usize>| (offset + rows.start) as u32..(offset + rows.end) as u32;
                let module_slots = slot_range(&(0..sizes[block.module]));
                let block_slots = slot_range(&block.rows);
                let base = packed_len(block.rows.start);
                for entries in tile {
                    // the cell's entries of this module, then of this block's rows
                    let lo = entries.partition_point(|e| e.0 < module_slots.start);
                    let hi = entries.partition_point(|e| e.0 < module_slots.end);
                    let run = &entries[lo..hi];
                    let from = run.partition_point(|e| e.0 < block_slots.start);
                    let to = run.partition_point(|e| e.0 < block_slots.end);
                    for i in from..to {
                        let (a, sa) = run[i];
                        let local = a as usize - offset;
                        totals[local - block.rows.start] += sa;
                        let row = &mut gram[packed_len(local) - base..][..=local];
                        for &(b, sb) in &run[..=i] {
                            row[b as usize - offset] += sa * sb;
                        }
                    }
                }
            });
        }
    }
    Ok((grams, total))
}

/// Memory of the large buffers of the moment and cross-product passes of
/// `single_cell_module_eigengenes`.
///
/// The packed lower triangle of every module's cross-product (held once, not per thread), the
/// shift totals, the dense copy, eigenvectors and solver workspace of the widest module, the tile of cells read
/// ahead for the cross-products (`(u32, f64)` entries, worst case a dense cell), and the moment
/// accumulators of the fold (one per chunk, see [`thread_chunks`]).
///
/// ### Params
///
/// * `gene_sets` - Gene indices of every programme
/// * `n_cells` - Kept cells
///
/// ### Returns
///
/// Estimated bytes, saturating.
fn cross_product_bytes(gene_sets: &[Vec<usize>], n_cells: usize) -> usize {
    let n_slots: usize = gene_sets.iter().map(Vec::len).sum();
    let widest = gene_sets.iter().map(Vec::len).max().unwrap_or(0);
    let packed: usize = gene_sets
        .iter()
        .map(|set| packed_len(set.len()))
        .fold(0, usize::saturating_add);
    let doubles = packed
        .saturating_add(n_slots)
        .saturating_add(widest.saturating_mul(widest).saturating_mul(EIGEN_COPIES));
    let tile = GRAM_TILE_CELLS.min(n_cells) * n_slots * TILE_ENTRY_BYTES;
    let moments = 2 * n_slots * F64_BYTES * thread_chunks(n_cells).len();
    doubles
        .saturating_mul(F64_BYTES)
        .saturating_add(tile)
        .saturating_add(moments)
}

////////////////
// Eigengenes //
////////////////

/// Batch variables for Harmony-corrected eigengenes, hdWGCNA's `group.by.vars`.
///
/// ### Fields
///
/// * `labels` - One label vector per variable, each with one entry per kept cell, in the order of `cells_to_keep`. Values are level indices below `n_cells` (gaps are allowed, a hash or an id is not: Harmony sizes its tables by the largest label) with at least two levels used
/// * `params` - Harmony parameters, passed to [`harmony_v2`] unchanged. `None` takes the defaults with `k = min(round(n_cells / 30), 100)` (floor 1), as `RunHarmony` does; a given value is used as is, `k` included, so `HarmonyParamsV2::default()` (`k = 100`) fails on fewer than 100 cells. `k` of 0 is an error
/// * `seed` - Harmony seed; module `p` runs with `seed + p`
pub struct BatchCorrection<'a> {
    /// One label vector per variable.
    pub labels: &'a [Vec<usize>],
    /// Harmony parameters, `None` for the defaults.
    pub params: Option<HarmonyParamsV2>,
    /// Harmony seed.
    pub seed: u32,
}

/// Module eigengenes of every kept cell, with the Harmony-corrected ones when batches were given.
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
    /// hdWGCNA does (`ModuleConnectivity(harmonized = TRUE)`). Column 0 is grey, which has no kME:
    /// pass `subcols(1, ..)` to [`kme_from_store`].
    ///
    /// ### Returns
    ///
    /// The corrected eigengenes when present, otherwise the uncorrected ones.
    pub fn for_kme(&self) -> &Mat<f64> {
        self.corrected.as_ref().unwrap_or(&self.uncorrected)
    }
}

/// `min(round(n_cells / 30), 100)` clusters, floored at one.
///
/// ### Params
///
/// * `n_cells` - Number of cells Harmony sees
///
/// ### Returns
///
/// The default Harmony `k` of `RunHarmony`.
fn default_harmony_k(n_cells: usize) -> usize {
    ((n_cells as f64 / HARMONY_CELLS_PER_CLUSTER).round() as usize).clamp(1, HARMONY_MAX_CLUSTERS)
}

/// Check the batch labels and Harmony parameters before any pass over the cells.
///
/// Harmony sizes its per-level tables by the largest label, so the labels must be level indices
/// below `n_cells`; otherwise it aborts in the allocator.
///
/// ### Params
///
/// * `batch` - The batch variables and Harmony settings
/// * `n_cells` - Kept cells
///
/// ### Returns
///
/// `Ok(())` when the batch can be handed to Harmony.
fn check_batch(batch: &BatchCorrection<'_>, n_cells: usize) -> Result<(), ScErrors> {
    if batch.labels.is_empty() {
        return Err(
            CoreErrors::InvalidArgument("batch needs at least one variable".to_owned()).into(),
        );
    }
    if batch.params.as_ref().is_some_and(|p| p.k == 0) {
        return Err(CoreErrors::InvalidArgument(
            "Harmony k must be at least 1 (clusters), got 0".to_owned(),
        )
        .into());
    }
    for (v, labels) in batch.labels.iter().enumerate() {
        if labels.len() != n_cells {
            return Err(CoreErrors::InvalidArgument(format!(
                "batch variable {v} has {} labels, expected n_cells = {n_cells}",
                labels.len()
            ))
            .into());
        }
        if let Some(&top) = labels.iter().max().filter(|&&top| top >= n_cells) {
            return Err(CoreErrors::InvalidArgument(format!(
                "batch variable {v} has label {top}, labels are level indices below n_cells = {n_cells}"
            ))
            .into());
        }
        let mut seen = labels.clone();
        seen.sort_unstable();
        seen.dedup();
        if seen.len() < 2 {
            return Err(CoreErrors::InvalidArgument(format!(
                "batch variable {v} has a single level"
            ))
            .into());
        }
    }
    Ok(())
}

/// Module eigengenes of every kept cell, `ModuleEigengenes` of hdWGCNA with optional `group.by.vars`.
///
/// Only `cells_to_keep` take part: the filtered cells of the store stay out of the scaling, the PCA
/// and Harmony, and every row of the output belongs to the cell at the same position in
/// `cells_to_keep`.
///
/// Per gene set the `data` layer (`ln(1 + x / total * target_size)`, the total over all genes) is
/// centred, scaled by the sample sd and clipped above at `scale_max` (Seurat `ScaleData`, no lower
/// clip), then the first principal component is taken without re-centring and multiplied by its
/// singular value. The sign is fixed by the correlation with the per-cell mean of the unscaled
/// data; a correlation of exactly zero keeps the eigenvector's own sign.
///
/// The `data` layer is the store's `norm_value` (f32, library size as stored), so the results
/// differ from a pipeline that takes `log1p` in f64 by f32 rounding, about 1e-7 relative.
///
/// A gene with constant data gets no scale (`z = 0`), as `ScaleData` does for an all-zero gene. A
/// cell without counts counts as all zeros. An empty gene set gives a zero column, so columns stay
/// aligned with `gene_sets`. The gene sets must not overlap.
///
/// hdWGCNA computes an eigengene for every level of the module factor, grey included, so the grey
/// set is expected in `gene_sets`. Grey has no kME, though: pass the columns after the first to
/// [`kme_from_store`] and column `k - 1` of its result is programme `k`, as `reassign_modules` and
/// `hub_genes` read it. A caller that does not need the grey eigengene passes an empty set in its
/// place: that costs nothing and gives a zero column, while the other columns, reassignment and
/// hubs stay as they are. With the sets of `module_gene_sets`: `sets[0].clear();`
///
/// Without batch correction the same call on the same thread count returns the same bits: the per-chunk f64 moments merge
/// in chunk order and the cross-products are summed in visiting order. Another thread count
/// changes the chunking and with it the rounding (relative differences near 1e-14). A module whose
/// genes are all constant has an eigengene of rounding noise, about 1e-15 in absolute value.
///
/// Memory: the cross-product pass keeps the packed lower triangle `m (m + 1) / 2` of every module
/// once (not per thread) and, per module in turn, a dense `m x m` copy and its eigenvectors, so
/// the widest module dominates: a large grey set costs about `32 m^2` bytes on top of its triangle,
/// see `max_memory_bytes`. The projection pass holds the PC scores of a group of modules at a
/// time (at most [`PROJECTION_BLOCK_BYTES`]), one extra pass over the cells per group; with
/// Harmony each module's embedding is corrected as soon as its group is projected. The cells are
/// streamed three times plus once per extra projection group. Seurat's irlba PC1 and this exact
/// one agree to the irlba tolerance, measured in the tests.
///
/// ### Params
///
/// * `reader` - Cell-major raw counts
/// * `cells_to_keep` - Distinct store indices of the cells that passed QC, at least two
/// * `gene_sets` - Gene indices of every programme, grey included; see `module_gene_sets`
/// * `target_size` - `scale.factor` of `NormalizeData`
/// * `scale_max` - `scale.max` of `ScaleData`, `10` by default in Seurat
/// * `max_memory_bytes` - Budget for the two large buffers, each counted on its own because they
///   are never alive together, `None` for no limit. It is not a bound on the process's peak
///   memory: reading buffers, the output matrices and Harmony's own working copies are outside it.
///   The cross-product pass is estimated as `8 * (sum(m (m + 1) / 2 + m) + 4 max(m)^2)` bytes over
///   the module sizes `m` (triangles, shift totals, dense copy, eigenvectors and solver workspace
///   of the widest module), plus the tile of cells read ahead and the moment accumulators of at most one
///   chunk per rayon thread; the call returns an error before reading any cell when that exceeds
///   the budget, so the caller can split the module or raise the budget. The projection of one
///   module needs
///   `8 * n_cells * (d_m + 1)` bytes with `d_m = min(50, m - 1)` PCs under `batch` and one PC
///   without; a module over the budget is an error naming both, and a smaller budget only means
///   more modules per pass are split into further groups
/// * `batch` - Batch variables, hdWGCNA's `group.by.vars`. Each module's PCs (up to 50, the
///   `RunPCA` default) go to [`harmony_v2`] as one embedding, and corrected PC1 is the module's
///   eigengene, signed like its uncorrected one. `None` gives no corrected eigengenes
///
/// ### Returns
///
/// [`ModuleEigengenes`], rows in the order of `cells_to_keep`, columns in the order of `gene_sets`.
pub fn single_cell_module_eigengenes<S: SingleCellReading>(
    reader: &S,
    cells_to_keep: &[usize],
    gene_sets: &[Vec<usize>],
    target_size: f64,
    scale_max: f64,
    max_memory_bytes: Option<usize>,
    batch: Option<&BatchCorrection<'_>>,
) -> Result<ModuleEigengenes, ScErrors> {
    let dims = reader.dims();
    let n_cells = cells_to_keep.len();
    if n_cells < 2 {
        return Err(
            CoreErrors::InvalidArgument("eigengenes need at least two cells".to_owned()).into(),
        );
    }
    check_cells(cells_to_keep, dims.total_cells)?;
    check_positive_finite("target_size", target_size)?;
    // +inf is allowed: it switches the clip off
    if scale_max.is_nan() || scale_max <= 0.0 {
        return Err(CoreErrors::InvalidArgument(format!(
            "scale_max must be positive, got {scale_max}"
        ))
        .into());
    }
    let layout = Layout::new(gene_sets, dims.total_genes)?;
    if let Some(budget) = max_memory_bytes {
        let estimate = cross_product_bytes(gene_sets, n_cells);
        if estimate > budget {
            return Err(CoreErrors::InvalidArgument(format!(
                "the cross-products need about {estimate} bytes, over the budget of {budget}"
            ))
            .into());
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
    // Projection groups: a module's row is its PC scores and one column of mean expression.
    let row_bytes: Vec<usize> = n_pcs
        .iter()
        .map(|&d| n_cells.saturating_mul(F64_BYTES).saturating_mul(d + 1))
        .collect();
    if let Some(budget) = max_memory_bytes
        && let Some((p, &need)) = row_bytes.iter().enumerate().find(|&(_, &b)| b > budget)
    {
        return Err(CoreErrors::InvalidArgument(format!(
            "the projection of module {p} needs {need} bytes, over the budget of {budget}"
        ))
        .into());
    }
    let block_bytes =
        max_memory_bytes.map_or(PROJECTION_BLOCK_BYTES, |b| b.min(PROJECTION_BLOCK_BYTES));
    let mut groups: Vec<Range<usize>> = Vec::new();
    let (mut first, mut held) = (0, 0usize);
    for (p, &need) in row_bytes.iter().enumerate() {
        if p > first && held.saturating_add(need) > block_bytes {
            groups.push(first..p);
            (first, held) = (p, 0);
        }
        held = held.saturating_add(need);
    }
    groups.push(first..n_programmes);

    // Pass 1: moments of the data layer. Zeros add nothing, so sparse sums are exact.
    let moments = fold_cells(
        reader,
        cells_to_keep,
        &layout.slot,
        target_size,
        2 * n_slots,
        |acc, _, entries| {
            for &(j, x) in entries {
                acc[j as usize] += x;
                acc[n_slots + j as usize] += x * x;
            }
        },
    )?;
    let (sum, sum_sq) = moments.split_at(n_slots);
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
    // Only the lower triangle is accumulated, packed (see `cross_products`).
    let sizes: Vec<usize> = layout.start.windows(2).map(|w| w[1] - w[0]).collect();
    let (mut grams, total_shift) = cross_products(
        reader,
        cells_to_keep,
        &layout,
        &sizes,
        target_size,
        shift,
        GRAM_BLOCK_ELEMENTS,
    )?;

    // Top right singular vectors of every module (`n_pcs` of them, largest first) and their
    // centring constants. `loading[k]` holds PC k's loading on every slot; `constant[p][k]` is the
    // value a cell without non-zero entries projects to.
    let mut loading = vec![vec![0.0; n_slots]; n_pcs.iter().copied().max().unwrap_or(1).max(1)];
    let mut constant: Vec<Vec<f64>> = n_pcs.iter().map(|&d| vec![0.0; d]).collect();
    let mut flat = vec![false; n_programmes];
    for module in 0..n_programmes {
        let (offset, m) = (layout.start[module], sizes[module]);
        if m == 0 {
            continue;
        }
        let mut g = std::mem::take(&mut grams[module]);
        for a in 0..m {
            for b in 0..=a {
                g[packed_len(a) + b] += n * zero[offset + a] * zero[offset + b]
                    + zero[offset + a] * total_shift[offset + b]
                    + total_shift[offset + a] * zero[offset + b];
            }
        }
        let dense = Mat::from_fn(m, m, |a, b| {
            let (hi, lo) = (a.max(b), a.min(b));
            g[packed_len(hi) + lo]
        });
        drop(g);
        let eig = dense
            .self_adjoint_eigen(Side::Lower)
            .map_err(|_| CoreErrors::FaerEigenError)?;
        drop(dense);
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &b| eig.S()[b].total_cmp(&eig.S()[a]));
        // a module of constant genes has a gram at rounding level, well below one unit-variance gene
        flat[module] = eig.S()[order[0]] <= CONSTANT_TOL * n;
        for (k, &col) in order.iter().take(n_pcs[module]).enumerate() {
            for a in 0..m {
                loading[k][offset + a] = eig.U()[(a, col)];
            }
            constant[module][k] = (0..m)
                .map(|a| zero[offset + a] * loading[k][offset + a])
                .sum();
        }
    }

    // Pass 3, once per group of modules: u_k * d_k = Z v_k per cell for every kept PC, and the mean
    // unscaled expression for the sign. A cell's row is, module after module, its PC scores and its
    // mean expression. Each module is signed, written out and, with batches, corrected by Harmony
    // as soon as its group is projected, so no more than one group's rows are alive.
    let mut row_start = vec![0];
    for &d in &n_pcs {
        row_start.push(row_start.last().unwrap() + d + 1);
    }
    let mut uncorrected = Mat::<f64>::zeros(n_cells, n_programmes);
    let mut corrected = batch.map(|_| Mat::<f64>::zeros(n_cells, n_programmes));
    let mut not_corrected = Vec::new();
    let default_params;
    let params = match batch.map(|b| &b.params) {
        Some(Some(given)) => Some(given),
        Some(None) => {
            default_params = HarmonyParamsV2 {
                k: default_harmony_k(n_cells),
                ..HarmonyParamsV2::default()
            };
            Some(&default_params)
        }
        None => None,
    };
    for group in groups {
        let base = row_start[group.start];
        let width = row_start[group.end] - base;
        let mut rows = vec![0.0; n_cells * width];
        // Blocks go in order so each can be announced to the store; the cells of a block in parallel.
        let blocks = cells_to_keep.chunks(CELL_SCAN_BLOCK);
        for (block, block_rows) in blocks.zip(rows.chunks_mut(width.max(1) * CELL_SCAN_BLOCK)) {
            reader.prefetch_cells(block);
            block_rows
                .par_chunks_mut(width)
                .zip(block)
                .try_for_each_init(Vec::new, |entries, (row, &cell)| -> Result<(), ScErrors> {
                    data_entries(reader, cell, &layout.slot, target_size, entries)?;
                    for p in group.clone() {
                        let at = row_start[p] - base;
                        row[at..at + n_pcs[p]].copy_from_slice(&constant[p]);
                    }
                    for &(j, x) in entries.iter() {
                        let module = layout.module_of[j as usize] as usize;
                        if !group.contains(&module) {
                            continue;
                        }
                        let at = row_start[module] - base;
                        let s = shift(j, x);
                        for k in 0..n_pcs[module] {
                            row[at + k] += s * loading[k][j as usize];
                        }
                        row[at + n_pcs[module]] += x / sizes[module] as f64;
                    }
                    Ok(())
                })?;
        }
        for p in group {
            let at = row_start[p] - base;
            let me = |c: usize| rows[c * width + at];
            let avg = |c: usize| rows[c * width + at + n_pcs[p]];
            let (mean_me, mean_avg) = (
                (0..n_cells).map(me).sum::<f64>() / n,
                (0..n_cells).map(avg).sum::<f64>() / n,
            );
            let cov: f64 = (0..n_cells)
                .map(|c| (me(c) - mean_me) * (avg(c) - mean_avg))
                .sum();
            let sign = if cov < 0.0 { -1.0 } else { 1.0 };
            for c in 0..n_cells {
                uncorrected[(c, p)] = sign * me(c);
            }
            let (Some(batch), Some(params), Some(corrected)) = (batch, params, corrected.as_mut())
            else {
                continue;
            };
            // Harmony on the module's whole PC embedding (RunHarmony on the `ME` reduction);
            // corrected PC1 takes the uncorrected eigengene's sign, which is R's `pca_cor < 0` flip.
            if n_pcs[p] < MIN_HARMONY_PCS || flat[p] {
                not_corrected.push(p);
                for c in 0..n_cells {
                    corrected[(c, p)] = uncorrected[(c, p)];
                }
                continue;
            }
            let embedding =
                Mat::<f32>::from_fn(n_cells, n_pcs[p], |c, k| rows[c * width + at + k] as f32);
            let harmonised = harmony_v2(
                embedding.as_ref(),
                batch.labels,
                params,
                batch.seed as usize + p,
                0,
            )?;
            for c in 0..n_cells {
                corrected[(c, p)] = sign * f64::from(harmonised[(c, 0)]);
            }
        }
    }
    Ok(ModuleEigengenes {
        uncorrected,
        corrected,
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
/// * `eigengenes` - `cells.len()` x programmes, row i belonging to `cells[i]`. Without grey (the
///   columns after the first) the result is what `reassign_modules` and `hub_genes` read: column
///   `k - 1` is programme `k`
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
        return Err(CoreErrors::InvalidArgument("kME needs at least two cells".to_owned()).into());
    }
    check_positive_finite("target_size", target_size)?;
    check_cells(cells, dims.total_cells)?;
    if let Some((c, q)) = (0..n_cells)
        .flat_map(|c| (0..eigengenes.ncols()).map(move |q| (c, q)))
        .find(|&(c, q)| !eigengenes[(c, q)].is_finite())
    {
        return Err(CoreErrors::InvalidArgument(format!(
            "eigengene {q} is not finite at row {c}: {}",
            eigengenes[(c, q)]
        ))
        .into());
    }
    let (k, p) = (genes.len(), eigengenes.ncols());
    let layout = Layout::new(std::slice::from_ref(&genes.to_vec()), dims.total_genes)?;
    let n = n_cells as f64;

    // Centred eigengenes: sum (x - mean_x)(e - mean_e) = sum x (e - mean_e), the zeros drop out.
    let (mean_e, var_e): (Vec<f64>, Vec<f64>) = (0..p)
        .map(|q| {
            let (mean, sd) = mean_sd_f64((0..n_cells).map(|c| eigengenes[(c, q)]));
            (mean, sd * sd * (n - 1.0))
        })
        .unzip();
    let sq_e: Vec<f64> = (0..p)
        .map(|q| var_e[q] + n * mean_e[q] * mean_e[q])
        .collect();

    // Accumulator: sum, sum of squares, then the gene x eigengene cross-products.
    let acc = fold_cells(
        reader,
        cells,
        &layout.slot,
        target_size,
        k * (2 + p),
        |acc, i, entries| {
            for &(j, x) in entries {
                let j = j as usize;
                acc[j] += x;
                acc[k + j] += x * x;
                for e in 0..p {
                    acc[2 * k + j * p + e] += x * (eigengenes[(i, e)] - mean_e[e]);
                }
            }
        },
    )?;
    let (sum, rest) = acc.split_at(k);
    let (sum_sq, cross) = rest.split_at(k);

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

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use bixverse_sc_data::store::in_memory::{InMemoryCounts, NormLayer};

    /// Cell-major buffers of `n_cells` cells over `n_genes` genes with a fixed non-constant
    /// pattern of zeros and counts.
    ///
    /// ### Params
    ///
    /// * `n_cells` - Number of cells
    /// * `n_genes` - Number of genes
    ///
    /// ### Returns
    ///
    /// `(values, indices, indptr)` of the CSR matrix.
    fn pattern_counts(n_cells: usize, n_genes: usize) -> (Vec<u32>, Vec<u32>, Vec<usize>) {
        let (mut values, mut indices, mut indptr) = (Vec::new(), Vec::new(), vec![0]);
        for c in 0..n_cells {
            for g in 0..n_genes {
                let count = ((c * 7 + g * 13 + c * g) % 5) as u32;
                if count > 0 {
                    values.push(count);
                    indices.push(g as u32);
                }
            }
            indptr.push(values.len());
        }
        (values, indices, indptr)
    }

    /// Cell-major buffers of `n_cells` cells that each hold one count of every gene.
    ///
    /// ### Params
    ///
    /// * `n_cells` - Number of cells
    /// * `n_genes` - Number of genes
    ///
    /// ### Returns
    ///
    /// `(values, indices, indptr)` of the CSR matrix.
    fn unit_counts(n_cells: usize, n_genes: usize) -> (Vec<u32>, Vec<u32>, Vec<usize>) {
        (
            vec![1; n_cells * n_genes],
            (0..n_cells).flat_map(|_| 0..n_genes as u32).collect(),
            (0..=n_cells).map(|c| c * n_genes).collect(),
        )
    }

    /// The fold creates one accumulator per chunk, never one per rayon work split, so the memory
    /// budget that counts `threads` accumulators holds. The step marks every accumulator it first
    /// touches in its second slot, and the sum of the marks is the number created.
    #[test]
    fn test_fold_cells_creates_at_most_one_accumulator_per_thread() {
        let (n_cells, n_genes, n_threads) = (4000usize, 3usize, 4usize);
        let (values, indices, indptr) = unit_counts(n_cells, n_genes);
        let counts = InMemoryCounts::new(
            &values,
            &indices,
            indptr,
            true,
            (n_cells, n_genes),
            NormLayer::Derived { target_size: 1e4 },
            None,
        )
        .unwrap();
        let slot: Vec<u32> = (0..n_genes as u32).collect();
        let cells: Vec<usize> = (0..n_cells).collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads)
            .build()
            .unwrap();
        let total = pool
            .install(|| {
                fold_cells(&counts.cells(), &cells, &slot, 1e4, 2, |acc, _, entries| {
                    if acc[1] == 0.0 {
                        acc[1] = 1.0;
                    }
                    acc[0] += entries.len() as f64;
                })
            })
            .unwrap();
        assert_eq!(
            total[0],
            (n_cells * n_genes) as f64,
            "every entry counted once"
        );
        assert!(
            total[1] <= n_threads as f64,
            "{} accumulators for {n_threads} threads",
            total[1]
        );
    }

    /// The position handed to `step` counts across scan blocks: on one thread, 2.5 blocks of cells
    /// visit every position exactly once.
    #[test]
    fn test_fold_cells_visits_every_position_once_across_blocks() {
        let (n_cells, n_genes) = (CELL_SCAN_BLOCK * 5 / 2, 1usize);
        let (values, indices, indptr) = unit_counts(n_cells, n_genes);
        let counts = InMemoryCounts::new(
            &values,
            &indices,
            indptr,
            true,
            (n_cells, n_genes),
            NormLayer::Derived { target_size: 1e4 },
            None,
        )
        .unwrap();
        let cells: Vec<usize> = (0..n_cells).collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let visits = pool.install(|| {
            fold_cells(&counts.cells(), &cells, &[0], 1e4, n_cells, |acc, i, _| {
                acc[i] += 1.0;
            })
            .unwrap()
        });
        assert!(visits.iter().all(|&v| v == 1.0));
    }

    /// The chunk accumulators are added in chunk order, whatever order rayon finishes them in.
    /// The four chunk sums `1e16, 1, -1e16, 1` give 1 added left to right and 0 in any other
    /// grouping, so a tree-shaped merge shows up.
    #[test]
    fn test_fold_cells_adds_chunk_sums_in_chunk_order() {
        let (n_cells, n_genes, n_threads) = (4000usize, 1usize, 4usize);
        let (values, indices, indptr) = unit_counts(n_cells, n_genes);
        let counts = InMemoryCounts::new(
            &values,
            &indices,
            indptr,
            true,
            (n_cells, n_genes),
            NormLayer::Derived { target_size: 1e4 },
            None,
        )
        .unwrap();
        let cells: Vec<usize> = (0..n_cells).collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads)
            .build()
            .unwrap();
        pool.install(|| {
            assert_eq!(thread_chunks(n_cells).len(), n_threads);
            let total = fold_cells(&counts.cells(), &cells, &[0], 1e4, 1, |acc, i, _| {
                acc[0] += match i {
                    0 => 1e16,
                    1000 => 1.0,
                    2000 => -1e16,
                    3000 => 1.0,
                    _ => 0.0,
                };
            })
            .unwrap();
            assert_eq!(total[0], 1.0);
        });
    }

    /// The cross-products and shift totals equal a sequential sum over the cells in visiting order,
    /// exactly, whatever the block size and across tile boundaries (about 514 cells are three
    /// tiles).
    #[test]
    fn test_cross_products_match_a_sequential_sum_for_any_block_size() {
        let (n_cells, n_genes) = (600usize, 40usize);
        let (values, indices, indptr) = pattern_counts(n_cells, n_genes);
        let counts = InMemoryCounts::new(
            &values,
            &indices,
            indptr,
            true,
            (n_cells, n_genes),
            NormLayer::Derived { target_size: 1e4 },
            None,
        )
        .unwrap();
        let reader = counts.cells();
        // reversed and without every seventh cell: the sum follows the visiting order
        let cells: Vec<usize> = (0..n_cells).rev().filter(|c| c % 7 != 0).collect();
        // two modules and five genes outside both
        let sets = vec![(0..20).collect::<Vec<_>>(), (20..35).collect::<Vec<_>>()];
        let layout = Layout::new(&sets, n_genes).unwrap();
        let sizes = [20usize, 15];
        let shift = |j: u32, x: f64| x - 0.5 * f64::from(j);
        let (mut expected, mut expected_total) = (
            vec![vec![0.0; packed_len(20)], vec![0.0; packed_len(15)]],
            vec![0.0; 35],
        );
        let mut entries = Vec::new();
        for &cell in &cells {
            data_entries(&reader, cell, &layout.slot, 1e4, &mut entries).unwrap();
            for (i, &(a, x)) in entries.iter().enumerate() {
                let module = layout.module_of[a as usize] as usize;
                let offset = layout.start[module];
                let local = a as usize - offset;
                expected_total[a as usize] += shift(a, x);
                for &(b, y) in entries[..=i]
                    .iter()
                    .filter(|e| layout.module_of[e.0 as usize] as usize == module)
                {
                    expected[module][packed_len(local) + b as usize - offset] +=
                        shift(a, x) * shift(b, y);
                }
            }
        }
        for block_elements in [1, 7, 64, usize::MAX] {
            let (grams, total) =
                cross_products(&reader, &cells, &layout, &sizes, 1e4, shift, block_elements)
                    .unwrap();
            assert!(grams == expected, "block size {block_elements}");
            assert!(
                total == expected_total,
                "totals, block size {block_elements}"
            );
        }
    }
}
