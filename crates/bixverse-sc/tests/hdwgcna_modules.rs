//! Planted-module toy: single-cell eigengenes, kME, reassignment, hubs and names
//! against hdWGCNA 0.4.13 (`dev/gen_hdwgcna_modules_fixtures.R`).
//!
//! The toy counts are rebuilt from the same LCG and the five forced edits are replayed
//! (`COUNTS_SUM` guards the replay). R's eigengenes are an irlba PC1; the fixture also carries an
//! exact SVD PC1 of the same scaled matrix, which the Rust eigengenes follow to rounding, so the
//! irlba gap is measured rather than assumed.

use bixverse_core::core::math::matrix_helpers::scale_matrix_col;
use bixverse_core::core::math::pca_svd::dense_covariance_svd;
use bixverse_core::core::math::sparse::thread_chunks;
use bixverse_methods::methods::module_programmes::*;
use bixverse_sc::mc_generation::hdwgcna_modules::*;
use bixverse_sc_data::store::chunk::norm_value;
use faer::{Mat, MatRef};

#[allow(dead_code, clippy::excessive_precision)]
mod fx {
    include!("hdwgcna_modules_fixtures/mod.rs");
}
#[path = "common/hdwgcna_toy.rs"]
mod toy;

const TARGET: f64 = 1e4;

/// Agreement with the R references, which compute the `data` layer in f64. The store's definition
/// of that layer (`norm_value`) rounds to f32, about 6e-8 relative per value, which carries into
/// eigengenes and kME at the 1e-7 level, so a tolerance a little above that is the contract.
const NORM_TOL: f64 = 1e-6;

fn edited_toy() -> toy::Toy {
    let base = toy::toy(15);
    let orig = base.dense();
    let mut counts = orig.clone();
    for (c, row) in counts.iter_mut().enumerate() {
        row[fx::CLIP_GENE] = if c == fx::CLIP_CELL {
            fx::CLIP_VALUE
        } else {
            0
        };
        row[fx::NEG1_GENE] =
            fx::CAP.saturating_sub(orig[c][fx::NEG1_ANTI]) + orig[c][fx::NEG1_PLUS];
        row[fx::NEG2_GENE] = fx::NEG2_ANTI
            .iter()
            .map(|&h| fx::CAP.saturating_sub(orig[c][h]))
            .sum();
        row[fx::LOW_GENE] = if c == fx::LOW_CELL { 0 } else { fx::LOW_LEVEL };
    }
    base.with_counts(&counts)
}

/// Every cell of the toy, as when no cell failed QC.
fn every_cell() -> Vec<usize> {
    (0..fx::N_CELLS).collect()
}

fn rowmajor(values: &[f64], ncols: usize) -> Mat<f64> {
    MatRef::from_row_major_slice(values, values.len() / ncols, ncols).to_owned()
}

fn max_abs_diff(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
    (a - b).norm_max()
}

fn eigengenes(scale_max: f64) -> Mat<f64> {
    let t = edited_toy();
    let sets = module_gene_sets(&fx::LABELS, fx::N_PROG).unwrap();
    single_cell_module_eigengenes(
        &t.counts().cells(),
        &every_cell(),
        &sets,
        TARGET,
        scale_max,
        None,
        None,
    )
    .unwrap()
    .uncorrected
}

#[test]
fn test_replayed_toy_matches_the_r_counts() {
    assert_eq!(edited_toy().counts_sum, fx::COUNTS_SUM);
}

#[test]
fn test_eigengenes_follow_the_exact_svd_of_the_scaled_block() {
    let me = eigengenes(fx::SCALE_MAX);
    let exact = rowmajor(&fx::ME_EXACT, fx::N_PROG);
    let rel = max_abs_diff(&me, &exact) / exact.norm_max();
    assert!(rel < NORM_TOL, "relative gap to the exact SVD PC1: {rel:e}");
}

#[test]
fn test_eigengenes_agree_with_seurat_irlba_at_the_measured_gap() {
    let me = eigengenes(fx::SCALE_MAX);
    let irlba = rowmajor(&fx::ME_IRLBA, fx::N_PROG);
    let rel = max_abs_diff(&me, &irlba) / irlba.norm_max();
    assert!(rel < NORM_TOL, "relative gap to Seurat: {rel:e}");
}

/// The lower side is covered by the exact-SVD test: one gene sits at z = -20, which Seurat leaves
/// unclipped, and a symmetric clip would move its eigengene by `LOWCLIP_EFFECT` (0.5).
#[test]
fn test_scale_max_clips_above() {
    let clipped = eigengenes(fx::SCALE_MAX);
    let unclipped = eigengenes(f64::INFINITY);
    // Programme 3 holds the clip gene: R's own effect of the clip on its eigengene.
    let effect = (0..clipped.nrows())
        .map(|i| (clipped[(i, 3)] - unclipped[(i, 3)]).abs())
        .fold(0.0, f64::max);
    assert!(
        (effect - fx::CLIP_EFFECT).abs() < NORM_TOL,
        "clip effect {effect}, R {}",
        fx::CLIP_EFFECT
    );
}

#[test]
fn test_eigengene_order_matches_order_mes() {
    let me = rowmajor(&fx::ME_IRLBA, fx::N_PROG);
    assert_eq!(order_eigengenes(me.as_ref()).unwrap(), fx::ME_ORDER);
}

#[test]
fn test_kme_from_store_matches_module_connectivity() {
    let t = edited_toy();
    let me = rowmajor(&fx::ME_IRLBA, fx::N_PROG);
    let genes: Vec<usize> = (0..toy::N_GENES).collect();
    let all_cells: Vec<usize> = (0..me.nrows()).collect();
    let kme = kme_from_store(&t.counts().cells(), &all_cells, me.as_ref(), &genes, TARGET).unwrap();
    let r = rowmajor(&fx::KME_PRE, fx::N_PROG);
    let worst = max_abs_diff(&kme, &r);
    assert!(worst < NORM_TOL, "kME gap {worst:e}");
}

/// Reassignment, hubs and names from R's own kME table: pinned exactly, no estimator in between.
#[test]
fn test_reassignment_hubs_and_names_follow_module_connectivity() {
    // R's table starts with kME_grey; the label functions take the programmes only
    let kme = rowmajor(&fx::KME_PRE, fx::N_PROG);
    let kme = kme.subcols(1, fx::N_PROG - 1);
    let after = reassign_modules(&fx::LABELS, kme).unwrap();
    assert_eq!(after, fx::LABELS_AFTER);
    assert_ne!(after, fx::LABELS, "the toy must move genes");
    assert!(after.contains(&0), "a gene must reach grey");

    // `GetHubGenes` reads the post-reassignment membership and the pre-reassignment kME.
    let hubs = hub_genes(&after, kme, 10).unwrap();
    assert_eq!(hubs.len(), fx::HUB_GENE.len());
    for (row, (gene, module, value)) in hubs.iter().enumerate() {
        assert_eq!(*gene, fx::HUB_GENE[row], "row {row}");
        assert_eq!(*module, fx::HUB_MODULE[row], "row {row}");
        assert_eq!(*value, fx::HUB_KME[row], "row {row}");
    }
    assert_eq!(reset_module_names(&fx::LEVELS, "M"), fx::LEVELS_NEW);
}

// Dense reference: the same pipeline on materialised matrices, with core's `scale_matrix_col`,
// `dense_covariance_svd` and `kme_matrix`. It shares nothing with the sparse streaming code except
// the definition of the data layer.

/// Cells x genes `data` layer of dense counts; a cell without counts is all zeros.
fn dense_data(counts: &[Vec<u32>], target: f64) -> Mat<f64> {
    Mat::from_fn(counts.len(), toy::N_GENES, |c, g| {
        let total: f64 = counts[c].iter().map(|&v| f64::from(v)).sum();
        if total == 0.0 {
            0.0
        } else {
            // The store's definition of the layer, so the dense gates below test the algebra alone.
            f64::from(norm_value(counts[c][g] as f32, total as f32, target as f32))
        }
    })
}

fn dense_eigengenes(data: &Mat<f64>, sets: &[Vec<usize>], scale_max: f64) -> Mat<f64> {
    let mut out = Mat::<f64>::zeros(data.nrows(), sets.len());
    for (p, genes) in sets.iter().enumerate().filter(|(_, g)| !g.is_empty()) {
        let block = Mat::from_fn(data.nrows(), genes.len(), |c, j| data[(c, genes[j])]);
        let mut z = scale_matrix_col(&block.as_ref(), true);
        z.col_iter_mut()
            .for_each(|col| col.iter_mut().for_each(|v| *v = v.min(scale_max)));
        let svd = dense_covariance_svd(z.as_ref(), 1).unwrap();
        let avg: Vec<f64> = (0..data.nrows())
            .map(|c| (0..genes.len()).map(|j| block[(c, j)]).sum::<f64>())
            .collect();
        let pc: Vec<f64> = (0..data.nrows())
            .map(|c| svd.u[(c, 0)] * svd.s[0])
            .collect();
        let (ma, mp) = (
            avg.iter().sum::<f64>() / avg.len() as f64,
            pc.iter().sum::<f64>() / pc.len() as f64,
        );
        let cov: f64 = avg.iter().zip(&pc).map(|(a, q)| (a - ma) * (q - mp)).sum();
        let sign = if cov < 0.0 { -1.0 } else { 1.0 };
        pc.iter()
            .enumerate()
            .for_each(|(c, &v)| out[(c, p)] = sign * v);
    }
    out
}

/// Implicit zeros, an all-zero gene, a gene detected in one cell (clipped), an empty cell and an
/// empty gene set, against the dense pipeline.
#[test]
fn test_sparse_eigengenes_match_the_dense_pipeline_on_degenerate_input() {
    let base = edited_toy();
    let mut counts = base.dense();
    let (zero_gene, rare_gene) = (fx::LABELS.len() - 1, fx::LABELS.len() - 2);
    for (c, row) in counts.iter_mut().enumerate() {
        row[zero_gene] = 0;
        row[rare_gene] = if c == 3 { 40 } else { 0 };
    }
    counts[5].fill(0);
    let t = base.with_counts(&counts);
    // Both edited genes already belong to a gene set of the fixture's partition.
    let mut sets = module_gene_sets(&fx::LABELS, fx::N_PROG).unwrap();
    sets.push(Vec::new());
    // Genes outside every set still count towards each cell's total, and the target is not 1e4.
    sets[0].retain(|&g| g % 4 != 3);
    let target = 2500.0;
    let sparse = single_cell_module_eigengenes(
        &t.counts().cells(),
        &every_cell(),
        &sets,
        target,
        10.0,
        None,
        None,
    )
    .unwrap()
    .uncorrected;
    let dense = dense_eigengenes(&dense_data(&counts, target), &sets, 10.0);
    let rel = max_abs_diff(&sparse, &dense) / dense.norm_max();
    assert!(rel < 1e-9, "relative gap to the dense pipeline: {rel:e}");
    assert!(
        (0..sparse.nrows()).all(|c| sparse[(c, sets.len() - 1)] == 0.0),
        "empty set"
    );
}

/// kME against core's dense `kme_matrix`, with an all-zero gene (no correlation), a constant
/// eigengene, an eigengene riding on a 1e9 offset and counts spanning six orders of magnitude.
#[test]
fn test_sparse_kme_matches_the_dense_reference_and_is_stable() {
    let base = edited_toy();
    let mut counts = base.dense();
    let zero_gene = fx::LABELS.len() - 1;
    for (c, row) in counts.iter_mut().enumerate() {
        row[zero_gene] = 0;
        row[0] = row[0] * 3 + u32::from(c % 7 == 0) * 1_000_000;
    }
    let t = base.with_counts(&counts);
    let me = rowmajor(&fx::ME_IRLBA, fx::N_PROG);
    let n = me.nrows();
    let wide = Mat::from_fn(n, me.ncols() + 3, |i, j| match j {
        j if j < fx::N_PROG => me[(i, j)],
        j if j == fx::N_PROG => 7.0,
        j if j == fx::N_PROG + 1 => 1e4 + me[(i, 1)] * 1e-3,
        _ => 1e8 + me[(i, 1)] * 1e-2,
    });
    // A subset in shuffled order, the all-zero gene among them, and a target other than 1e4.
    let mut genes: Vec<usize> = (0..toy::N_GENES)
        .filter(|&g| g % 3 != 1 || g == zero_gene)
        .collect();
    genes.reverse();
    let target = 2500.0;
    let all_cells: Vec<usize> = (0..n).collect();
    let sparse = kme_from_store(
        &t.counts().cells(),
        &all_cells,
        wide.as_ref(),
        &genes,
        target,
    )
    .unwrap();
    let all = dense_data(&counts, target);
    let dense = kme_matrix(
        Mat::from_fn(all.nrows(), genes.len(), |c, j| all[(c, genes[j])]).as_ref(),
        wide.as_ref(),
    )
    .unwrap();
    assert_eq!(sparse.ncols(), fx::N_PROG + 3);
    let gap = |p: usize| {
        (0..sparse.nrows())
            .map(|g| (sparse[(g, p)] - dense[(g, p)]).abs())
            .fold(0.0, f64::max)
    };
    // The last eigengene sits on a 1e8 offset, where the dense mean itself carries rounding.
    let gaps: Vec<f64> = (0..sparse.ncols()).map(gap).collect();
    assert!(
        gaps[..=fx::N_PROG + 1].iter().all(|&g| g < 1e-8),
        "gaps {gaps:?}"
    );
    assert!(gaps[fx::N_PROG + 2] < 1e-4, "offset gap {gaps:?}");
    assert!(
        (0..sparse.nrows()).any(|g| sparse[(g, fx::N_PROG + 2)].abs() > 0.1),
        "an eigengene on a large offset is not constant"
    );
    assert!(
        (0..sparse.ncols()).all(|p| sparse[(0, p)] == 0.0),
        "the all-zero gene is first"
    );
    assert!(
        (0..sparse.nrows()).all(|g| sparse[(g, fx::N_PROG)] == 0.0),
        "constant eigengene"
    );
}

/// The eigenvector of the cross-product has no sign of its own, and a different gene order can
/// hand back the other one; the correlation with the mean expression must settle it every time.
#[test]
fn test_eigengene_sign_does_not_depend_on_gene_order() {
    let t = edited_toy();
    let counts = t.counts();
    let reader = counts.cells();
    let sets = module_gene_sets(&fx::LABELS, fx::N_PROG).unwrap();
    let reference =
        single_cell_module_eigengenes(&reader, &every_cell(), &sets, TARGET, 10.0, None, None)
            .unwrap()
            .uncorrected;
    let mut rng = toy::Lcg(12345);
    for round in 0..24 {
        let shuffled: Vec<Vec<usize>> = sets
            .iter()
            .map(|set| {
                let mut s = set.clone();
                for i in (1..s.len()).rev() {
                    rng.unif();
                    s.swap(i, rng.0 as usize % (i + 1));
                }
                s
            })
            .collect();
        let me = single_cell_module_eigengenes(
            &reader,
            &every_cell(),
            &shuffled,
            TARGET,
            10.0,
            None,
            None,
        )
        .unwrap()
        .uncorrected;
        let rel = max_abs_diff(&me, &reference) / reference.norm_max();
        assert!(rel < 1e-9, "round {round}: relative gap {rel:e}");
    }
}

#[test]
fn test_gene_set_and_gene_lists_are_validated() {
    let t = edited_toy();
    let counts = t.counts();
    let reader = counts.cells();
    let overlap = vec![vec![0, 1], vec![1, 2]];
    assert!(
        single_cell_module_eigengenes(&reader, &every_cell(), &overlap, TARGET, 10.0, None, None)
            .is_err()
    );
    let outside = vec![vec![toy::N_GENES]];
    assert!(
        single_cell_module_eigengenes(&reader, &every_cell(), &outside, TARGET, 10.0, None, None)
            .is_err()
    );
    let me = rowmajor(&fx::ME_IRLBA, fx::N_PROG);
    let all_cells: Vec<usize> = (0..me.nrows()).collect();
    assert!(kme_from_store(&reader, &all_cells, me.as_ref(), &[3, 3], TARGET).is_err());
    let short = Mat::<f64>::zeros(10, 2);
    assert!(kme_from_store(&reader, &all_cells, short.as_ref(), &[0], TARGET).is_err());
    let outside = vec![toy::TYPE_SIZES.iter().sum::<usize>(), 0];
    assert!(
        kme_from_store(
            &reader,
            &outside,
            Mat::<f64>::zeros(2, 2).as_ref(),
            &[0],
            TARGET
        )
        .is_err()
    );
    assert!(
        kme_from_store(
            &reader,
            &[0],
            Mat::<f64>::zeros(1, 2).as_ref(),
            &[0],
            TARGET
        )
        .is_err()
    );
}

/// `group.by` / `group_name`: kME over a shuffled, non-contiguous subset of cells (one cell type),
/// the library size of each cell still taken over all genes, against the dense reference on the
/// same rows.
#[test]
fn test_kme_over_a_cell_subset_matches_the_dense_reference() {
    let t = edited_toy();
    let me = rowmajor(&fx::ME_IRLBA, fx::N_PROG);
    let mut cells: Vec<usize> = (0..t.cell_type.len())
        .filter(|&c| t.cell_type[c] == 1)
        .collect();
    cells.reverse();
    cells.swap(3, 90);
    let me_sub = Mat::from_fn(cells.len(), me.ncols(), |i, j| me[(cells[i], j)]);
    let genes: Vec<usize> = (0..toy::N_GENES).collect();
    let sparse =
        kme_from_store(&t.counts().cells(), &cells, me_sub.as_ref(), &genes, TARGET).unwrap();
    let all = dense_data(&t.dense(), TARGET);
    let rows = Mat::from_fn(cells.len(), toy::N_GENES, |i, g| all[(cells[i], g)]);
    let dense = kme_matrix(rows.as_ref(), me_sub.as_ref()).unwrap();
    assert!(
        max_abs_diff(&sparse, &dense) < 1e-10,
        "gap {:e}",
        max_abs_diff(&sparse, &dense)
    );
    let everyone: Vec<usize> = (0..t.cell_type.len()).collect();
    let full = kme_from_store(&t.counts().cells(), &everyone, me.as_ref(), &genes, TARGET).unwrap();
    assert!(
        max_abs_diff(&sparse, &full) > 1e-3,
        "the subset must change kME"
    );
}

/// A non-finite eigengene value must be refused: `var <= tol` is false for NaN, so it would
/// otherwise pass the constancy check and return NaN kME for every gene.
#[test]
fn test_kme_rejects_non_finite_eigengenes() {
    let t = edited_toy();
    let genes: Vec<usize> = (0..toy::N_GENES).collect();
    let cells: Vec<usize> = (0..t.cell_type.len()).collect();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut me = rowmajor(&fx::ME_IRLBA, fx::N_PROG);
        me[(5, 1)] = bad;
        let res = kme_from_store(&t.counts().cells(), &cells, me.as_ref(), &genes, TARGET);
        assert!(res.is_err(), "{bad} in an eigengene must be an error");
    }
}

/// One-gene and all-constant modules are legal inputs: eigengene columns stay finite.
#[test]
fn test_one_gene_and_constant_modules_are_finite() {
    let t = edited_toy();
    let sets = vec![vec![0usize], vec![1, 2, 3]];
    let me = single_cell_module_eigengenes(
        &t.counts().cells(),
        &every_cell(),
        &sets,
        TARGET,
        10.0,
        None,
        None,
    )
    .unwrap()
    .uncorrected;
    assert!((0..me.nrows()).all(|c| (0..me.ncols()).all(|m| me[(c, m)].is_finite())));
    // a gene no cell expresses is constant after scaling
    let mut dense = t.dense();
    let silent = 7;
    dense.iter_mut().for_each(|row| row[silent] = 0);
    let silent_toy = t.with_counts(&dense);
    let me = single_cell_module_eigengenes(
        &silent_toy.counts().cells(),
        &every_cell(),
        &[vec![silent], vec![8, 9]],
        TARGET,
        10.0,
        None,
        None,
    )
    .unwrap()
    .uncorrected;
    assert!((0..me.nrows()).all(|c| (0..2).all(|m| me[(c, m)].is_finite())));
}

/// NaN or non-positive scalars are refused rather than propagated into every output value.
#[test]
fn test_non_positive_or_non_finite_scales_are_rejected() {
    let t = edited_toy();
    let sets = vec![vec![0usize, 1, 2]];
    for bad in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
        assert!(
            single_cell_module_eigengenes(
                &t.counts().cells(),
                &every_cell(),
                &sets,
                bad,
                10.0,
                None,
                None
            )
            .is_err()
        );
    }
    for bad in [f64::NAN, 0.0, -1.0] {
        assert!(
            single_cell_module_eigengenes(
                &t.counts().cells(),
                &every_cell(),
                &sets,
                TARGET,
                bad,
                None,
                None
            )
            .is_err()
        );
    }
}

/// The budget refuses a module whose cross-products would not fit, before any cell is read, and
/// lets the same call through when the budget is large enough.
#[test]
fn test_memory_budget_refuses_oversized_modules() {
    let t = edited_toy();
    let sets = vec![(0..40usize).collect::<Vec<_>>()];
    let counts = t.counts();
    let reader = counts.cells();
    // packed triangle, shift totals, dense copy, eigenvectors and solver workspace (four 40 x 40 matrices) of the one 40-gene module, the
    // tile of 256 cells (16 bytes per entry, every gene present) and one moment accumulator
    // (sum and sum of squares) per chunk of the fold
    let need = 8 * (40 * 41 / 2 + 40 + 4 * 40 * 40)
        + 16 * 256 * 40
        + 16 * 40 * thread_chunks(fx::N_CELLS).len();
    assert!(
        single_cell_module_eigengenes(
            &reader,
            &every_cell(),
            &sets,
            TARGET,
            10.0,
            Some(need - 1),
            None
        )
        .is_err()
    );
    let free =
        single_cell_module_eigengenes(&reader, &every_cell(), &sets, TARGET, 10.0, None, None)
            .unwrap()
            .uncorrected;
    let capped = single_cell_module_eigengenes(
        &reader,
        &every_cell(),
        &sets,
        TARGET,
        10.0,
        Some(need),
        None,
    )
    .unwrap()
    .uncorrected;
    // same thread count, same bits
    assert!(free == capped);
}

/// `kme_from_store` documents distinct cells; a repeated cell used to inflate n silently.
#[test]
fn test_kme_rejects_duplicate_cells() {
    let t = edited_toy();
    let me = rowmajor(&fx::ME_IRLBA, fx::N_PROG);
    let genes: Vec<usize> = (0..toy::N_GENES).collect();
    let cells: Vec<usize> = (0..me.nrows()).map(|c| c % 10).collect();
    let me_dup = Mat::from_fn(cells.len(), me.ncols(), |i, j| me[(cells[i], j)]);
    assert!(kme_from_store(&t.counts().cells(), &cells, me_dup.as_ref(), &genes, TARGET).is_err());
}

/// Grey is computed by default; an empty set in its place skips it and changes nothing else. Grey
/// has no kME, so the label functions get the correlations with the programmes after it.
#[test]
fn test_grey_set_can_be_skipped() {
    let t = edited_toy();
    let counts = t.counts();
    let reader = counts.cells();
    let genes: Vec<usize> = (0..toy::N_GENES).collect();
    let run = |sets: &[Vec<usize>]| {
        let me =
            single_cell_module_eigengenes(&reader, &every_cell(), sets, TARGET, 10.0, None, None)
                .unwrap()
                .uncorrected;
        let programmes = me.subcols(1, fx::N_PROG - 1);
        let kme = kme_from_store(&reader, &every_cell(), programmes, &genes, TARGET).unwrap();
        (me, kme)
    };
    let mut sets = module_gene_sets(&fx::LABELS, fx::N_PROG).unwrap();
    let (me, kme) = run(&sets);
    assert!(!sets[0].is_empty(), "the toy has grey genes");
    sets[0].clear();
    let (me_skip, kme_skip) = run(&sets);
    assert!((0..me_skip.nrows()).all(|i| me_skip[(i, 0)] == 0.0));
    let gap = max_abs_diff(
        &me.subcols(1, fx::N_PROG - 1).to_owned(),
        &me_skip.subcols(1, fx::N_PROG - 1).to_owned(),
    );
    assert!(gap < 1e-10, "gap {gap:e}");
    assert!(max_abs_diff(&kme, &kme_skip) < 1e-10);
    let after = reassign_modules(&fx::LABELS, kme.as_ref()).unwrap();
    assert_eq!(
        after,
        reassign_modules(&fx::LABELS, kme_skip.as_ref()).unwrap()
    );
    let hubs = |k: &Mat<f64>| {
        let hubs = hub_genes(&after, k.as_ref(), 10).unwrap();
        hubs.iter().map(|h| (h.0, h.1)).collect::<Vec<_>>()
    };
    assert_eq!(hubs(&kme), hubs(&kme_skip));
}

/// Cells that failed QC stay in the store. Dense junk cells are mixed in before every 20th cell;
/// with the real cells as `cells_to_keep` the eigengenes equal those of a store without the junk,
/// row for row, and over every cell they would not.
#[test]
fn test_cells_outside_cells_to_keep_take_no_part() {
    let t = edited_toy();
    let (mut dense, mut keep) = (Vec::new(), Vec::new());
    for (c, row) in t.dense().into_iter().enumerate() {
        if c % 20 == 0 {
            dense.push(vec![5; toy::N_GENES]);
        }
        keep.push(dense.len());
        dense.push(row);
    }
    let mut with_junk = t.with_counts(&dense);
    with_junk.cell_type = vec![0; dense.len()];
    let sets = module_gene_sets(&fx::LABELS, fx::N_PROG).unwrap();
    let eigengenes = |t: &toy::Toy, cells: &[usize]| {
        single_cell_module_eigengenes(&t.counts().cells(), cells, &sets, TARGET, 10.0, None, None)
            .unwrap()
            .uncorrected
    };
    let want = eigengenes(&t, &every_cell());
    assert!(eigengenes(&with_junk, &keep) == want);
    let leaky = eigengenes(&with_junk, &(0..dense.len()).collect::<Vec<_>>());
    let kept_rows = Mat::from_fn(keep.len(), fx::N_PROG, |i, p| leaky[(keep[i], p)]);
    assert!(
        max_abs_diff(&kept_rows, &want) > 1e-3,
        "the junk must matter"
    );
    // an out-of-range or repeated cell is refused, as in `kme_from_store`
    let refused = |cells: &[usize]| {
        single_cell_module_eigengenes(
            &with_junk.counts().cells(),
            cells,
            &sets,
            TARGET,
            10.0,
            None,
            None,
        )
        .err()
        .expect("cells must be refused")
        .to_string()
    };
    assert!(refused(&[0, dense.len()]).contains("out of range"));
    assert!(refused(&[0, 1, 1]).contains("more than once"));
}

/// The projection runs over several scan blocks: the toy repeated 11 times is 4400 cells, three
/// blocks. A cell gives the same row wherever it sits, so every copy must equal the first.
#[test]
fn test_projection_is_aligned_across_scan_blocks() {
    let t = edited_toy();
    let copies = 11;
    let dense: Vec<Vec<u32>> = t
        .dense()
        .into_iter()
        .cycle()
        .take(copies * fx::N_CELLS)
        .collect();
    let mut repeated = t.with_counts(&dense);
    repeated.cell_type = vec![0; dense.len()];
    let sets = module_gene_sets(&fx::LABELS, fx::N_PROG).unwrap();
    let cells: Vec<usize> = (0..dense.len()).collect();
    let me = single_cell_module_eigengenes(
        &repeated.counts().cells(),
        &cells,
        &sets,
        TARGET,
        10.0,
        None,
        None,
    )
    .unwrap()
    .uncorrected;
    for c in 0..dense.len() {
        for p in 0..fx::N_PROG {
            assert!(
                me[(c, p)] == me[(c % fx::N_CELLS, p)],
                "cell {c}, programme {p}"
            );
        }
    }
}
