//! Module characterisation functions against hdWGCNA 0.4.13 and WGCNA 1.74
//! (`dev/gen_module_programmes_fixtures.R`).
//!
//! Every case feeds R's own input matrices to the Rust function, so the
//! comparison is exact up to the arithmetic of the correlation and the sort,
//! not up to a sampling gap.

use bixverse_methods::methods::module_programmes::*;
use faer::{Mat, MatRef};

/////////////
// Helpers //
/////////////

#[allow(dead_code, clippy::excessive_precision)]
mod fx {
    include!("module_programmes_fixtures/mod.rs");
}

/// Owned matrix from a flat row-major fixture.
///
/// ### Params
///
/// * `values` - Row-major values
/// * `ncols` - Number of columns
///
/// ### Returns
///
/// The matrix.
fn rowmajor(values: &[f64], ncols: usize) -> Mat<f64> {
    MatRef::from_row_major_slice(values, values.len() / ncols, ncols).to_owned()
}

/// R's kME tables carry grey in column 0, which the Rust functions leave out.
///
/// ### Params
///
/// * `kme` - Genes x (1 + programmes)
///
/// ### Returns
///
/// Genes x programmes.
fn without_grey(kme: &Mat<f64>) -> MatRef<'_, f64> {
    kme.subcols(1, kme.ncols() - 1)
}

/// Labels and kME of one reassignment case.
///
/// ### Params
///
/// * `labels` - Programme of every gene
/// * `kme` - Row-major kME table
/// * `n_cols` - Columns of the table
///
/// ### Returns
///
/// The labels and the kME matrix.
fn reassign_input(labels: &[usize], kme: &[f64], n_cols: usize) -> (Vec<usize>, Mat<f64>) {
    (labels.to_vec(), rowmajor(kme, n_cols))
}

///////////
// Tests //
///////////

/// kME matches `corSparse` on the fixture matrices.
#[test]
fn test_kme_matches_corsparse() {
    let x = rowmajor(&fx::COR_X, fx::COR_GENES);
    let y = rowmajor(&fx::COR_Y, fx::COR_PROGS);
    let kme = kme_matrix(x.as_ref(), y.as_ref()).unwrap();
    assert_eq!((kme.nrows(), kme.ncols()), (fx::COR_GENES, fx::COR_PROGS));
    for g in 0..fx::COR_GENES {
        for p in 0..fx::COR_PROGS {
            let r = fx::COR_KME[g * fx::COR_PROGS + p];
            assert!((kme[(g, p)] - r).abs() < 1e-13, "gene {g} programme {p}");
        }
    }
}

/// kME in `f32` agrees with R to single precision.
#[test]
fn test_kme_runs_in_single_precision() {
    let x = rowmajor(&fx::COR_X, fx::COR_GENES);
    let y = rowmajor(&fx::COR_Y, fx::COR_PROGS);
    let kme = kme_matrix(
        Mat::<f32>::from_fn(x.nrows(), x.ncols(), |i, j| x[(i, j)] as f32).as_ref(),
        Mat::<f32>::from_fn(y.nrows(), y.ncols(), |i, j| y[(i, j)] as f32).as_ref(),
    )
    .unwrap();
    for g in 0..fx::COR_GENES {
        for p in 0..fx::COR_PROGS {
            let r = fx::COR_KME[g * fx::COR_PROGS + p];
            assert!(
                (f64::from(kme[(g, p)]) - r).abs() < 1e-5,
                "gene {g} programme {p}"
            );
        }
    }
}

/// A gene whose standard deviation is below the `scale_matrix_col` floor
/// (1e-10) is treated as flat: its kME is zero up to rounding noise, never NaN.
/// Exactly constant genes give zero.
#[test]
fn test_kme_of_constant_and_near_constant_genes_is_zero_not_nan() {
    let n = 8;
    let eigengene = Mat::from_fn(n, 1, |i, _| (i as f64 * 0.7).sin() + i as f64);
    // columns: ordinary, exactly constant, sd about 1e-12 (below the floor), sd
    // about 1e-9 (above it)
    let expr = Mat::from_fn(n, 4, |i, j| {
        let wiggle = (i as f64 * 1.3).cos();
        match j {
            0 => wiggle + 0.5 * i as f64,
            1 => 3.0,
            2 => 3.0 + 1e-12 * wiggle,
            _ => 3.0 + 1e-9 * (i as f64 + wiggle),
        }
    });
    let kme = kme_matrix(expr.as_ref(), eigengene.as_ref()).unwrap();
    assert!(kme.col_iter().all(|c| c.iter().all(|v| v.is_finite())));
    assert!(
        kme[(0, 0)].abs() > 0.1,
        "the ordinary gene keeps a real kME"
    );
    assert_eq!(kme[(1, 0)], 0.0, "exactly constant gene");
    assert!(kme[(2, 0)].abs() < 1e-9, "below the floor: {}", kme[(2, 0)]);
    // above the floor the gene is standardised as usual, so a gene that tracks
    // the eigengene has a kME of order one
    assert!(kme[(3, 0)].abs() > 0.1, "above the floor: {}", kme[(3, 0)]);
}

/// Column order matches `orderMEs`.
#[test]
fn test_order_eigengenes_matches_order_mes() {
    let mut at = 0;
    let mut first = 0;
    for &p in &fx::ORDER_COLS {
        let x = rowmajor(&fx::ORDER_X[at..at + fx::ORDER_ROWS * p], p);
        let order = order_eigengenes(x.as_ref()).unwrap();
        assert_eq!(order, fx::ORDER_R[first..first + p], "{p} eigengenes");
        at += fx::ORDER_ROWS * p;
        first += p;
    }
}

/// Reassignment matches `ReassignModules`.
#[test]
fn test_reassign_matches_reassign_modules() {
    let (labels, kme) = reassign_input(&fx::REASSIGN_LABELS, &fx::REASSIGN_KME, 4);
    // Rows cover: grey stays, negative own to the best module, all negative to
    // grey, own exactly zero stays, a non-negative own never moves although
    // another module is higher, and a best non-grey kME of exactly zero is not
    // negative.
    let after = reassign_modules(&labels, without_grey(&kme)).unwrap();
    assert_eq!(after, fx::REASSIGN_AFTER);
    assert_ne!(after, labels, "the case must move genes");
}

/// A tie for the highest kME takes the lowest module.
#[test]
fn test_reassign_tie_goes_to_the_first_module() {
    // R's `sapply` returns a ragged list on a tie and `strsplit` then fails;
    // Rust takes the first.
    let (labels, kme) = reassign_input(&fx::TIE_LABELS, &fx::TIE_KME, 4);
    assert_eq!(
        reassign_modules(&labels, without_grey(&kme)).unwrap(),
        [2, 2]
    );
}

/// Wrong label counts and out-of-range labels are errors.
#[test]
fn test_reassign_rejects_misaligned_inputs() {
    let kme = Mat::<f64>::zeros(3, 2);
    assert!(reassign_modules(&[1, 1], kme.as_ref()).is_err());
    assert!(reassign_modules(&[1, 1, 3], kme.as_ref()).is_err());
}

/// Hub genes match `GetHubGenes`, ties at the cut included.
#[test]
fn test_hubs_match_get_hub_genes() {
    let kme = rowmajor(&fx::HUB_KME_TABLE, 3);
    let hubs = hub_genes(&fx::HUB_LABELS, without_grey(&kme), 3).unwrap();
    // Module a has a three-way tie at the third place, so n_hubs = 3 returns
    // five genes.
    assert_eq!(hubs.len(), fx::HUB_GENE.len());
    for (row, (gene, module, value)) in hubs.iter().enumerate() {
        assert_eq!(*gene, fx::HUB_GENE[row], "row {row}");
        assert_eq!(*module, fx::HUB_MODULE[row], "row {row}");
        assert_eq!(*value, fx::HUB_KME[row], "row {row}");
    }
}

/// Grey never contributes hub genes.
#[test]
fn test_hubs_exclude_grey_even_with_high_grey_kme() {
    let kme = rowmajor(&fx::HUB_KME_TABLE, 3);
    let hubs = hub_genes(&fx::HUB_LABELS, without_grey(&kme), 3).unwrap();
    assert!(hubs.iter().all(|&(_, module, _)| module != 0));
}

/// Renaming matches `ResetModuleNames`.
#[test]
fn test_reset_module_names_matches_reset_module_names() {
    for (old, new) in fx::NAME_CASES {
        assert_eq!(reset_module_names(old, "M"), new, "{old:?}");
    }
}

/// Every gene lands in the set of its label.
#[test]
fn test_gene_sets_partition_the_gene_axis() {
    let sets = module_gene_sets(&[0, 2, 1, 2, 0, 3], 4).unwrap();
    assert_eq!(sets, vec![vec![0, 4], vec![2], vec![1, 3], vec![5]]);
}

/// Inputs the reviewer used to crash or silently corrupt the label functions.
#[test]
fn test_invalid_inputs_are_errors_not_panics_or_silent_results() {
    let ok = Mat::from_fn(4, 2, |i, j| (i * 3 + j) as f64);
    // sample counts differ: used to panic inside faer
    let short = Mat::from_fn(3, 1, |i, _| i as f64);
    assert!(kme_matrix(ok.as_ref(), short.as_ref()).is_err());
    // a label beyond the programme count: used to panic
    assert!(module_gene_sets(&[0, 3], 2).is_err());
    // NaN kME: `hub_genes` returned an empty list, `reassign_modules` moved the
    // gene
    let mut kme = Mat::from_fn(4, 2, |i, _| i as f64);
    kme[(1, 1)] = f64::NAN;
    assert!(hub_genes(&[1, 1, 1, 1], kme.as_ref(), 2).is_err());
    assert!(reassign_modules(&[1, 1, 1, 1], kme.as_ref()).is_err());
    // non-finite expression or eigengene: used to propagate as NaN kME
    let mut bad = ok.clone();
    bad[(2, 0)] = f64::INFINITY;
    assert!(kme_matrix(bad.as_ref(), ok.as_ref()).is_err());
    assert!(kme_matrix(ok.as_ref(), bad.as_ref()).is_err());
    // R's orderMEs stops on a NaN dissimilarity
    let mut nan = Mat::from_fn(6, 3, |i, j| ((i + 1) * (j + 2)) as f64 + (i % 2) as f64);
    nan[(2, 1)] = f64::NAN;
    assert!(order_eigengenes(nan.as_ref()).is_err());
}

/// A constant eigengene stays a documented, finite case, not an error.
#[test]
fn test_constant_eigengene_is_still_ordered() {
    let mut m = Mat::from_fn(6, 3, |i, j| ((i + 1) * (j + 2)) as f64 + (i % 2) as f64);
    for i in 0..6 {
        m[(i, 1)] = 5.0;
    }
    assert_eq!(order_eigengenes(m.as_ref()).unwrap().len(), 3);
}
