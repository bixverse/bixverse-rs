//! End-to-end parity for the edgeR quasi-likelihood chain, against edgeR
//! 4.8.2.
//!
//! `edge-rs` gates its own pieces against R already. What this file checks is
//! that the chain assembled in `methods::dge_bulk` is the chain edgeR runs:
//! the same filter, the same TMM factors, the same library sizes carried
//! through the subset, the same dispersion route, and the same F-test on top.
//! Getting any one of those in the wrong order still produces plausible
//! numbers, which is exactly why it is worth pinning.
//!
//! The fixture is 200 genes over eight samples in two groups of four. See
//! `tests/edger_fixtures/mod.rs` for how the counts are reproduced on both
//! sides without any float data crossing as text, and
//! `dev/gen_edger_fixtures.R` to regenerate it.

#![cfg(feature = "dge")]

use approx::assert_relative_eq;
use edge_rs::core::normalisation::NormMethod;
use edge_rs::glm::test::Tested;

use bixverse_rs::methods::dge_bulk::{
    EdgeRBinomialParams, EdgeRQlParams, run_edger_binomial, run_edger_ql,
};

mod edger_fixtures;
use edger_fixtures as fx;

////////////////
// Tolerances //
////////////////

/// Log-fold changes and abundances. Both are closed-form given the fit, so
/// they carry only the fit's own error.
const TOL_ESTIMATE: f64 = 1e-9;

/// The F statistic, which divides two quantities that each carry the fit's
/// error.
const TOL_F: f64 = 1e-8;

/// P-values. The F tail amplifies whatever error is in the statistic, and the
/// adjusted values inherit that.
const TOL_P: f64 = 1e-7;

///////////////
// Constants //
///////////////

/// Mean-count cut-off for the `min_mean` filter check.
const MIN_MEAN: f64 = 20.0;

///////////
// Tests //
///////////

/// The whole chain against `filterByExpr` -> `calcNormFactors` -> `glmQLFit`
/// -> `glmQLFTest` -> `topTags`.
#[test]
fn test_run_edger_ql_matches_edger() {
    let counts = fx::counts();
    let design = fx::design();

    let got = run_edger_ql(
        &counts,
        fx::N_GENES,
        fx::N_SAMPLES,
        &design,
        fx::N_COEF,
        &Tested::Coef(vec![1]),
        &EdgeRQlParams::default(),
    )
    .expect("run_edger_ql failed");

    let kept: Vec<usize> = got
        .genes_to_keep
        .iter()
        .enumerate()
        .filter(|(_, k)| **k)
        .map(|(gene, _)| gene)
        .collect();
    assert_eq!(kept, fx::KEPT, "filterByExpr disagrees");

    assert_relative_eq!(
        got.log_fc.as_slice(),
        fx::LOG_FC,
        max_relative = TOL_ESTIMATE
    );
    assert_relative_eq!(
        got.log_cpm.as_slice(),
        fx::LOG_CPM,
        max_relative = TOL_ESTIMATE
    );
    assert_relative_eq!(got.f_stat.as_slice(), fx::F_STAT, max_relative = TOL_F);
    assert_relative_eq!(got.p_val.as_slice(), fx::P_VALUE, max_relative = TOL_P);
    assert_relative_eq!(got.fdr.as_slice(), fx::FDR, max_relative = TOL_P);
}

/// A one-column contrast on the group is the same test as naming its
/// coefficient.
#[test]
fn test_a_contrast_reproduces_the_coefficient_test() {
    let counts = fx::counts();
    let design = fx::design();
    let params = EdgeRQlParams::default();

    let by_coef = run_edger_ql(
        &counts,
        fx::N_GENES,
        fx::N_SAMPLES,
        &design,
        fx::N_COEF,
        &Tested::Coef(vec![1]),
        &params,
    )
    .expect("run_edger_ql failed");

    let by_contrast = run_edger_ql(
        &counts,
        fx::N_GENES,
        fx::N_SAMPLES,
        &design,
        fx::N_COEF,
        &Tested::Contrast {
            values: vec![0.0, 1.0],
            n_contrasts: 1,
        },
        &params,
    )
    .expect("run_edger_ql failed");

    assert_relative_eq!(
        by_contrast.p_val.as_slice(),
        by_coef.p_val.as_slice(),
        max_relative = TOL_P
    );
    assert_relative_eq!(
        by_contrast.log_fc.as_slice(),
        by_coef.log_fc.as_slice(),
        max_relative = TOL_ESTIMATE
    );
}

/// Turning the filter off keeps every gene, and `min_mean` cuts on top of it.
#[test]
fn test_the_filters_compose() {
    let counts = fx::counts();
    let design = fx::design();

    let unfiltered = run_edger_ql(
        &counts,
        fx::N_GENES,
        fx::N_SAMPLES,
        &design,
        fx::N_COEF,
        &Tested::Coef(vec![1]),
        &EdgeRQlParams {
            filter: false,
            norm_method: NormMethod::None,
            ..Default::default()
        },
    )
    .expect("run_edger_ql failed");
    assert_eq!(
        unfiltered.genes_to_keep.iter().filter(|k| **k).count(),
        fx::N_GENES
    );
    assert_eq!(unfiltered.p_val.len(), fx::N_GENES);

    let by_mean = run_edger_ql(
        &counts,
        fx::N_GENES,
        fx::N_SAMPLES,
        &design,
        fx::N_COEF,
        &Tested::Coef(vec![1]),
        &EdgeRQlParams {
            filter: false,
            min_mean: MIN_MEAN,
            norm_method: NormMethod::None,
            ..Default::default()
        },
    )
    .expect("run_edger_ql failed");

    let kept = by_mean.genes_to_keep.iter().filter(|k| **k).count();
    assert!(kept > 0 && kept < fx::N_GENES, "min_mean kept {kept} genes");
    assert_eq!(by_mean.p_val.len(), kept);

    // The mask is over the whole universe, so it has to line up with the mean.
    for (gene, flag) in by_mean.genes_to_keep.iter().enumerate() {
        let mean = counts[gene * fx::N_SAMPLES..(gene + 1) * fx::N_SAMPLES]
            .iter()
            .sum::<f64>()
            / fx::N_SAMPLES as f64;
        assert_eq!(*flag, mean >= MIN_MEAN, "gene {gene} at mean {mean}");
    }
}

/// Filtering everything out is an error, not an empty table.
#[test]
fn test_an_empty_filter_is_rejected() {
    let counts = fx::counts();
    let design = fx::design();

    assert!(
        run_edger_ql(
            &counts,
            fx::N_GENES,
            fx::N_SAMPLES,
            &design,
            fx::N_COEF,
            &Tested::Coef(vec![1]),
            &EdgeRQlParams {
                filter: false,
                min_mean: 1e9,
                ..Default::default()
            },
        )
        .is_err()
    );
}

/// A TREAT threshold only ever weakens the evidence: no p-value drops below
/// the point null's, and the estimates do not move.
#[test]
fn test_a_fold_change_threshold_raises_p_values() {
    let counts = fx::counts();
    let design = fx::design();
    let run = |lfc: f64| {
        run_edger_ql(
            &counts,
            fx::N_GENES,
            fx::N_SAMPLES,
            &design,
            fx::N_COEF,
            &Tested::Coef(vec![1]),
            &EdgeRQlParams {
                lfc,
                upshot: false,
                ..Default::default()
            },
        )
        .expect("run_edger_ql failed")
    };
    let point = run(0.0);
    let treat = run(1.0);

    assert_relative_eq!(treat.log_fc.as_slice(), point.log_fc.as_slice());
    assert!(
        treat
            .p_val
            .iter()
            .zip(&point.p_val)
            .all(|(t, p)| *t >= *p * (1.0 - TOL_P))
    );
    assert!(treat.p_val.iter().zip(&point.p_val).any(|(t, p)| t > p));
}

/// Cell populations as paired counts: the shifted population comes out on
/// top, the pooled proportion is the plain ratio of sums, and a log odds-ratio
/// threshold only raises p-values.
#[test]
fn test_run_edger_binomial_finds_the_shifted_population() {
    const N_FEATURES: usize = 4;
    const N_SAMPLES: usize = 6;
    // Populations 1 to 3 hold steady; population 0 triples in the second
    // group. Every sample has 1,000 cells in total.
    let successes: Vec<f64> = vec![
        50.0, 55.0, 45.0, 160.0, 150.0, 170.0, //
        200.0, 190.0, 210.0, 205.0, 195.0, 200.0, //
        300.0, 310.0, 290.0, 295.0, 305.0, 300.0, //
        100.0, 95.0, 105.0, 98.0, 102.0, 100.0,
    ];
    let failures: Vec<f64> = successes.iter().map(|s| 1000.0 - s).collect();
    let design: Vec<f64> = (0..N_SAMPLES)
        .flat_map(|s| [1.0, if s < 3 { 0.0 } else { 1.0 }])
        .collect();
    let run = |lor: f64| {
        run_edger_binomial(
            &successes,
            &failures,
            N_FEATURES,
            N_SAMPLES,
            &design,
            2,
            &Tested::Coef(vec![1]),
            &EdgeRBinomialParams {
                abundance_trend: false,
                lor,
                upshot: false,
                ..Default::default()
            },
        )
        .expect("run_edger_binomial failed")
    };
    let point = run(0.0);

    assert_eq!(point.n_tested, 1);
    assert_relative_eq!(point.prop[0], 630.0 / 6000.0, max_relative = 1e-12);
    let best = (0..N_FEATURES)
        .min_by(|&a, &b| point.p_val[a].total_cmp(&point.p_val[b]))
        .unwrap();
    assert_eq!(best, 0);
    assert!(point.log_or[0] > 1.0);
    assert!(point.fdr[0] < 0.05);

    let treat = run(0.5);
    assert!(
        treat
            .p_val
            .iter()
            .zip(&point.p_val)
            .all(|(t, p)| *t >= *p * (1.0 - TOL_P))
    );
}
