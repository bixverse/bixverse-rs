//! Phase 2A chain: R's metacell windows through Rust normalisation, soft powers and network
//! construction, against hdWGCNA 0.4.13 (`dev/gen_hdwgcna_chain_fixtures.R`).
//!
//! The metacell draw is random on both sides, so it is not compared here: the fixture stores R's
//! windows and what R computed from them, and every stage below receives R's intermediate matrix.
//! The stochastic end-to-end comparison runs on the real subsets in the `hdwgcna_zhou_prep` example.

use bixverse_methods::methods::hdwgcna::*;
use bixverse_sc::mc_generation::hdwgcna_prep::*;
use faer::Mat;

#[allow(dead_code, clippy::excessive_precision, clippy::large_const_arrays)]
mod fx {
    include!("hdwgcna_chain_fixtures/mod.rs");
}
#[path = "common/hdwgcna_toy.rs"]
mod toy;

/// Gene indices of R's datExpr columns, and R's windows of the group-A metacells (cells in
/// `METACELL_CELLS` order, `K` per metacell, all groups).
fn windows_a() -> Vec<Vec<usize>> {
    let all: Vec<&[usize]> = fx::METACELL_CELLS.chunks(fx::K).collect();
    fx::A_ROWS.iter().map(|&r| all[r].to_vec()).collect()
}

fn r_datexpr() -> Mat<f64> {
    let n = fx::DATEXPR_GENES.len();
    Mat::from_fn(fx::A_ROWS.len(), n, |i, j| fx::DATEXPR[i * n + j])
}

/// True when `a` and `b` induce the same partition: one-to-one label pairing, grey (0) fixed.
fn same_partition(a: &[usize], b: &[usize]) -> bool {
    let mut fwd = std::collections::HashMap::new();
    let mut back = std::collections::HashMap::new();
    a.len() == b.len()
        && a.iter().zip(b).all(|(&x, &y)| {
            (x == 0) == (y == 0)
                && *fwd.entry(x).or_insert(y) == y
                && *back.entry(y).or_insert(x) == x
        })
}

#[test]
fn test_toy_matches_the_r_generator() {
    let t = toy::toy(15);
    assert_eq!(t.counts_sum, fx::COUNTS_SUM, "counts diverge from R");
    assert!(
        (t.emb_sum - fx::EMB_SUM).abs() < 1e-8,
        "embedding diverges from R"
    );
}

#[test]
fn test_normalised_datexpr_matches_normalize_metacells() {
    let t = toy::toy(15);
    let dat =
        normalised_metacell_expression(&t.counts().cells(), &windows_a(), &fx::DATEXPR_GENES, 1e4)
            .unwrap();
    let r = r_datexpr();
    let worst = (0..r.nrows())
        .flat_map(|i| (0..r.ncols()).map(move |j| (i, j)))
        .map(|(i, j)| (dat[(i, j)] - r[(i, j)]).abs())
        .fold(0.0, f64::max);
    assert!(worst < 1e-10, "max |Rust - R| = {worst:e}");
}

#[test]
fn test_power_table_matches_test_soft_powers() {
    let fits = test_soft_powers(
        r_datexpr().as_ref(),
        &fx::POWER_TABLE_POWER,
        NetworkType::Signed,
        CorrelationMethod::Bicor,
    )
    .unwrap();
    for (fit, &r2) in fits.iter().zip(&fx::POWER_TABLE_R2) {
        assert!(
            (fit.scale_free_fit_r_squared - r2).abs() < 1e-9,
            "power {}",
            fit.power
        );
    }
}

#[test]
fn test_chain_from_r_windows_to_modules_matches_hdwgcna() {
    // R's windows -> Rust normalisation -> Rust network, with no R matrix in between.
    let t = toy::toy(15);
    let dat =
        normalised_metacell_expression(&t.counts().cells(), &windows_a(), &fx::DATEXPR_GENES, 1e4)
            .unwrap();
    let params = HdWgcnaParams {
        soft_power: SoftPower::Fixed(fx::POWER),
        min_module_size: fx::MIN_MODULE_SIZE,
        ..HdWgcnaParams::default()
    };
    let net = construct_network(dat.as_ref(), &params).unwrap();
    assert_eq!(net.selected_power, fx::POWER);
    assert!(
        same_partition(&net.module_labels, &fx::MODULE),
        "partitions differ: Rust {:?}\nR {:?}",
        net.module_labels,
        fx::MODULE
    );
}

#[test]
fn test_construct_network_on_r_datexpr_matches_modules_exactly() {
    // Same stage on R's own datExpr: isolates construct_network from the normalisation.
    let params = HdWgcnaParams {
        soft_power: SoftPower::Fixed(fx::POWER),
        min_module_size: fx::MIN_MODULE_SIZE,
        ..HdWgcnaParams::default()
    };
    let net = construct_network(r_datexpr().as_ref(), &params).unwrap();
    assert!(same_partition(&net.module_labels, &fx::MODULE));
}

#[test]
#[ignore = "needs the R reference directories: HDWGCNA_REF_DIRS=<dir/seedN>:<dir/seedN>:..."]
fn test_auto_power_matches_r_on_reference_runs() {
    // `dev/hdwgcna_phase2_reference.R` outputs: R's datExpr and the power ConstructNetwork chose.
    let dirs = std::env::var("HDWGCNA_REF_DIRS").expect("HDWGCNA_REF_DIRS");
    for dir in dirs.split(':') {
        let dir = std::path::Path::new(dir);
        let dim: Vec<usize> = std::fs::read_to_string(dir.join("datexpr.f64.dim"))
            .unwrap()
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        let bytes = std::fs::read(dir.join("datexpr.f64")).unwrap();
        let values: Vec<f64> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b))
            .collect();
        let dat = Mat::from_fn(dim[0], dim[1], |i, j| values[i * dim[1] + j]);
        let params = std::fs::read_to_string(dir.join("wgcna_params.R")).unwrap();
        let r_power: u32 = params
            .split("power = ")
            .nth(1)
            .and_then(|t| t.split(',').next())
            .unwrap()
            .parse()
            .unwrap();
        // The default is `Auto` with R's cut, Pearson network correlation notwithstanding.
        let params = HdWgcnaParams {
            network_correlation: CorrelationMethod::Pearson,
            ..HdWgcnaParams::default()
        };
        let net = construct_network(dat.as_ref(), &params).unwrap();
        assert_eq!(net.selected_power, r_power, "{}", dir.display());
        println!(
            "{}: power {} (R {r_power})",
            dir.display(),
            net.selected_power
        );
    }
}
