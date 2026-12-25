//! Chain test: R's metacell windows through Rust normalisation, soft powers and network
//! construction, against hdWGCNA 0.4.13 (`dev/gen_hdwgcna_chain_fixtures.R`).
//!
//! The metacell draw is random on both sides, so it is not compared here: the fixture stores R's
//! windows and what R computed from them (row sums of its `datExpr`, power table, power, module of
//! every gene). Rust normalises R's windows itself and the stages below run on that matrix. The
//! network stages on R's own `datExpr` are covered by the `bixverse-methods` fixtures.

use bixverse_methods::methods::hdwgcna::*;
use bixverse_sc::mc_generation::cell_aggregation_utils::aggregate_meta_cells;
use bixverse_sc::mc_generation::hdwgcna_prep::*;
use faer::Mat;

#[allow(dead_code, clippy::excessive_precision, clippy::large_const_arrays)]
mod fx {
    include!("hdwgcna_chain_fixtures/mod.rs");
}
#[path = "common/hdwgcna_toy.rs"]
mod toy;

/// Absolute tolerance of the embedding checksum: the LCG sums agree to rounding.
const EMB_SUM_TOLERANCE: f64 = 1e-8;
/// Relative tolerance of a row sum of the f32 normalised layer against R's f64 `datExpr`.
const SUM_RELATIVE_TOLERANCE: f64 = f32::EPSILON as f64;
/// Absolute tolerance of the scale-free fit against R's table, which R computes on f64 values.
/// The f32 normalised layer moves it by about 2e-7.
const R2_TOLERANCE: f64 = 1e-6;

/// Gene indices of R's datExpr columns, and R's windows of the group-A metacells (cells in
/// `METACELL_CELLS` order, `K` per metacell, all groups).
fn windows_a() -> Vec<Vec<usize>> {
    let all: Vec<&[usize]> = fx::METACELL_CELLS.chunks(fx::K).collect();
    fx::A_ROWS.iter().map(|&r| all[r].to_vec()).collect()
}

/// Rust's `datExpr` of group A: R's windows through the store's normalised layer, the selected
/// genes as columns.
fn rust_datexpr(t: &toy::Toy) -> Mat<f64> {
    let windows = windows_a();
    let refs: Vec<&[usize]> = windows.iter().map(Vec::as_slice).collect();
    let agg = aggregate_meta_cells(
        &t.counts().cells(),
        &refs,
        toy::STORE_TARGET_SIZE,
        toy::N_GENES,
    )
    .unwrap();
    let rows: Vec<usize> = (0..windows.len()).collect();
    dense_normalised_layer(&agg, &rows, &fx::DATEXPR_GENES).unwrap()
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
        (t.emb_sum - fx::EMB_SUM).abs() < EMB_SUM_TOLERANCE,
        "embedding diverges from R"
    );
}

#[test]
fn test_normalised_datexpr_matches_normalize_metacells() {
    let dat = rust_datexpr(&toy::toy(15));
    assert_eq!(dat.nrows(), fx::DATEXPR_ROW_SUMS.len());
    // the store holds the normalised layer in f32, R computes in f64
    for (i, want) in fx::DATEXPR_ROW_SUMS.iter().enumerate() {
        let got: f64 = (0..dat.ncols()).map(|j| dat[(i, j)]).sum();
        assert!(
            (got - want).abs() <= SUM_RELATIVE_TOLERANCE * want.abs(),
            "row {i}: {got} vs R {want}"
        );
    }
}

#[test]
fn test_power_table_matches_test_soft_powers() {
    let fits = test_soft_powers(
        rust_datexpr(&toy::toy(15)).as_ref(),
        &fx::POWER_TABLE_POWER,
        NetworkType::Signed,
        CorrelationMethod::Bicor,
    )
    .unwrap();
    for (fit, &r2) in fits.iter().zip(&fx::POWER_TABLE_R2) {
        assert!(
            (fit.scale_free_fit_r_squared - r2).abs() <= R2_TOLERANCE,
            "power {}: {} vs R {r2}",
            fit.power,
            fit.scale_free_fit_r_squared
        );
    }
}

#[test]
fn test_chain_from_r_windows_to_modules_matches_hdwgcna() {
    // R's windows -> Rust normalisation -> Rust network, with no R matrix in between.
    let dat = rust_datexpr(&toy::toy(15));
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
#[ignore = "needs the R reference directories: HDWGCNA_REF_DIRS=<dir/seedN>:<dir/seedN>:..."]
fn test_auto_power_matches_r_on_reference_runs() {
    // `dev/hdwgcna_reference.R` outputs: R's datExpr and the power ConstructNetwork chose.
    let dirs = std::env::var("HDWGCNA_REF_DIRS")
        .expect("set HDWGCNA_REF_DIRS to <dir/seedN>:<dir/seedN>:...");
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
