//! CPU timings and recovery of known regulators for the three SCENIC learners.
//!
//! The `kernel` rows run on one thread: one 64-target batch for RandomForest
//! and ExtraTrees, a few single targets for GRNBoost2. The `e2e` rows go
//! through `run_scenic_grn` with the usual rayon fan-out.
//!
//! The default input is a simulated count matrix with sparse TFs, in which
//! every target has [`N_DRIVERS`] known regulators; `recovery` is the share of
//! them among each target's top [`N_DRIVERS`] TFs.
//!
//! Run with:
//! ```text
//! cargo bench -p bixverse-rs --features single-cell --bench scenic_cpu_bench
//! ```
//!
//! Environment:
//!
//! * `SCENIC_CPU_CELLS` - cells, comma-separated (default `5000,20000`)
//! * `SCENIC_CPU_ONLY` - substrings of the row labels to run, comma-separated
//! * `SCENIC_CPU_REPS` - repetitions per kernel row, the minimum is reported
//! * `SCENIC_CPU_SEED` - seed of the fits, to compare against seed noise
//! * `SCENIC_CPU_MTX`, `SCENIC_CPU_TFS` - a cells x genes mtx whose first
//!   `SCENIC_CPU_TFS` genes are the TFs, in place of the simulation
//! * `SCENIC_CPU_DUMP` - directory for the importances, raw f32, target-major

#![cfg(feature = "single-cell")]

use std::time::Instant;

use indexmap::IndexSet;
use rand::prelude::*;
use rand::rngs::SmallRng;
use rand_distr::{Distribution, Gamma, LogNormal, Poisson};
use rayon::prelude::*;

use bixverse_rs::prelude::*;
use bixverse_rs::single_cell::sc_analysis::scenic::*;
use bixverse_rs::single_cell::sc_data::mtx::read_mtx_csr;
use bixverse_rs::single_cell::sc_data::store::in_memory::{InMemoryCounts, NormLayer};
use bixverse_rs::single_cell::sc_utils::utils_tree::QuantisedStore;

/// Simulated TFs.
const N_TFS: usize = 1_000;

/// Simulated targets.
const N_TARGETS: usize = 640;

/// Regulators of each simulated target.
const N_DRIVERS: usize = 5;

/// Targets of the RandomForest and ExtraTrees kernel rows, one full batch.
const KERNEL_BATCH: usize = 64;

/// Targets of the GRNBoost2 kernel rows.
const KERNEL_GBM: usize = 8;

/// Targets of the end-to-end rows.
const E2E_TARGETS: usize = 640;

/// Default seed of every fit.
const SEED: usize = 42;

/// A cells x genes count matrix with the TFs in front.
struct Data {
    /// Counts.
    values: Vec<u32>,
    /// Gene of each count.
    indices: Vec<u32>,
    /// Cell offsets.
    indptr: Vec<usize>,
    /// Number of genes.
    n_genes: usize,
    /// Number of leading genes that are TFs.
    n_tfs: usize,
    /// Regulators per target, empty for a real matrix.
    drivers: Vec<Vec<usize>>,
}

/// Comma-separated environment variable, or the default.
///
/// ### Params
///
/// * `name` - The variable
/// * `default` - Its value when unset
///
/// ### Returns
///
/// The non-empty entries.
fn env_list(name: &str, default: &str) -> Vec<String> {
    std::env::var(name)
        .unwrap_or_else(|_| default.to_string())
        .split(',')
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

/// Gamma-Poisson TFs with log-normal means, targets driven by a few of them.
///
/// ### Params
///
/// * `n_cells` - Number of cells
///
/// ### Returns
///
/// The counts and the true drivers of every target.
fn simulate(n_cells: usize) -> Data {
    let mut rng = SmallRng::seed_from_u64(7);
    let means = LogNormal::new(-1.6f64, 1.1).unwrap();
    let tf_mean: Vec<f64> = (0..N_TFS).map(|_| means.sample(&mut rng)).collect();
    let tg_mean: Vec<f64> = (0..N_TARGETS).map(|_| means.sample(&mut rng)).collect();
    // Drivers need enough counts to be recoverable at all
    let usable: Vec<usize> = (0..N_TFS).filter(|&t| tf_mean[t] > 0.3).collect();
    let drivers: Vec<Vec<usize>> = (0..N_TARGETS)
        .map(|_| usable.sample(&mut rng, N_DRIVERS).copied().collect())
        .collect();

    let rows: Vec<(Vec<u32>, Vec<u32>)> = (0..n_cells)
        .into_par_iter()
        .map(|c| {
            let mut rng = SmallRng::seed_from_u64(1_000_003 * c as u64 + 11);
            let gamma = Gamma::new(1.0f64, 1.0).unwrap();
            let activity: Vec<f64> = (0..N_TFS).map(|_| gamma.sample(&mut rng)).collect();
            let (mut idx, mut val) = (Vec::new(), Vec::new());
            for g in 0..N_TFS + N_TARGETS {
                let rate = if g < N_TFS {
                    tf_mean[g] * activity[g]
                } else {
                    let d = &drivers[g - N_TFS];
                    let a: f64 = d.iter().map(|&t| activity[t]).sum::<f64>() / d.len() as f64;
                    tg_mean[g - N_TFS] * a * a
                };
                let count = Poisson::new(rate.max(1e-9)).unwrap().sample(&mut rng) as u32;
                if count > 0 {
                    idx.push(g as u32);
                    val.push(count);
                }
            }
            (idx, val)
        })
        .collect();

    let mut data = Data {
        values: Vec::new(),
        indices: Vec::new(),
        indptr: vec![0],
        n_genes: N_TFS + N_TARGETS,
        n_tfs: N_TFS,
        drivers,
    };
    for (idx, val) in rows {
        data.indices.extend(idx);
        data.values.extend(val);
        data.indptr.push(data.values.len());
    }
    data
}

/// The first `n_cells` cells of a cells x genes mtx.
///
/// ### Params
///
/// * `path` - The mtx file
/// * `n_tfs` - Leading genes treated as TFs
/// * `n_cells` - Cells to keep, at most those in the file
///
/// ### Returns
///
/// The counts, without known drivers.
fn load(path: &str, n_tfs: usize, n_cells: usize) -> Data {
    let csr = read_mtx_csr::<_, u32>(path, true).expect("mtx");
    let n_cells = n_cells.min(csr.shape.0);
    let indptr: Vec<usize> = csr.indptr[..=n_cells].iter().map(|&p| p as usize).collect();
    let nnz = indptr[n_cells];
    Data {
        values: csr.data[..nnz].to_vec(),
        indices: csr.indices[..nnz].to_vec(),
        indptr,
        n_genes: csr.shape.1,
        n_tfs,
        drivers: Vec::new(),
    }
}

/// The learners to run, by label.
///
/// ### Returns
///
/// Label and learner of every row.
fn learners() -> Vec<(&'static str, RegressionLearner)> {
    let gbm = |n_features_split| {
        RegressionLearner::GradientBoosting(GradientBoostingConfig {
            n_features_split,
            ..Default::default()
        })
    };
    vec![
        ("rf", RegressionLearner::RandomForest(Default::default())),
        ("et", RegressionLearner::ExtraTrees(Default::default())),
        ("gbm_default", gbm(0)),
        ("gbm_100", gbm(100)),
        ("gbm_all", gbm(usize::MAX)),
    ]
}

/// Share of the known regulators among each target's top TFs.
///
/// ### Params
///
/// * `rows` - Importances per target, one value per TF
/// * `drivers` - True regulators per target, empty if unknown
///
/// ### Returns
///
/// The share to three decimals, or `-` without known drivers.
fn recovery(rows: &[Vec<f32>], drivers: &[Vec<usize>]) -> String {
    if drivers.is_empty() {
        return "-".to_string();
    }
    let mut hits = 0usize;
    for (row, truth) in rows.iter().zip(drivers) {
        let mut order: Vec<usize> = (0..row.len()).collect();
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
        hits += order[..N_DRIVERS]
            .iter()
            .filter(|t| truth.contains(t))
            .count();
    }
    format!("{:.3}", hits as f64 / (rows.len() * N_DRIVERS) as f64)
}

/// Print one row and write the importances if asked to.
///
/// ### Params
///
/// * `label` - Row label, also the dump file name
/// * `secs` - Wall time
/// * `rows` - Importances per target
/// * `drivers` - True regulators per target, empty if unknown
fn report(label: &str, secs: f64, rows: &[Vec<f32>], drivers: &[Vec<usize>]) {
    println!(
        "{label:<28} {secs:>9.3} s   recovery {}",
        recovery(rows, drivers)
    );
    if let Ok(dir) = std::env::var("SCENIC_CPU_DUMP") {
        let bytes: Vec<u8> = rows
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        std::fs::write(format!("{dir}/{label}.f32"), bytes).expect("dump");
    }
}

/// Kernel and end-to-end rows for one matrix.
///
/// ### Params
///
/// * `data` - The matrix
/// * `only` - Substrings of the rows to run, empty for all
/// * `reps` - Repeats of a kernel row, the best one counts
/// * `seed` - Random seed
fn run(data: &Data, only: &[String], reps: usize, seed: usize) {
    let n_cells = data.indptr.len() - 1;
    let n_tfs = data.n_tfs;
    let counts = InMemoryCounts::new(
        &data.values,
        &data.indices,
        data.indptr.clone(),
        true,
        (n_cells, data.n_genes),
        NormLayer::Derived { target_size: 1e4 },
        None,
    )
    .expect("counts");
    let reader = counts.genes();
    let cells: Vec<usize> = (0..n_cells).collect();
    let tfs: Vec<usize> = (0..n_tfs).collect();
    let cell_set: IndexSet<u32> = (0..n_cells as u32).collect();

    let tf_csc: CompressedSparseData2<u16, f32> = reader
        .read_genes_sparse(&tfs, Some(&cell_set), &DataLayerReturn::Norm)
        .expect("tfs");
    println!(
        "\n{n_cells} cells, {n_tfs} TFs (density {:.3})",
        tf_csc.indices.len() as f64 / (n_cells * n_tfs) as f64
    );
    let store = QuantisedStore::from_csc(&tf_csc, n_cells).expect("store");
    let targets: Vec<usize> = (n_tfs..n_tfs + KERNEL_BATCH).collect();
    let csc: CompressedSparseData2<u32, f32> = reader
        .read_genes_sparse(&targets, Some(&cell_set), &DataLayerReturn::BothLayers)
        .expect("targets");
    let axes = csc.to_sparse_axes();

    let wanted = |l: &str| only.is_empty() || only.iter().any(|o| l.contains(o.as_str()));
    for (name, learner) in learners() {
        let label = format!("kernel_{name}_{n_cells}");
        if wanted(&label) {
            let mut best = f64::INFINITY;
            let mut rows = Vec::new();
            for _ in 0..reps {
                let t = Instant::now();
                rows = match &learner {
                    RegressionLearner::RandomForest(c) => {
                        fit_multi_trees_sparse(&axes, &store, n_cells, c, seed).expect("rf")
                    }
                    RegressionLearner::ExtraTrees(c) => {
                        fit_multi_trees_sparse(&axes, &store, n_cells, c, seed).expect("et")
                    }
                    RegressionLearner::GradientBoosting(c) => axes[..KERNEL_GBM]
                        .iter()
                        .map(|a| fit_grnboost2_sparse(a, &store, n_cells, c, seed).expect("gbm"))
                        .collect(),
                };
                best = best.min(t.elapsed().as_secs_f64());
            }
            report(&label, best, &rows, &data.drivers);
        }

        let label = format!("e2e_{name}_{n_cells}");
        if wanted(&label) {
            let genes: Vec<usize> = (n_tfs..(n_tfs + E2E_TARGETS).min(data.n_genes)).collect();
            let params = ScenicParams {
                regression_learner: learner,
                gene_batch_strategy: "random".to_string(),
                ..Default::default()
            };
            let t = Instant::now();
            let imp = run_scenic_grn(&reader, &cells, &genes, &tfs, &params, seed, 0).expect("grn");
            let secs = t.elapsed().as_secs_f64();
            let rows: Vec<Vec<f32>> = (0..imp.nrows())
                .map(|i| (0..imp.ncols()).map(|j| imp[(i, j)]).collect())
                .collect();
            report(&label, secs, &rows, &data.drivers);
        }
    }
}

/// Run every selected row for every cell count; settings are env vars.
fn main() {
    let only = env_list("SCENIC_CPU_ONLY", "");
    let number = |name: &str, default: usize| {
        std::env::var(name)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(default)
    };
    let reps = number("SCENIC_CPU_REPS", 1);
    let seed = number("SCENIC_CPU_SEED", SEED);
    for n in env_list("SCENIC_CPU_CELLS", "5000,20000") {
        let n_cells: usize = n.parse().expect("SCENIC_CPU_CELLS");
        let data = match std::env::var("SCENIC_CPU_MTX") {
            Ok(path) => {
                let n_tfs = std::env::var("SCENIC_CPU_TFS").expect("SCENIC_CPU_TFS");
                load(&path, n_tfs.parse().expect("SCENIC_CPU_TFS"), n_cells)
            }
            Err(_) => simulate(n_cells),
        };
        run(&data, &only, reps, seed);
    }
}
