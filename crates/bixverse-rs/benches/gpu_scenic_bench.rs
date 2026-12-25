//! CPU vs GPU wall-clock for SCENIC multi-tree regression.
//!
//! Two bench matrices measure different things:
//!
//! - **kernel**: single 64-target batch, low-level `fit_multi_trees_sparse`
//!   / `fit_multi_trees_gpu`. Per-batch kernel throughput. Regression guard
//!   for cross-batch amortisation work: this number should not get worse.
//! - **end_to_end**: multi-batch workload via `run_scenic_grn` /
//!   `run_scenic_grn_gpu` over in-memory counts, ~4000 targets in ~63 batches. Exposes
//!   CPU's rayon batch fan-out (rayon `into_par_iter` over batches, one
//!   `fit_multi_trees_sparse` per task) versus GPU's strictly sequential
//!   `for batch in ...` loop, which uploads the features once and reads the
//!   importances back at the end.
//!
//! Defaults to 10k cells for a fast baseline / regression run. For a sweep:
//!
//! * `SCENIC_BENCH_CELLS=10000,50000` - cell counts of both matrices
//! * `SCENIC_BENCH_TARGETS=1280` - targets of the end-to-end matrix
//! * `SCENIC_BENCH_ONLY=e2e` - substrings of the row labels to run
//!
//! Wave VRAM budget is bumped to 12 GiB so that it does not narrow the waves.
//!
//! Run with:
//! ```text
//! cargo bench --features gpu,single-cell --bench gpu_scenic_bench
//! ```
//!
//! `SCENIC_BENCH_COOLDOWN=<secs>` overrides the pause before each block of CPU
//! rows; `0` disables it.

#![cfg(feature = "sc-gpu")]
#![allow(clippy::field_reassign_with_default, clippy::needless_range_loop)]

use std::time::Instant;

use cubecl::wgpu::WgpuDevice;
use rand::prelude::*;
use rand::rngs::SmallRng;

use bixverse_rs::gpu::sc_gpu::scenic_gpu::{
    ScenicGpuParams, fit_multi_trees_gpu, run_scenic_grn_gpu,
};
use bixverse_rs::prelude::*;
use bixverse_rs::single_cell::sc_analysis::scenic::run_scenic_grn;
use bixverse_rs::single_cell::sc_analysis::scenic::{
    ExtraTreesConfig, RandomForestConfig, RegressionLearner, ScenicParams, TreeRegressorConfig,
    fit_multi_trees_sparse,
};
use bixverse_rs::single_cell::sc_data::store::in_memory::InMemoryCounts;
use bixverse_rs::single_cell::sc_utils::utils_tree::QuantisedStore;

////////////
// Shapes //
////////////

/// Default cell counts for both matrices. Kept small for a fast baseline run.
const CELL_COUNTS: &str = "10000";

/// Kernel matrix: predictor features in the single batch.
const N_FEATURES_KERNEL: usize = 1_000;

/// Kernel matrix: targets in the single batch.
const N_TARGETS_KERNEL: usize = 64;

/// End-to-end matrix: leading columns used as TF predictors.
const N_TFS_E2E: usize = 1_000;

/// End-to-end matrix: targets. At batch size 64 this is 63 batches, enough to
/// expose the rayon fan-out gap.
const N_TARGETS_E2E: usize = 4_000;

/// Gene batch size the end-to-end drivers use, only for reporting the batch
/// count.
const GENE_BATCH_SIZE: usize = 64;

/// Trees per ensemble.
const N_TREES: usize = 250;

/// Maximum tree depth.
const MAX_DEPTH: usize = 8;

/// Minimum samples per leaf.
const MIN_SAMPLES_LEAF: usize = 50;

/// Features tried per split. `0` lets the config pick its default.
const N_FEATURES_SPLIT: usize = 0;

/// Features that carry signal into the synthetic targets.
const N_INFORMATIVE: usize = 10;

/// Fraction of entries drawn non-zero.
const SPARSITY: f32 = 0.2;

/// Base seed for data generation and the fitters.
const SEED: usize = 20260708;

/// Measured iterations per kernel-matrix cell, after one warmup. The median is
/// reported.
const REPS: usize = 3;

/// Ceiling per bench iteration. Any shape whose warmup alone exceeds this is
/// skipped for that variant.
const SKIP_ABOVE_SECS: f32 = 300.0;

/// 12 GiB, above the library default, so that the budget does not narrow the
/// waves.
const BENCH_WAVE_BUDGET: usize = 12 * 1024 * 1024 * 1024;

/// Idle seconds before each block of CPU rows, so the package sheds the heat a
/// preceding GPU block put into it.
///
/// A thermally throttled package slows the CPU rows substantially. Rows run
/// CPU-first within a block, but `bench_kernel_matrix` still ends on a GPU row
/// and `bench_end_to_end_matrix` opens with a CPU one, and the same seam exists
/// between successive `CELL_COUNTS` iterations. Override with
/// `SCENIC_BENCH_COOLDOWN=0` to measure without it.
const COOLDOWN_SECS: u64 = 60;

/// Comma-separated entries of an environment variable.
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
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .collect()
}

/// Cell counts to run, from `SCENIC_BENCH_CELLS`.
///
/// ### Returns
///
/// The cell counts, the default set if the variable is unset.
fn cell_counts() -> Vec<usize> {
    env_list("SCENIC_BENCH_CELLS", CELL_COUNTS)
        .iter()
        .map(|n| n.parse().expect("SCENIC_BENCH_CELLS"))
        .collect()
}

/// Whether `SCENIC_BENCH_ONLY` selects the row `id`.
///
/// ### Params
///
/// * `id` - Row label
///
/// ### Returns
///
/// `true` if the variable is unset or one of its entries is part of `id`.
fn wanted(id: &str) -> bool {
    let only = env_list("SCENIC_BENCH_ONLY", "");
    only.is_empty() || only.iter().any(|o| id.contains(o.as_str()))
}

/// Genes regressed in the end-to-end matrix: the last `SCENIC_BENCH_TARGETS`
/// of the `n_genes` columns, all of them by default.
///
/// ### Params
///
/// * `n_genes` - Columns of the matrix
///
/// ### Returns
///
/// The gene indices.
fn e2e_genes(n_genes: usize) -> Vec<usize> {
    let n = std::env::var("SCENIC_BENCH_TARGETS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(n_genes)
        .min(n_genes);
    (n_genes - n..n_genes).collect()
}

////////////////
// Data build //
////////////////

/// Kernel-matrix quantised feature store: raw u8 bins.
fn make_features_kernel(n_samples: usize, seed: u64) -> QuantisedStore {
    let mut rng = SmallRng::seed_from_u64(seed);
    let data: Vec<u8> = (0..n_samples * N_FEATURES_KERNEL)
        .map(|_| rng.random())
        .collect();
    QuantisedStore::from_raw(data, n_samples, N_FEATURES_KERNEL)
}

/// Kernel-matrix synthetic targets: 10 informative features, boosted weights.
fn make_targets_kernel(
    x: &QuantisedStore,
    n_samples: usize,
    seed: u64,
) -> Vec<SparseAxis<u32, f32>> {
    let mut rng = SmallRng::seed_from_u64(seed);

    let mut weight_rng = SmallRng::seed_from_u64(0xF00D_BABE);
    let mut weights = vec![vec![0.0f32; N_INFORMATIVE]; N_TARGETS_KERNEL];
    for w_row in weights.iter_mut() {
        for w in w_row.iter_mut() {
            *w = weight_rng.random::<f32>() + 1.0;
        }
    }

    let feats: Vec<&[u8]> = (0..N_INFORMATIVE).map(|f| x.get_col(f)).collect();

    let mut cols_indices: Vec<Vec<usize>> = vec![Vec::new(); N_TARGETS_KERNEL];
    let mut cols_values: Vec<Vec<f32>> = vec![Vec::new(); N_TARGETS_KERNEL];
    for c in 0..n_samples {
        for t in 0..N_TARGETS_KERNEL {
            if rng.random::<f32>() < SPARSITY {
                let mut signal = 0.0f32;
                for f in 0..N_INFORMATIVE {
                    signal += weights[t][f] * (feats[f][c] as f32 / 255.0);
                }
                let noise: f32 = rng.random::<f32>() * 0.05;
                cols_indices[t].push(c);
                cols_values[t].push(signal + noise + 0.01);
            }
        }
    }
    cols_indices
        .into_iter()
        .zip(cols_values)
        .map(|(idx, vs)| SparseAxis::<u32, f32>::new_csc(idx, Vec::new(), Some(vs), n_samples))
        .collect()
}

/// End-to-end matrix: synthetic cells x genes CSC. All columns are treated
/// as targets by the top-level drivers; `tf_indices` picks the first
/// `N_TFS_E2E` as predictors.
fn make_csc_e2e(n_cells: usize, seed: u64) -> CompressedSparseData2<u16, f32> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let n_cols = N_TARGETS_E2E;

    let mut data: Vec<u16> = Vec::new();
    let mut data_2: Vec<f32> = Vec::new();
    let mut indices: Vec<usize> = Vec::new();
    let mut indptr: Vec<usize> = vec![0];

    // Cache first N_INFORMATIVE (which sit inside the TF range) so downstream
    // targets can carry real signal instead of pure noise.
    let mut tf_cache: Vec<Vec<f32>> = vec![vec![0.0f32; n_cells]; N_INFORMATIVE];

    for j in 0..n_cols {
        for c in 0..n_cells {
            if rng.random::<f32>() < SPARSITY {
                // Informative TFs get random baseline; other columns get
                // random baseline + summed signal from the cached TFs.
                let v: f32 = if j < N_INFORMATIVE {
                    let raw: f32 = rng.random_range(0.0..5.0);
                    tf_cache[j][c] = raw;
                    raw
                } else {
                    let mut signal = 0.0f32;
                    for f in 0..N_INFORMATIVE {
                        signal += 0.3 * tf_cache[f][c];
                    }
                    let noise: f32 = rng.random::<f32>();
                    (signal + noise).max(0.5)
                };
                if v > 1.0 {
                    indices.push(c);
                    data.push(v as u16);
                    data_2.push(v);
                }
            }
        }
        indptr.push(data.len());
    }

    CompressedSparseData2 {
        data,
        indices: indices.into_iter().map(|i| i as u32).collect(),
        indptr: indptr.into_iter().map(|i| i as u64).collect(),
        cs_type: CompressedSparseFormat::Csc,
        data_2: Some(data_2),
        shape: (n_cells, n_cols),
    }
}

/////////////
// Configs //
/////////////

/// Extra-trees config at the bench's tree shape.
fn et_config() -> ExtraTreesConfig {
    let mut c = ExtraTreesConfig::default();
    c.n_trees = N_TREES;
    c.max_depth = Some(MAX_DEPTH);
    c.min_samples_leaf = MIN_SAMPLES_LEAF;
    c.n_features_split = N_FEATURES_SPLIT;
    c
}

/// Random-forest config at the bench's tree shape.
fn rf_config() -> RandomForestConfig {
    let mut c = RandomForestConfig::default();
    c.n_trees = N_TREES;
    c.max_depth = Some(MAX_DEPTH);
    c.min_samples_leaf = MIN_SAMPLES_LEAF;
    c.n_features_split = N_FEATURES_SPLIT;
    c
}

/// Build a full [`ScenicParams`] suitable for the end-to-end matrix.
///
/// - `random` gene batching to avoid the PCA overhead of `correlated`;
/// - `min_counts` / `min_cells` zeroed so nothing gets filtered out.
fn scenic_params_e2e(learner: RegressionLearner) -> ScenicParams {
    ScenicParams {
        min_counts: 0,
        min_cells: 0.0,
        regression_learner: learner,
        gene_batch_strategy: "random".to_string(),
        gene_batch_size: None,
        n_pcs: 50,
        n_subsample: 100_000,
    }
}

/// Default wgpu device, if one can be brought up.
///
/// ### Returns
///
/// The device, or `None` when creating a client panics.
fn try_device() -> Option<WgpuDevice> {
    let device = WgpuDevice::default();
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        cubecl::Device::from(device.clone()).client();
    }))
    .ok()
    .map(|_| device)
}

////////////
// Timing //
////////////

/// Sleep [`COOLDOWN_SECS`] (or the `SCENIC_BENCH_COOLDOWN` override) and say so.
fn cooldown() {
    let secs = std::env::var("SCENIC_BENCH_COOLDOWN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(COOLDOWN_SECS);
    if secs == 0 {
        return;
    }
    println!("  (cooling down {secs}s before the CPU rows)");
    std::thread::sleep(std::time::Duration::from_secs(secs));
}

/// Short label for a cell count.
///
/// ### Params
///
/// * `cells` - Number of cells
///
/// ### Returns
///
/// The count in thousands, e.g. `10k`.
fn label(cells: usize) -> String {
    format!("{}k", cells / 1000)
}

/// One warmup plus [`REPS`] measured iterations, median in seconds.
///
/// ### Params
///
/// * `f` - The workload, called repeatedly
///
/// ### Returns
///
/// The median, or `None` if the warmup alone crosses [`SKIP_ABOVE_SECS`].
fn median_of<F>(mut f: F) -> Option<f32>
where
    F: FnMut(),
{
    let t0 = Instant::now();
    f();
    let warm = t0.elapsed().as_secs_f32();
    if warm > SKIP_ABOVE_SECS {
        return None;
    }

    let mut times = Vec::with_capacity(REPS);
    for _ in 0..REPS {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f32());
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Some(times[REPS / 2])
}

///////////////////
// Kernel matrix //
///////////////////

/// Time the CPU fitter on one kernel-matrix shape and print the result.
///
/// ### Params
///
/// * `n_samples` - Number of cells
/// * `x` - Quantised predictor store
/// * `axes` - Target columns
/// * `config` - Tree ensemble config
/// * `id` - Row label
fn run_kernel_cpu(
    n_samples: usize,
    x: &QuantisedStore,
    axes: &[SparseAxis<u32, f32>],
    config: &dyn TreeRegressorConfig,
    id: &str,
) {
    if !wanted(id) {
        return;
    }
    println!("  {id}: running (CPU)...");
    match median_of(|| {
        fit_multi_trees_sparse(axes, x, n_samples, config, SEED).expect("CPU fit failed");
    }) {
        Some(t) => println!("  {id}: {t:.2}s"),
        None => println!("  {id}: SKIPPED (warmup > {SKIP_ABOVE_SECS:.0}s)"),
    }
}

/// Time the GPU fitter on one kernel-matrix shape and print the result.
///
/// ### Params
///
/// * `n_samples` - Number of cells
/// * `x` - Quantised predictor store
/// * `axes` - Target columns
/// * `config` - Tree ensemble config
/// * `device` - wgpu device
/// * `id` - Row label
fn run_kernel_gpu(
    n_samples: usize,
    x: &QuantisedStore,
    axes: &[SparseAxis<u32, f32>],
    config: &dyn TreeRegressorConfig,
    device: &WgpuDevice,
    id: &str,
) {
    let params = ScenicGpuParams {
        wave_byte_budget: BENCH_WAVE_BUDGET,
    };
    if !wanted(id) {
        return;
    }
    println!("  {id}: running (GPU)...");
    match median_of(|| {
        fit_multi_trees_gpu(
            axes,
            x,
            n_samples,
            config,
            SEED,
            device.clone().into(),
            &params,
        )
        .expect("GPU fit failed");
    }) {
        Some(t) => println!("  {id}: {t:.2}s"),
        None => println!("  {id}: SKIPPED (warmup > {SKIP_ABOVE_SECS:.0}s)"),
    }
}

/// Single-batch kernel throughput, CPU against GPU, for every cell count.
///
/// ### Params
///
/// * `device` - wgpu device
fn bench_kernel_matrix(device: &WgpuDevice) {
    println!(
        "\n=== kernel matrix: {} TFs x {} targets (1 batch) x {} trees ===",
        N_FEATURES_KERNEL, N_TARGETS_KERNEL, N_TREES,
    );
    let et = et_config();
    let rf = rf_config();

    for n in cell_counts() {
        let l = label(n);
        if !["et_cpu", "rf_cpu", "et_gpu", "rf_gpu"]
            .iter()
            .any(|r| wanted(&format!("{r}_{l}")))
        {
            continue;
        }
        println!("--- kernel shape {n} cells ---");

        let x = make_features_kernel(n, SEED as u64 + n as u64);
        let axes = make_targets_kernel(&x, n, SEED as u64 + n as u64 + 1);

        // CPU rows first, then GPU, with a cooldown in front so a preceding GPU
        // block cannot throttle them. See [`COOLDOWN_SECS`].
        cooldown();
        run_kernel_cpu(n, &x, &axes, &et, &format!("et_cpu_{l}"));
        run_kernel_cpu(n, &x, &axes, &rf, &format!("rf_cpu_{l}"));
        run_kernel_gpu(n, &x, &axes, &et, device, &format!("et_gpu_{l}"));
        run_kernel_gpu(n, &x, &axes, &rf, device, &format!("rf_gpu_{l}"));
        println!();
    }
}

///////////////////////
// End-to-end matrix //
///////////////////////

/// Single measured iteration with no warmup, so the bench can complete on
/// GPU without hitting the kernel-matrix skip threshold. E2E numbers land
/// in the many-hundreds-of-seconds range and one honest sample is enough
/// to see whether GPU is winning or losing.
///
/// ### Params
///
/// * `f` - The workload
///
/// ### Returns
///
/// Elapsed seconds.
fn single_shot<F: FnOnce()>(f: F) -> f32 {
    let t0 = Instant::now();
    f();
    t0.elapsed().as_secs_f32()
}

/// Time the CPU end-to-end driver once and print the result.
///
/// ### Params
///
/// * `csc` - Cells x genes counts
/// * `params` - SCENIC parameters
/// * `id` - Row label
fn run_e2e_cpu(csc: &CompressedSparseData2<u16, f32>, params: &ScenicParams, id: &str) {
    if !wanted(id) {
        return;
    }
    println!("  {id}: running (CPU)...");
    let counts = InMemoryCounts::from_sparse(csc, None).expect("in-memory counts");
    let cells: Vec<usize> = (0..csc.shape.0).collect();
    let genes = e2e_genes(csc.shape.1);
    let tf_indices: Vec<usize> = (0..N_TFS_E2E).collect();
    let t = single_shot(|| {
        run_scenic_grn(
            &counts.genes(),
            &cells,
            &genes,
            &tf_indices,
            params,
            SEED,
            0,
        )
        .expect("CPU e2e fit failed");
    });
    println!("  {id}: {t:.2}s");
}

/// Time the GPU end-to-end driver once and print the result.
///
/// ### Params
///
/// * `csc` - Cells x genes counts
/// * `params` - SCENIC parameters
/// * `device` - wgpu device
/// * `id` - Row label
fn run_e2e_gpu(
    csc: &CompressedSparseData2<u16, f32>,
    params: &ScenicParams,
    device: &WgpuDevice,
    id: &str,
) {
    let gpu_params = ScenicGpuParams {
        wave_byte_budget: BENCH_WAVE_BUDGET,
    };
    if !wanted(id) {
        return;
    }
    println!("  {id}: running (GPU)...");
    let counts = InMemoryCounts::from_sparse(csc, None).expect("in-memory counts");
    let cells: Vec<usize> = (0..csc.shape.0).collect();
    let genes = e2e_genes(csc.shape.1);
    let tf_indices: Vec<usize> = (0..N_TFS_E2E).collect();
    let t = single_shot(|| {
        run_scenic_grn_gpu(
            &counts.genes(),
            &cells,
            &genes,
            &tf_indices,
            params,
            &gpu_params,
            SEED,
            device.clone().into(),
            0,
        )
        .expect("GPU e2e fit failed");
    });
    println!("  {id}: {t:.2}s");
}

/// Multi-batch end-to-end wall clock, CPU against GPU, for every cell count.
///
/// ### Params
///
/// * `device` - wgpu device
fn bench_end_to_end_matrix(device: &WgpuDevice) {
    let n_targets = e2e_genes(N_TARGETS_E2E).len();
    println!(
        "\n=== end_to_end matrix: {} TFs x {} targets (~{} batches) x {} trees ===",
        N_TFS_E2E,
        n_targets,
        n_targets.div_ceil(GENE_BATCH_SIZE),
        N_TREES,
    );

    let et_params = scenic_params_e2e(RegressionLearner::ExtraTrees(et_config()));
    let rf_params = scenic_params_e2e(RegressionLearner::RandomForest(rf_config()));

    for n in cell_counts() {
        let l = label(n);
        println!("--- e2e shape {n} cells ---");

        let csc = make_csc_e2e(n, SEED as u64 + n as u64 + 2);

        // CPU rows first; see [`COOLDOWN_SECS`]. The cooldown matters
        // more here than anywhere else: this is the first CPU row after the
        // whole kernel matrix, whose last row is a GPU one.
        cooldown();
        run_e2e_cpu(&csc, &et_params, &format!("et_e2e_cpu_{l}"));
        run_e2e_cpu(&csc, &rf_params, &format!("rf_e2e_cpu_{l}"));
        run_e2e_gpu(&csc, &et_params, device, &format!("et_e2e_gpu_{l}"));
        run_e2e_gpu(&csc, &rf_params, device, &format!("rf_e2e_gpu_{l}"));
        println!();
    }
}

fn main() {
    println!("gpu_scenic_bench: median-of-{REPS} wall clock");
    println!("  skip threshold: warmup > {SKIP_ABOVE_SECS:.0}s");

    let device = match try_device() {
        Some(d) => d,
        None => {
            println!("no wgpu device available, aborting");
            std::process::exit(1);
        }
    };

    bench_kernel_matrix(&device);
    bench_end_to_end_matrix(&device);
}
