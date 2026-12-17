//! hdWGCNA network preparation on the tutorial dataset (Zhou 2020 control, INH network).
//!
//! Gene selection, metacells, normalised datExpr and the soft-power table, checked against the
//! hdWGCNA 0.4.13 run of `dev/hdwgcna_phase2_reference.R`.
//!
//! ```text
//! Rscript dev/export_hdwgcna_zhou.R Zhou_2020_control.rds <zhou_dir>
//! Rscript dev/hdwgcna_phase2_reference.R Zhou_2020_control.rds <ref_dir> 1
//! cargo run --release -p bixverse-sc --example hdwgcna_zhou_prep -- <zhou_dir> <ref_dir>/seed1 [<network_genes.txt>]
//! ```
//!
//! A validation subset (`dev/hdwgcna_make_subset.R`) passes its gene list as the third argument and
//! `min_cells` as the fourth (default 100); R used `SetupForWGCNA(gene_select = "custom")` there.
//! ```text
//! ```
//!
//! Controlled part: R's own metacell windows feed the Rust normalisation and R's datExpr feeds the
//! Rust power table, so any difference is the stage under test. End-to-end part: Rust draws its own
//! metacells from the harmony embedding and the power choice is compared with R's.

use std::{env, error::Error, fs, io::Read, path::Path, time::Instant};

use bixverse_methods::methods::hdwgcna::{
    CorrelationMethod, HdWgcnaParams, NetworkType, construct_network, select_power,
    test_soft_powers,
};
use bixverse_sc::mc_generation::hdwgcna_prep::*;
use bixverse_sc_data::store::in_memory::*;
use faer::{Mat, MatRef};
use rustc_hash::FxHashMap;

const NETWORK: &str = "INH";
const FRACTION: f64 = 0.05;
const TARGET_SIZE: f64 = 1e4;

fn read_matrix(path: &Path, dim_file: &Path) -> Result<Mat<f64>, Box<dyn Error>> {
    let dim = fs::read_to_string(dim_file)?;
    let dim: Vec<usize> = dim
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    let mut bytes = Vec::new();
    fs::File::open(path)?.read_to_end(&mut bytes)?;
    let values: Vec<f64> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b))
        .collect();
    Ok(Mat::from_fn(dim[0], dim[1], |i, j| values[i * dim[1] + j]))
}

fn max_abs_diff(a: MatRef<f64>, b: MatRef<f64>) -> f64 {
    let mut worst = 0.0f64;
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            worst = worst.max((a[(i, j)] - b[(i, j)]).abs());
        }
    }
    worst
}

/// Power R used, from its `wgcna_params.R` dump.
fn r_params_power(reference: &Path) -> Result<String, Box<dyn Error>> {
    let params = fs::read_to_string(reference.join("wgcna_params.R"))?;
    Ok(params
        .split("power = ")
        .nth(1)
        .and_then(|t| t.split(',').next())
        .unwrap_or("?")
        .to_owned())
}

/// Number of non-grey modules (label 0 is grey).
fn n_modules(labels: &[usize]) -> usize {
    labels
        .iter()
        .filter(|&&l| l > 0)
        .collect::<std::collections::BTreeSet<_>>()
        .len()
}

/// Hubert-Arabie adjusted Rand index of two labelings of the same genes (grey counts as a class).
fn adjusted_rand_index(a: &[usize], b: &[usize]) -> f64 {
    let choose2 = |n: usize| (n * n.saturating_sub(1) / 2) as f64;
    let mut joint: FxHashMap<(usize, usize), usize> = FxHashMap::default();
    let mut ra: FxHashMap<usize, usize> = FxHashMap::default();
    let mut rb: FxHashMap<usize, usize> = FxHashMap::default();
    for (&x, &y) in a.iter().zip(b) {
        *joint.entry((x, y)).or_default() += 1;
        *ra.entry(x).or_default() += 1;
        *rb.entry(y).or_default() += 1;
    }
    let index: f64 = joint.values().map(|&n| choose2(n)).sum();
    let (sa, sb): (f64, f64) = (
        ra.values().map(|&n| choose2(n)).sum(),
        rb.values().map(|&n| choose2(n)).sum(),
    );
    let expected = sa * sb / choose2(a.len());
    (index - expected) / (0.5 * (sa + sb) - expected)
}

/// High-water resident set of this process, from `/proc/self/status` (Linux).
fn peak_rss_gib() -> f64 {
    fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
        })
        .map_or(f64::NAN, |kb| kb / 1_048_576.0)
}

fn main() -> Result<(), Box<dyn Error>> {
    // Paths
    let args: Vec<String> = env::args().collect();
    let (zhou, reference) = (Path::new(&args[1]), Path::new(&args[2]));

    // Load: counts (CSC from R) to cell-major CSR, metadata, harmony embedding
    let mut bytes = Vec::new();
    fs::File::open(zhou.join("counts.bin"))?.read_to_end(&mut bytes)?;
    let header: Vec<usize> = bytes[..24]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| i64::from_le_bytes(*b) as usize)
        .collect();
    let (n_genes, n_cells, nnz) = (header[0], header[1], header[2]);
    let at = 24;
    let col_ptr: Vec<usize> = bytes[at..at + 8 * (n_cells + 1)]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| i64::from_le_bytes(*b) as usize)
        .collect();
    let at = at + 8 * (n_cells + 1);
    let row: Vec<u32> = bytes[at..at + 4 * nnz]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    let value: Vec<u32> = bytes[at + 4 * nnz..at + 8 * nnz]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    // R's dgCMatrix is genes x cells in CSC, i.e. the cells are the runs: already cell-major.
    let counts = InMemoryCounts::new(
        &value,
        &row,
        col_ptr,
        true,
        (n_cells, n_genes),
        NormLayer::Derived {
            target_size: TARGET_SIZE as f32,
        },
        None,
    )?;
    let reader = counts.cells();

    let genes: Vec<String> = fs::read_to_string(zhou.join("genes.txt"))?
        .lines()
        .map(str::to_owned)
        .collect();
    let cells_tsv = fs::read_to_string(zhou.join("cells.tsv"))?;
    let (mut cell_ids, mut cell_type, mut sample) = (Vec::new(), Vec::new(), Vec::new());
    for line in cells_tsv.lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        cell_ids.push(f[0].to_owned());
        cell_type.push(f[1].to_owned());
        sample.push(f[2].to_owned());
    }
    let dim: Vec<usize> = fs::read_to_string(zhou.join("harmony.dim"))?
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    let harmony = read_matrix(&zhou.join("harmony.f64"), &zhou.join("harmony.dim"))?;
    assert_eq!((harmony.nrows(), harmony.ncols()), (n_cells, dim[1]));
    let embedding = Mat::from_fn(n_cells, dim[1], |i, j| harmony[(i, j)] as f32);
    println!(
        "{n_genes} genes x {n_cells} cells, {nnz} non-zero, harmony {} dims",
        dim[1]
    );

    // Analysis 1: gene selection over all cells, as the tutorial's SetupForWGCNA (no group.by)
    let all_cells = vec![0usize; n_cells];
    let t = Instant::now();
    let gene_index: FxHashMap<&str, usize> = genes
        .iter()
        .enumerate()
        .map(|(i, g)| (g.as_str(), i))
        .collect();
    let selected = match args.get(3) {
        Some(list) => fs::read_to_string(list)?
            .lines()
            .map(|g| gene_index[g])
            .collect(),
        None => select_genes_by_fraction(&reader, &all_cells, FRACTION)?,
    };
    let min_cells: usize = args.get(4).map_or(Ok(100), |v| v.parse())?;
    let r_selected: Vec<String> = fs::read_to_string(reference.join("genes_selected.txt"))?
        .lines()
        .map(str::to_owned)
        .collect();
    let rust_names: Vec<&str> = selected.iter().map(|&g| genes[g].as_str()).collect();
    println!(
        "gene selection: {} genes in {:.1}s, R {}",
        selected.len(),
        t.elapsed().as_secs_f64(),
        r_selected.len()
    );
    assert_eq!(
        rust_names,
        r_selected.iter().map(String::as_str).collect::<Vec<_>>(),
        "selected genes differ from R"
    );

    // Analysis 2 (controlled): R's INH metacell windows through the Rust normalisation
    let by_id: FxHashMap<&str, usize> = cell_ids
        .iter()
        .enumerate()
        .map(|(i, c)| (c.as_str(), i))
        .collect();
    let mut windows = Vec::new();
    for line in fs::read_to_string(reference.join("metacells.tsv"))?
        .lines()
        .skip(1)
    {
        let f: Vec<&str> = line.split('\t').collect();
        if f[1] == NETWORK {
            windows.push(f[3].split(',').map(|c| by_id[c]).collect::<Vec<usize>>());
        }
    }
    let t = Instant::now();
    let dat = normalised_metacell_expression(&reader, &windows, &selected, TARGET_SIZE)?;
    let r_dat = read_matrix(
        &reference.join("datexpr.f64"),
        &reference.join("datexpr.f64.dim"),
    )?;
    assert_eq!((dat.nrows(), dat.ncols()), (r_dat.nrows(), r_dat.ncols()));
    println!(
        "datExpr from R windows: {} x {} in {:.1}s, max |Rust - R| = {:.3e}",
        dat.nrows(),
        dat.ncols(),
        t.elapsed().as_secs_f64(),
        max_abs_diff(dat.as_ref(), r_dat.as_ref())
    );

    // Analysis 3 (controlled): soft-power table and automatic power from R's datExpr
    let powers: Vec<u32> = (1..=10).chain((12..=30).step_by(2)).collect();
    let t = Instant::now();
    let fits = test_soft_powers(
        r_dat.as_ref(),
        &powers,
        NetworkType::Signed,
        CorrelationMethod::Bicor,
    )?;
    println!(
        "soft powers on R datExpr: {:.1}s",
        t.elapsed().as_secs_f64()
    );
    let r_table = fs::read_to_string(reference.join("power_table.tsv"))?;
    let mut worst = [0.0f64; 3];
    for (fit, line) in fits.iter().zip(r_table.lines().skip(1)) {
        let f: Vec<f64> = line.split('\t').map(str::parse).collect::<Result<_, _>>()?;
        assert_eq!(fit.power as f64, f[0]);
        worst[0] = worst[0].max((fit.scale_free_fit_r_squared - f[1]).abs());
        worst[1] = worst[1].max((fit.slope - f[2]).abs());
        worst[2] = worst[2].max((fit.mean_connectivity - f[4]).abs() / f[4].max(1e-12));
    }
    println!(
        "power table vs R: max |dR2| {:.2e}, max |dslope| {:.2e}, max rel d mean.k {:.2e}",
        worst[0], worst[1], worst[2]
    );
    let power = select_power(&fits, 3, 0.8)?;
    println!(
        "selected power {power} (R chose {})",
        r_params_power(reference)?
    );

    // Analysis 3b (controlled): construct_network on R's datExpr against hdWGCNA's network modules
    let t = Instant::now();
    let net = construct_network(r_dat.as_ref(), &HdWgcnaParams::default())?;
    let r_modules: Vec<String> = fs::read_to_string(reference.join("modules_network.tsv"))?
        .lines()
        .skip(1)
        .map(|l| l.split('\t').nth(1).unwrap().to_owned())
        .collect();
    assert_eq!(r_modules.len(), net.module_labels.len());
    let mut names: Vec<&str> = r_modules.iter().map(String::as_str).collect();
    names.sort();
    names.dedup();
    let r_ids: Vec<usize> = r_modules
        .iter()
        .map(|m| names.iter().position(|n| n == m).unwrap())
        .collect();
    println!(
        "construct_network on R datExpr: power {}, {} modules (R {}), ARI vs R {:.4}, {:.1}s",
        net.selected_power,
        n_modules(&net.module_labels),
        names.iter().filter(|n| **n != "grey").count(),
        adjusted_rand_index(&net.module_labels, &r_ids),
        t.elapsed().as_secs_f64()
    );
    println!("peak RSS so far: {:.2} GiB", peak_rss_gib());

    // Analysis 4 (end to end): Rust metacells from the harmony embedding
    let group_names: Vec<String> = cell_type
        .iter()
        .zip(&sample)
        .map(|(c, s)| format!("{c}#{s}"))
        .collect();
    let mut levels: Vec<&String> = group_names.iter().collect();
    levels.sort();
    levels.dedup();
    let group_id: Vec<usize> = group_names
        .iter()
        .map(|g| levels.iter().position(|l| *l == g).unwrap())
        .collect();
    for seed in 1..=6usize {
        let params = MetacellParams {
            k: 25,
            max_shared: 10,
            min_cells,
            target_metacells: 1000,
            max_iter: 5000,
            seed,
        };
        let t = Instant::now();
        let mc = build_metacells(embedding.as_ref(), &group_id, &params)?;
        let inh: Vec<Vec<usize>> = mc
            .windows
            .iter()
            .zip(&mc.group)
            .filter(|(_, g)| levels[**g].starts_with(&format!("{NETWORK}#")))
            .map(|(w, _)| w.clone())
            .collect();
        println!(
            "seed {seed}: {} metacells, {} INH ({:.1}s), max shared {}",
            mc.windows.len(),
            inh.len(),
            t.elapsed().as_secs_f64(),
            max_pairwise_overlap(&inh)
        );
        let dat = normalised_metacell_expression(&reader, &inh, &selected, TARGET_SIZE)?;
        let fits = test_soft_powers(
            dat.as_ref(),
            &powers,
            NetworkType::Signed,
            CorrelationMethod::Bicor,
        )?;
        let p = select_power(&fits, 3, 0.8)?;
        let r2 = |power: u32| {
            fits.iter()
                .find(|f| f.power == power)
                .unwrap()
                .scale_free_fit_r_squared
        };
        println!(
            "seed {seed}: selected power {p}, n_inh {}, R2 at 7 {:.3}, at 8 {:.3}",
            inh.len(),
            r2(7),
            r2(8)
        );
        // Stochastic end to end: Rust metacells -> Rust network, against R's own network.
        let net = construct_network(dat.as_ref(), &HdWgcnaParams::default())?;
        println!(
            "seed {seed}: construct_network power {}, {} modules, ARI vs R seed-1 network {:.4}",
            net.selected_power,
            n_modules(&net.module_labels),
            adjusted_rand_index(&net.module_labels, &r_ids)
        );
    }
    println!("peak RSS: {:.2} GiB", peak_rss_gib());
    Ok(())
}
