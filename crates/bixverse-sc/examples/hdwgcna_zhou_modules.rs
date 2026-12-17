//! hdWGCNA Phase 2B on a validation subset: single-cell eigengenes, kME, reassignment, hubs and
//! module names, against the hdWGCNA 0.4.13 run of `dev/hdwgcna_phase2_reference.R`.
//!
//! ```text
//! Rscript dev/hdwgcna_phase2b_exact.R <subset_dir>/subset.rds <ref_dir>/seed1
//! cargo run --release -p bixverse-sc --example hdwgcna_zhou_modules -- <subset_dir> <ref_dir>/seed1
//! ```
//!
//! Two controlled comparisons, so any difference is the stage under test:
//!
//! * eigengenes: the Rust ones against R's irlba ones (`mes.f64`) and against an exact `svd()`
//!   (`mes_exact.f64`), independently;
//! * Harmony: when the reference holds the dumps of `dev/hdwgcna_phase2_reference.R` (`me_pca/`,
//!   `hme_pca/`, `hme_rep/`), the corrected eigengenes against R's `hmes.f64` (end to end), `harmony_v2`
//!   on R's own PC embeddings (Harmony alone), R's seed-to-seed spread as the noise floor, and the
//!   batch mixing before and after (design `dev/hdwgcna/harmony-design.md`, sections 6.2 and 6.3);
//! * kME, reassignment, hubs and names: R's Harmony eigengenes (`hmes.f64`) go in, so Harmony is
//!   not under test. kME is compared to R's table, then reassignment and hubs are run on both the
//!   Rust and R's kME.

use std::{env, error::Error, fs, io::Read, path::Path, time::Instant};

use bixverse_methods::methods::module_programmes::*;
use bixverse_sc::mc_generation::hdwgcna_modules::*;
use bixverse_sc::sc_batch_correction::harmony_v2::{HarmonyParamsV2, harmony_v2};
use bixverse_sc_data::store::{in_memory::*, reader::SingleCellReading};
use faer::Mat;
use rustc_hash::FxHashMap;

/// Group the kME is computed over (`group_name` of `ModuleConnectivity`).
const GROUP: &str = "INH";
/// `scale.factor` of `NormalizeData`.
const TARGET_SIZE: f64 = 1e4;
/// `scale.max` of `ScaleData`.
const SCALE_MAX: f64 = 10.0;
/// `n_hubs` of `GetHubGenes`.
const N_HUBS: usize = 10;

/// Read a row-major `f64` matrix and its `.dim` file.
fn read_matrix(path: &Path) -> Result<Mat<f64>, Box<dyn Error>> {
    let dim = fs::read_to_string(format!("{}.dim", path.display()))?;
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

/// Header and rows of a tab-separated file.
/// Header and rows of a tab-separated file.
type Table = (Vec<String>, Vec<Vec<String>>);

fn read_tsv(path: &Path) -> Result<Table, Box<dyn Error>> {
    let text = fs::read_to_string(path)?;
    let mut lines = text
        .lines()
        .map(|l| l.split('\t').map(str::to_owned).collect::<Vec<_>>());
    let header = lines.next().ok_or("empty table")?;
    Ok((header, lines.collect()))
}

/// Lines of a text file.
fn read_lines(path: &Path) -> Result<Vec<String>, Box<dyn Error>> {
    Ok(fs::read_to_string(path)?
        .lines()
        .map(str::to_owned)
        .collect())
}

/// Largest absolute entry of a matrix.
fn max_abs(m: &Mat<f64>) -> f64 {
    (0..m.nrows())
        .flat_map(|i| (0..m.ncols()).map(move |j| (i, j)))
        .map(|(i, j)| m[(i, j)].abs())
        .fold(0.0, f64::max)
}

/// High-water resident set of this process in GiB (Linux `/proc/self/status`).
fn peak_rss_gib() -> f64 {
    fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM"))
                .map(str::to_owned)
        })
        .and_then(|l| {
            l.split_whitespace()
                .nth(1)
                .and_then(|kb| kb.parse::<f64>().ok())
        })
        .map_or(f64::NAN, |kb| kb / 1024.0 / 1024.0)
}

/// Pearson correlation of two equally long slices.
fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let cov: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
    let va: f64 = a.iter().map(|x| (x - ma).powi(2)).sum();
    let vb: f64 = b.iter().map(|y| (y - mb).powi(2)).sum();
    cov / (va * vb).sqrt()
}

fn column(m: &Mat<f64>, j: usize) -> Vec<f64> {
    (0..m.nrows()).map(|i| m[(i, j)]).collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Share of the variance of `x` that `groups` explain after removing the mean of every `strata`
/// level (batch mixing within cell type, so composition differences do not count).
fn eta2_within(x: &[f64], groups: &[usize], strata: &[usize]) -> f64 {
    let n_strata = strata.iter().max().unwrap() + 1;
    let n_groups = groups.iter().max().unwrap() + 1;
    let (mut sum, mut cnt) = (vec![0.0; n_strata], vec![0.0; n_strata]);
    for (v, &s) in x.iter().zip(strata) {
        sum[s] += v;
        cnt[s] += 1.0;
    }
    let resid: Vec<f64> = x
        .iter()
        .zip(strata)
        .map(|(v, &s)| v - sum[s] / cnt[s])
        .collect();
    let total: f64 = resid.iter().map(|v| v * v).sum();
    let (mut gsum, mut gcnt) = (
        vec![0.0; n_groups * n_strata],
        vec![0.0; n_groups * n_strata],
    );
    for ((v, &g), &s) in resid.iter().zip(groups).zip(strata) {
        gsum[g * n_strata + s] += v;
        gcnt[g * n_strata + s] += 1.0;
    }
    let between: f64 = (0..gsum.len())
        .filter(|&k| gcnt[k] > 0.0)
        .map(|k| gsum[k] * gsum[k] / gcnt[k])
        .sum();
    between / total
}

/// Index of every distinct string, in order of first appearance.
fn levels(values: &[String]) -> Vec<usize> {
    let mut seen: Vec<&String> = Vec::new();
    values
        .iter()
        .map(|v| match seen.iter().position(|s| *s == v) {
            Some(i) => i,
            None => {
                seen.push(v);
                seen.len() - 1
            }
        })
        .collect()
}

/// Harmony against R and batch mixing, `harmony-design.md` sections 6.2 and 6.3.
#[allow(clippy::too_many_arguments)]
fn harmony_report(
    reader: &impl SingleCellReading,
    gene_sets: &[Vec<usize>],
    programmes: &[&str],
    reference: &Path,
    batch: &[usize],
    cell_type: &[usize],
    me: &Mat<f64>,
) -> Result<Mat<f64>, Box<dyn Error>> {
    let n_cells = me.nrows();
    let labels = [batch.to_vec()];
    let clock = Instant::now();
    let run = |labels: &[Vec<usize>], seed: usize| {
        single_cell_module_eigengenes(
            reader,
            gene_sets,
            TARGET_SIZE,
            SCALE_MAX,
            None,
            Some(&BatchCorrection {
                labels,
                params: None,
                seed,
            }),
        )
    };
    let result = run(&labels, 1)?;
    let again = run(&labels, 2)?;
    println!("harmony eigengenes (two seeds): {:.2?}", clock.elapsed());
    let corrected = result.corrected.as_ref().expect("batches given");
    let corrected2 = again.corrected.as_ref().expect("batches given");
    let hmes = read_matrix(&reference.join("hmes.f64"))?;
    let hme_cols = read_lines(&reference.join("hme_cols.txt"))?;
    println!(
        "{:<12} {:>4} {:>10} {:>10} {:>10} {:>10} | {:>9} {:>9} {:>9} | {:>8} {:>8} {:>8} {:>8}",
        "module",
        "dims",
        "r(Rust,R)",
        "r(R,R')",
        "r(in)",
        "r(Rs,Rs')",
        "eta2 raw",
        "eta2 corr",
        "eta2 R",
        "ct raw",
        "ct corr",
        "r~raw",
        "skipped"
    );
    let k = ((n_cells as f64 / 30.0).round() as usize).clamp(1, 100);
    let (mut gate_r, mut gate_floor, mut agreement, mut gate_eta) = (true, true, Vec::new(), true);
    let (mut before, mut after, mut keep_ok, mut all_lower) = (Vec::new(), Vec::new(), true, true);
    for (p, name) in programmes.iter().enumerate() {
        let skipped = result.not_corrected.contains(&p);
        let Some(h) = hme_cols.iter().position(|m| m == name) else {
            continue;
        };
        let r_corr = column(&hmes, h);
        let rust = column(corrected, p);
        let rust2 = column(corrected2, p);
        let pc = |dir: &str, file: String| read_matrix(&reference.join(dir).join(file));
        let (r_floor, r_in, dims) = if skipped {
            (f64::NAN, f64::NAN, 0)
        } else {
            let pcs = pc("me_pca", format!("{name}.f64"))?;
            let rep1 = pc("hme_rep", format!("{name}_s11.f64"))?;
            let rep2 = pc("hme_rep", format!("{name}_s12.f64"))?;
            let input = Mat::<f32>::from_fn(pcs.nrows(), pcs.ncols(), |i, j| pcs[(i, j)] as f32);
            let params = HarmonyParamsV2 {
                k,
                ..HarmonyParamsV2::default()
            };
            let out = harmony_v2(input.as_ref(), &labels, &params, 1, 0)?;
            let rust_in: Vec<f64> = (0..out.nrows()).map(|i| f64::from(out[(i, 0)])).collect();
            (
                pearson(&column(&rep1, 0), &column(&rep2, 0)).abs(),
                pearson(&rust_in, &column(&pc("hme_pca", format!("{name}.f64"))?, 0)).abs(),
                pcs.ncols(),
            )
        };
        let r_end = pearson(&rust, &r_corr).abs();
        let eta_raw = eta2_within(&column(me, p), batch, cell_type);
        let eta_corr = eta2_within(&rust, batch, cell_type);
        let ct = |x: &[f64]| {
            let g: Vec<f64> = x.to_vec();
            eta2_within(&g, cell_type, &vec![0; g.len()])
        };
        let (ct_raw, ct_corr) = (ct(&column(me, p)), ct(&rust));
        println!(
            "{:<12} {:>4} {:>10.4} {:>10.4} {:>10.4} {:>10.4} | {:>9.4} {:>9.4} {:>9.4} | {:>8.4} {:>8.4} {:>8.4} {:>8}",
            name,
            dims,
            r_end,
            r_floor,
            r_in,
            pearson(&rust, &rust2).abs(),
            eta_raw,
            eta_corr,
            eta2_within(&r_corr, batch, cell_type),
            ct_raw,
            ct_corr,
            pearson(&rust, &column(me, p)).abs(),
            skipped
        );
        if !skipped {
            gate_r &= r_end >= 0.95;
            gate_floor &= r_end >= r_floor - 0.02;
            agreement.push(r_end);
            before.push(eta_raw);
            after.push(eta_corr);
            gate_eta &= (eta_corr - eta2_within(&r_corr, batch, cell_type)).abs() <= 0.02;
            keep_ok &= ct_corr >= 0.9 * ct_raw;
            if eta_raw > 0.02 {
                all_lower &= eta_corr < eta_raw;
            }
        }
    }
    println!(
        "gate agreement: r(Rust,R) >= 0.95 for every module: {gate_r}; r(Rust,R) >= r(R,R') - 0.02: {gate_floor} (median r {:.4})",
        median(agreement)
    );
    println!(
        "gate mixing: corrected eta2 below raw wherever raw > 0.02: {all_lower}; median {:.4} -> {:.4}; corrected eta2 within 0.02 of R's for every module: {gate_eta}; cell type kept at 0.9: {keep_ok}",
        median(before.clone()),
        median(after)
    );

    // Negative control: permuted `Sample` within each cell type must leave the eigengene as it was.
    let mut permuted = batch.to_vec();
    let mut state = 12345u64;
    for t in 0..=*cell_type.iter().max().unwrap() {
        let idx: Vec<usize> = (0..n_cells).filter(|&c| cell_type[c] == t).collect();
        let mut vals: Vec<usize> = idx.iter().map(|&c| batch[c]).collect();
        for i in (1..vals.len()).rev() {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            vals.swap(i, (state >> 33) as usize % (i + 1));
        }
        for (&c, v) in idx.iter().zip(vals) {
            permuted[c] = v;
        }
    }
    let control = run(&[permuted], 1)?;
    let control = control.corrected.as_ref().expect("batches given");
    let worst = (0..programmes.len())
        .filter(|p| !result.not_corrected.contains(p))
        .map(|p| pearson(&column(control, p), &column(me, p)).abs())
        .fold(f64::INFINITY, f64::min);
    println!(
        "negative control (Sample permuted within cell type): worst |r| to the uncorrected eigengene {worst:.4} (gate >= 0.95: {})",
        worst >= 0.95
    );
    Ok(result.corrected.expect("batches given"))
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().collect();
    let (subset, reference) = (Path::new(&args[1]), Path::new(&args[2]));

    // Load: counts (R's dgCMatrix, genes x cells CSC, so the cells are the runs), genes, cells.
    let mut bytes = Vec::new();
    fs::File::open(subset.join("counts.bin"))?.read_to_end(&mut bytes)?;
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
    let gene_index: FxHashMap<String, usize> = read_lines(&subset.join("genes.txt"))?
        .into_iter()
        .enumerate()
        .map(|(i, g)| (g, i))
        .collect();
    let (_, cell_rows) = read_tsv(&subset.join("cells.tsv"))?;
    let group_cells: Vec<usize> = (0..cell_rows.len())
        .filter(|&c| cell_rows[c][1] == GROUP)
        .collect();
    assert_eq!(
        read_lines(&reference.join("me_cells.txt"))?.len(),
        n_cells,
        "cells of the reference"
    );

    // Programmes: grey first (the convention of `module_programmes`), then R's eigengene column order.
    let me_cols = read_lines(&reference.join("me_cols.txt"))?;
    let programmes: Vec<&str> = std::iter::once("grey")
        .chain(me_cols.iter().map(String::as_str).filter(|&m| m != "grey"))
        .collect();
    let programme_of = |name: &str| {
        programmes
            .iter()
            .position(|&p| p == name)
            .expect("known module")
    };
    let r_column = |name: &str| {
        me_cols
            .iter()
            .position(|m| m == name)
            .expect("known module")
    };
    let (_, network) = read_tsv(&reference.join("modules_network.tsv"))?;
    let net_genes: Vec<usize> = network.iter().map(|r| gene_index[&r[0]]).collect();
    let labels: Vec<usize> = network.iter().map(|r| programme_of(&r[1])).collect();
    // `module_gene_sets` indexes the network gene axis; the store wants its own.
    let gene_sets: Vec<Vec<usize>> = module_gene_sets(&labels, programmes.len())?
        .into_iter()
        .map(|set| set.into_iter().map(|g| net_genes[g]).collect())
        .collect();
    println!(
        "{} cells, {} network genes, programmes {:?}, sizes {:?}",
        n_cells,
        net_genes.len(),
        programmes,
        gene_sets.iter().map(Vec::len).collect::<Vec<_>>()
    );

    // Eigengenes against R's irlba and R's exact svd, independently.
    let clock = Instant::now();
    let me =
        single_cell_module_eigengenes(&reader, &gene_sets, TARGET_SIZE, SCALE_MAX, None, None)?
            .uncorrected;
    println!("eigengenes: {:.2?}", clock.elapsed());
    for (label, file) in [
        ("irlba (mes.f64)", "mes.f64"),
        ("exact svd (mes_exact.f64)", "mes_exact.f64"),
    ] {
        let r = read_matrix(&reference.join(file))?;
        let rel: Vec<String> = programmes
            .iter()
            .enumerate()
            .map(|(p, name)| {
                let c = r_column(name);
                let gap = (0..n_cells)
                    .map(|i| (me[(i, p)] - r[(i, c)]).abs())
                    .fold(0.0, f64::max);
                let scale = (0..n_cells).map(|i| r[(i, c)].abs()).fold(0.0, f64::max);
                format!("{name} {:.1e}", gap / scale)
            })
            .collect();
        println!("  relative gap to {label}: {}", rel.join(", "));
    }

    let rust_hme = if reference.join("me_pca").exists() {
        let batch = levels(&read_lines(&reference.join("me_pca_batch.txt"))?);
        let cell_type = levels(&cell_rows.iter().map(|r| r[1].clone()).collect::<Vec<_>>());
        harmony_report(
            &reader,
            &gene_sets,
            &programmes,
            reference,
            &batch,
            &cell_type,
            &me,
        )?
        .into()
    } else {
        None
    };

    // kME over the group's cells, with R's Harmony eigengenes in.
    // The Harmony columns carry their own order (`hme_cols.txt`), which can differ from the plain one.
    let hmes = read_matrix(&reference.join("hmes.f64"))?;
    let hme_cols = read_lines(&reference.join("hme_cols.txt"))?;
    let hme_column = |name: &str| {
        hme_cols
            .iter()
            .position(|m| m == name)
            .expect("known module")
    };
    let r_group_me = Mat::from_fn(group_cells.len(), programmes.len(), |i, p| {
        hmes[(group_cells[i], hme_column(programmes[p]))]
    });
    let mut sources = vec![("R's Harmony eigengenes".to_owned(), r_group_me)];
    if let Some(h) = &rust_hme {
        sources.push((
            "Rust Harmony eigengenes".to_owned(),
            Mat::from_fn(group_cells.len(), programmes.len(), |i, p| {
                h[(group_cells[i], p)]
            }),
        ));
    }
    // R's two direct Harmony runs per module (seeds 11 and 12, `hme_rep/`), PC1 signed to the
    // uncorrected eigengene; modules R does not correct keep that eigengene.
    if reference.join("hme_rep").exists() {
        for seed in [11, 12] {
            let mut rep = Mat::from_fn(me.nrows(), programmes.len(), |c, p| me[(c, p)]);
            for (p, name) in programmes.iter().enumerate() {
                let file = reference
                    .join("hme_rep")
                    .join(format!("{name}_s{seed}.f64"));
                if !file.exists() {
                    continue;
                }
                let pcs = read_matrix(&file)?;
                let sign = pearson(&column(&pcs, 0), &column(&me, p)).signum();
                for c in 0..rep.nrows() {
                    rep[(c, p)] = sign * pcs[(c, 0)];
                }
            }
            sources.push((
                format!("R Harmony replicate, seed {seed}"),
                Mat::from_fn(group_cells.len(), programmes.len(), |i, p| {
                    rep[(group_cells[i], p)]
                }),
            ));
        }
    }
    // per source: its label, kME and hubs as (gene, module name)
    type Source = (String, Mat<f64>, Vec<(String, String)>);
    let mut results: Vec<Source> = Vec::new();
    for (source, group_me) in sources {
        println!("kME, reassignment and hubs with {source}:");
        let clock = Instant::now();
        let kme = kme_from_store(
            &reader,
            &group_cells,
            group_me.as_ref(),
            &net_genes,
            TARGET_SIZE,
        )?;
        println!(
            "kME over {} {GROUP} cells: {:.2?}",
            group_cells.len(),
            clock.elapsed()
        );
        let (header, table) = read_tsv(&reference.join("modules_kme_reassigned.tsv"))?;
        assert!(
            table.iter().zip(&network).all(|(a, b)| a[0] == b[0]),
            "gene order of the kME table"
        );
        let kme_r = Mat::from_fn(table.len(), programmes.len(), |g, p| {
            let col = header
                .iter()
                .position(|h| *h == format!("kME_{}", programmes[p]))
                .expect("kME column");
            table[g][col].parse::<f64>().expect("number")
        });
        let kme_gap = (0..kme.nrows())
            .flat_map(|g| (0..kme.ncols()).map(move |p| (g, p)))
            .map(|(g, p)| (kme[(g, p)] - kme_r[(g, p)]).abs())
            .fold(0.0, f64::max);
        println!(
            "  kME max abs gap to R: {kme_gap:.1e} (max |kME| {:.2})",
            max_abs(&kme_r)
        );

        // Reassignment, on the Rust kME and on R's own.
        let expected: Vec<usize> = table.iter().map(|r| programme_of(&r[1])).collect();
        for (label, k) in [("R kME", &kme_r), ("Rust kME", &kme)] {
            let after = reassign_modules(&labels, k.as_ref())?;
            let moved = (0..labels.len()).filter(|&g| after[g] != labels[g]).count();
            let wrong = (0..labels.len())
                .filter(|&g| after[g] != expected[g])
                .count();
            println!("  reassignment on {label}: {moved} genes moved, {wrong} differ from R");
        }

        // Hubs and names.
        let after = reassign_modules(&labels, kme.as_ref())?;
        let levels_network = read_lines(&reference.join("module_levels_network.txt"))?;
        let levels_final = read_lines(&reference.join("module_levels_final.txt"))?;
        let renamed = reset_module_names(
            &levels_network
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            "INH-M",
        );
        println!("  names match R: {}", renamed == levels_final);
        let final_name = |p: usize| {
            let at = levels_network
                .iter()
                .position(|l| l == programmes[p])
                .expect("level");
            renamed[at].clone()
        };
        let hubs = hub_genes(&after, kme.as_ref(), N_HUBS)?;
        let (_, hubs_r) = read_tsv(&reference.join("hubs.tsv"))?;
        let rust_hubs: Vec<(String, String)> = hubs
            .iter()
            .map(|&(g, p, _)| (network[g][0].clone(), final_name(p)))
            .collect();
        let r_hubs: Vec<(String, String)> = hubs_r
            .iter()
            .map(|r| (r[0].clone(), r[1].clone()))
            .collect();
        // R lists modules in level order, Rust in programme order; within a module both go by kME.
        let mut sorted = (rust_hubs.clone(), r_hubs.clone());
        sorted.0.sort_by(|a, b| a.1.cmp(&b.1));
        sorted.1.sort_by(|a, b| a.1.cmp(&b.1));
        let value_gap = hubs
            .iter()
            .map(|&(g, p, k)| {
                let key = (network[g][0].clone(), final_name(p));
                let at = r_hubs.iter().position(|h| *h == key);
                at.map_or(f64::INFINITY, |i| {
                    (k - hubs_r[i][2].parse::<f64>().expect("number")).abs()
                })
            })
            .fold(0.0, f64::max);
        println!(
            "  hubs: {} Rust, {} R, {} shared, same genes and order within modules {}, max kME gap {value_gap:.1e}",
            rust_hubs.len(),
            r_hubs.len(),
            rust_hubs.iter().filter(|h| r_hubs.contains(h)).count(),
            sorted.0 == sorted.1
        );
        results.push((source, kme, rust_hubs));
    }
    // Baseline: how far two R runs of the same correction sit from each other.
    let find = |label: &str| results.iter().find(|r| r.0.contains(label));
    if let (Some(a), Some(b)) = (find("seed 11"), find("seed 12")) {
        let gap = |x: &Mat<f64>, y: &Mat<f64>| {
            let all: Vec<f64> = (0..x.nrows())
                .flat_map(|g| (0..x.ncols()).map(move |p| (g, p)))
                .map(|(g, p)| (x[(g, p)] - y[(g, p)]).abs())
                .collect();
            (
                all.iter().copied().fold(0.0, f64::max),
                all.iter().sum::<f64>() / all.len() as f64,
            )
        };
        let shared = |x: &[(String, String)], y: &[(String, String)]| {
            x.iter().filter(|h| y.contains(h)).count()
        };
        let (max_rr, mean_rr) = gap(&a.1, &b.1);
        println!(
            "baseline, R replicate to replicate: kME max gap {max_rr:.1e}, mean gap {mean_rr:.1e}; hubs {} of {} shared",
            shared(&a.2, &b.2),
            a.2.len()
        );
        for r in results.iter().filter(|r| !r.0.contains("replicate")) {
            let (max_a, mean_a) = gap(&r.1, &a.1);
            let (max_b, mean_b) = gap(&r.1, &b.1);
            println!(
                "  {} to replicates: kME max gap {max_a:.1e} and {max_b:.1e}, mean gap {mean_a:.1e} and {mean_b:.1e}; hubs shared {} and {}",
                r.0,
                shared(&r.2, &a.2),
                shared(&r.2, &b.2)
            );
        }
    }
    println!("peak RSS {:.2} GiB (VmHWM)", peak_rss_gib());
    Ok(())
}
