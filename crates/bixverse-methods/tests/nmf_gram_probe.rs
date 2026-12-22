//! Timings for the parallel-Gram threshold (`GRAM_PAR_MIN_OPS`) of `nmf_hals`.
//! Prints one `GP` line per cell and asserts nothing.
//!
//! The threshold is a constant, so each arm is a build: stock (50 000 000),
//! `usize::MAX` (every Gram sequential) and `0` (every Gram parallel). Run the
//! same cells on each build and set `GP_ARM` so the lines say which one it was.
//!
//! * `GP_WHICH`: comma separated, from `micro`, `kang` and `pbmc3k` (all three
//!   by default).
//! * `micro`: `gram_wt_w` and `gram_h_ht` alone on a (long side x k) grid, at
//!   pools of 8 and 16 threads. Needs no data.
//! * `kang` / `pbmc3k`: one `nmf_hals` fit of fixed length (40 iterations,
//!   `tol = 0`) per cell on the real counts, with 2000 HVGs and with every gene
//!   detected in at least 3 cells. `GP_KANG_DIR` holds the GSE96583 batch 2
//!   files (genes, barcodes, tsne table, the two mtx), `GP_PBMC3K_DIR` the
//!   unpacked 10x `hg19` directory (`matrix.mtx`, `genes.tsv`, `barcodes.tsv`).
//!
//! The summed dimension of a Gram is `m` (cells) for `W^T W` and `n` (genes)
//! for `H H^T`, so the product the threshold sees is `m * k^2` and `n * k^2`.
#![cfg(feature = "large_scale_diagnostics")]

use std::collections::HashMap;
use std::error::Error;
use std::hash::Hasher;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

use bixverse_methods::methods::nmf_hals::nmf_preprocessing::{
    NmfPreprocessing, nmf_process_sparse,
};
use bixverse_methods::methods::nmf_hals::sparse::SparseInput;
use bixverse_methods::methods::nmf_hals::{HalsOpts, NmfInit, gram_h_ht, gram_wt_w, nmf_hals};
use bixverse_methods::prelude::*;
use faer::Mat;
use rayon::{ThreadPool, ThreadPoolBuilder};
use rustc_hash::FxHasher;

type BoxErr = Box<dyn Error>;

/// HVGs of the `hvg` tier.
const N_HVG: usize = 2000;
/// Iterations of every fit, with `tol = 0` so no arm can stop early.
const FIT_ITERS: usize = 40;

/// A rayon pool of `n` threads.
fn pool(n: usize) -> ThreadPool {
    ThreadPoolBuilder::new().num_threads(n).build().unwrap()
}

/// Median of the timings.
fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[s.len() / 2]
}

/// The machine load, printed with each cell so a busy run can be spotted.
/// Empty off Linux, where `/proc/loadavg` does not exist.
fn loadavg() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .unwrap_or_default()
        .trim()
        .to_string()
}

/// Uniform draws in [0, 1) from a fixed LCG.
fn lcg(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed;
    move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

/// Hash of the bits of the factors, to compare results between arms.
fn bits_hash<'a>(mats: impl IntoIterator<Item = &'a Mat<f32>>) -> u64 {
    let mut h = FxHasher::default();
    for m in mats {
        for j in 0..m.ncols() {
            for i in 0..m.nrows() {
                h.write_u32(m[(i, j)].to_bits());
            }
        }
    }
    h.finish()
}

////////////
// Micro  //
////////////

/// Gram products alone. `ops` is `long * k^2`, the quantity the threshold tests.
fn micro(arm: &str) {
    let mut r = lcg(7);
    for &k in &[12usize, 20, 40, 64] {
        for &ops in &[1e6, 3e6, 1e7, 2e7, 3.5e7, 5e7, 7e7, 1e8, 2e8, 5e8, 1e9] {
            let long = (ops / (k * k) as f64).round() as usize;
            let w = Mat::<f32>::from_fn(long, k, |_, _| r());
            let h = Mat::<f32>::from_fn(k, long, |_, _| r());
            let reps = if ops < 1e8 { 31 } else { 11 };
            for &t in &[8usize, 16] {
                let p = pool(t);
                let mut out = Mat::<f32>::zeros(k, k);
                for (kind, f) in [("w", 0), ("h", 1)] {
                    let mut run = || {
                        let t0 = Instant::now();
                        p.install(|| {
                            if f == 0 {
                                gram_wt_w(w.as_ref(), &mut out)
                            } else {
                                gram_h_ht(h.as_ref(), &mut out)
                            }
                        });
                        t0.elapsed().as_secs_f64() * 1e3
                    };
                    run();
                    let xs: Vec<f64> = (0..reps).map(|_| run()).collect();
                    let min = xs.iter().cloned().fold(f64::INFINITY, f64::min);
                    println!(
                        "GP micro arm={arm} kind={kind} k={k} long={long} ops={:.0} t={t} \
                         ms_median={:.4} ms_min={min:.4} reps={reps} load='{}'",
                        long as f64 * (k * k) as f64,
                        median(&xs),
                        loadavg()
                    );
                }
            }
        }
    }
}

//////////////
// Data I/O //
//////////////

/// Lines of a file, through `gzip -dc` when it ends in `.gz` (no gz dependency).
fn lines(path: &Path, mut f: impl FnMut(&str) -> Result<(), BoxErr>) -> Result<(), BoxErr> {
    let gz = path.extension().is_some_and(|e| e == "gz");
    let mut child = None;
    let mut reader: Box<dyn BufRead> = if gz {
        let mut c = Command::new("gzip")
            .arg("-dc")
            .arg(path)
            .stdout(Stdio::piped())
            .spawn()?;
        let out = c.stdout.take().unwrap();
        child = Some(c);
        Box::new(BufReader::with_capacity(1 << 20, out))
    } else {
        Box::new(BufReader::with_capacity(
            1 << 20,
            std::fs::File::open(path)?,
        ))
    };
    let mut line = String::new();
    while reader.read_line(&mut line)? > 0 {
        f(line.trim_end())?;
        line.clear();
    }
    if let Some(mut c) = child
        && !c.wait()?.success()
    {
        return Err(format!("gzip -dc failed on {}", path.display()).into());
    }
    Ok(())
}

/// One tab-separated column of a (possibly gzipped) text file.
fn column(path: &Path, col: usize) -> Result<Vec<String>, BoxErr> {
    let mut out = Vec::new();
    lines(path, |l| {
        out.push(l.split('\t').nth(col).ok_or("short line")?.to_owned());
        Ok(())
    })?;
    Ok(out)
}

/// Raw counts as COO triplets (gene, cell, count).
#[derive(Default)]
struct Counts {
    gene: Vec<u32>,
    cell: Vec<u32>,
    val: Vec<f32>,
}

/// A genes x cells MTX. `cell_map` sends a file column to a new cell index
/// (`u32::MAX` drops it).
fn read_mtx(path: &Path, n_genes: usize, cell_map: &[u32], out: &mut Counts) -> Result<(), BoxErr> {
    let mut header_seen = false;
    lines(path, |l| {
        if l.starts_with('%') {
            return Ok(());
        }
        let mut it = l.split_ascii_whitespace();
        let mut next = || it.next().ok_or("short MTX line");
        if !header_seen {
            header_seen = true;
            let (r, c): (usize, usize) = (next()?.parse()?, next()?.parse()?);
            assert_eq!(
                (r, c),
                (n_genes, cell_map.len()),
                "MTX shape vs genes/barcodes"
            );
            return Ok(());
        }
        let (g, c, x): (u32, usize, f32) = (next()?.parse()?, next()?.parse()?, next()?.parse()?);
        let new = cell_map[c - 1];
        if new != u32::MAX {
            out.gene.push(g - 1);
            out.cell.push(new);
            out.val.push(x);
        }
        Ok(())
    })
}

/// Seurat-v1 HVGs (TP10K over all genes, 20 equal-frequency mean bins), in
/// genome order. Same rule as the Kang NMF benchmark.
fn select_hvgs(counts: &Counts, n_cells: usize, n_genes: usize) -> Vec<usize> {
    let mut lib = vec![0f64; n_cells];
    for (&c, &x) in counts.cell.iter().zip(&counts.val) {
        lib[c as usize] += f64::from(x);
    }
    let (mut sum, mut sq) = (vec![0f64; n_genes], vec![0f64; n_genes]);
    for ((&g, &c), &x) in counts.gene.iter().zip(&counts.cell).zip(&counts.val) {
        let t = f64::from(x) / lib[c as usize] * 1e4;
        sum[g as usize] += t;
        sq[g as usize] += t * t;
    }
    let n = n_cells as f64;
    let stats: Vec<(usize, f64, f64)> = (0..n_genes)
        .filter(|&g| sum[g] > 0.0)
        .map(|g| {
            let mean = sum[g] / n;
            let var = (sq[g] - n * mean * mean) / (n - 1.0);
            (g, (mean + 1.0).ln(), (var / mean).ln())
        })
        .collect();
    let mut by_mean: Vec<usize> = (0..stats.len()).collect();
    by_mean.sort_by(|&a, &b| stats[a].1.total_cmp(&stats[b].1));
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); 20];
    for (rank, &i) in by_mean.iter().enumerate() {
        members[rank * 20 / stats.len()].push(i);
    }
    let mut scaled = vec![0f64; stats.len()];
    for idx in members.iter().filter(|m| m.len() > 1) {
        let mean = idx.iter().map(|&i| stats[i].2).sum::<f64>() / idx.len() as f64;
        let sd = (idx
            .iter()
            .map(|&i| (stats[i].2 - mean).powi(2))
            .sum::<f64>()
            / (idx.len() - 1) as f64)
            .sqrt();
        for &i in idx {
            scaled[i] = if sd > 0.0 {
                (stats[i].2 - mean) / sd
            } else {
                0.0
            };
        }
    }
    let mut order: Vec<usize> = (0..stats.len()).collect();
    order.sort_by(|&a, &b| scaled[b].total_cmp(&scaled[a]));
    let mut genes: Vec<usize> = order[..N_HVG].iter().map(|&i| stats[i].0).collect();
    genes.sort_unstable();
    genes
}

/// Genes detected in at least 3 cells, in genome order.
fn detected_genes(counts: &Counts, n_genes: usize) -> Vec<usize> {
    let mut n = vec![0u32; n_genes];
    for (&g, &x) in counts.gene.iter().zip(&counts.val) {
        n[g as usize] += u32::from(x > 0.0);
    }
    (0..n_genes).filter(|&g| n[g] >= 3).collect()
}

/// Cells x selected genes raw counts as CSC (columns are genes).
fn build_csc(
    counts: &Counts,
    genes: &[usize],
    n_cells: usize,
    n_genes: usize,
) -> CompressedSparseData2<f32> {
    let mut col_of = vec![u32::MAX; n_genes];
    for (c, &g) in genes.iter().enumerate() {
        col_of[g] = c as u32;
    }
    let mut indptr = vec![0u64; genes.len() + 1];
    for &g in &counts.gene {
        if col_of[g as usize] != u32::MAX {
            indptr[col_of[g as usize] as usize + 1] += 1;
        }
    }
    for c in 0..genes.len() {
        indptr[c + 1] += indptr[c];
    }
    let nnz = indptr[genes.len()] as usize;
    let (mut data, mut indices) = (vec![0f32; nnz], vec![0u32; nnz]);
    let mut fill = indptr.clone();
    for ((&g, &c), &x) in counts.gene.iter().zip(&counts.cell).zip(&counts.val) {
        let col = col_of[g as usize];
        if col != u32::MAX {
            let p = fill[col as usize] as usize;
            data[p] = x;
            indices[p] = c;
            fill[col as usize] += 1;
        }
    }
    for c in 0..genes.len() {
        let (a, b) = (indptr[c] as usize, indptr[c + 1] as usize);
        let mut pairs: Vec<(u32, f32)> = indices[a..b]
            .iter()
            .copied()
            .zip(data[a..b].iter().copied())
            .collect();
        pairs.sort_by_key(|p| p.0);
        for (o, (i, x)) in pairs.into_iter().enumerate() {
            indices[a + o] = i;
            data[a + o] = x;
        }
    }
    CompressedSparseData2::from_parts(
        data,
        indices,
        indptr,
        None,
        CompressedSparseFormat::Csc,
        (n_cells, genes.len()),
    )
}

/// Kang et al. (GSE96583) batch 2 singlets, ctrl cells then stim cells: 24 679
/// cells. Returns the counts, the number of cells and genes.
fn load_kang(dir: &Path) -> Result<(Counts, usize, usize), BoxErr> {
    let n_genes = column(&dir.join("GSE96583_batch2.genes.tsv.gz"), 1)?.len();
    let ctrl_bc = column(&dir.join("GSM2560248_barcodes.tsv.gz"), 0)?;
    let stim_bc = column(&dir.join("GSM2560249_barcodes.tsv.gz"), 0)?;
    let index_of = |bc: &[String]| -> HashMap<String, usize> {
        bc.iter()
            .cloned()
            .enumerate()
            .map(|(i, b)| (b, i))
            .collect()
    };
    let (ctrl_ix, stim_ix) = (index_of(&ctrl_bc), index_of(&stim_bc));
    let (mut keep_ctrl, mut keep_stim) = (vec![false; ctrl_bc.len()], vec![false; stim_bc.len()]);
    lines(&dir.join("GSE96583_batch2.total.tsne.df.tsv.gz"), |l| {
        let f: Vec<&str> = l.split('\t').collect();
        if f[0] == "tsne1" || f[f.len() - 1] != "singlet" {
            return Ok(());
        }
        let (bc, stim) = (f[0], f[4]);
        // 313 stim barcodes carry a "-11" suffix in the table (collision with ctrl).
        let (keep, ix, key) = match stim {
            "ctrl" => (&mut keep_ctrl, &ctrl_ix, bc.to_owned()),
            "stim" => (
                &mut keep_stim,
                &stim_ix,
                bc.strip_suffix("-11")
                    .map_or(bc.to_owned(), |s| format!("{s}-1")),
            ),
            _ => return Err("unexpected stim label".into()),
        };
        keep[*ix.get(&key).ok_or("barcode not in its file")?] = true;
        Ok(())
    })?;
    let mut next = 0u32;
    let mut map_of = |keep: &[bool]| -> Vec<u32> {
        keep.iter()
            .map(|&k| {
                if k {
                    next += 1;
                    next - 1
                } else {
                    u32::MAX
                }
            })
            .collect()
    };
    let (ctrl_map, stim_map) = (map_of(&keep_ctrl), map_of(&keep_stim));
    let n_cells = next as usize;
    assert_eq!(n_cells, 24_679, "Kang batch 2 singlets");
    let mut counts = Counts::default();
    read_mtx(
        &dir.join("GSM2560248_2.1.mtx.gz"),
        n_genes,
        &ctrl_map,
        &mut counts,
    )?;
    read_mtx(
        &dir.join("GSM2560249_2.2.mtx.gz"),
        n_genes,
        &stim_map,
        &mut counts,
    )?;
    Ok((counts, n_cells, n_genes))
}

/// The 10x `hg19` directory of PBMC3k, every barcode as shipped.
fn load_pbmc3k(dir: &Path) -> Result<(Counts, usize, usize), BoxErr> {
    let n_genes = column(&dir.join("genes.tsv"), 0)?.len();
    let n_cells = column(&dir.join("barcodes.tsv"), 0)?.len();
    let map: Vec<u32> = (0..n_cells as u32).collect();
    let mut counts = Counts::default();
    read_mtx(&dir.join("matrix.mtx"), n_genes, &map, &mut counts)?;
    Ok((counts, n_cells, n_genes))
}

////////////
// Fits   //
////////////

/// One fit per rank and pool size on the 2000-HVG and the all-genes matrix of a
/// data set, timed around `nmf_hals` only.
fn fits(arm: &str, ds: &str, counts: &Counts, n_cells: usize, n_genes: usize) {
    let tiers: [(&str, Vec<usize>); 2] = [
        ("hvg", select_hvgs(counts, n_cells, n_genes)),
        ("all", detected_genes(counts, n_genes)),
    ];
    for (tier, genes) in &tiers {
        let raw = build_csc(counts, genes, n_cells, n_genes);
        let nnz = raw.get_nnz();
        let scaled = nmf_process_sparse(&raw, &NmfPreprocessing::SdScaling, false).unwrap();
        let input: SparseInput<f32, f32> = SparseInput::from_primary(&scaled).unwrap();
        let (m, n) = (n_cells, genes.len());
        for &k in &[12usize, 40, 64] {
            // 16 threads everywhere, 8 as well where a Gram can cross the stock threshold.
            let threads: &[usize] = if k == 64 { &[16, 8] } else { &[16] };
            for &t in threads {
                let opts = HalsOpts::<f32> {
                    max_iter: FIT_ITERS,
                    tol: 0.0,
                    init: NmfInit::Random { seed: 1000 },
                    ..HalsOpts::default()
                };
                let p = pool(t);
                let t0 = Instant::now();
                let r = p.install(|| nmf_hals(&input, k, &opts, 0).unwrap());
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                println!(
                    "GP fit arm={arm} ds={ds} tier={tier} m={m} n={n} nnz={} k={k} t={t} \
                     ops_w={} ops_h={} ms={ms:.0} iters={} ms_per_iter={:.2} wh={:016x} load='{}'",
                    nnz,
                    m * k * k,
                    n * k * k,
                    r.n_iter,
                    ms / r.n_iter as f64,
                    bits_hash([&r.w, &r.h]),
                    loadavg()
                );
            }
        }
    }
}

/// Runs the cells named in `GP_WHICH`.
#[test]
#[ignore]
fn probe() {
    let arm = std::env::var("GP_ARM").unwrap_or_else(|_| "unset".into());
    let which = std::env::var("GP_WHICH").unwrap_or_else(|_| "micro,kang,pbmc3k".into());
    for w in which.split(',') {
        match w {
            "micro" => micro(&arm),
            "kang" => {
                let dir = std::env::var("GP_KANG_DIR").expect("GP_KANG_DIR");
                let (c, m, n) = load_kang(Path::new(&dir)).unwrap();
                fits(&arm, "kang", &c, m, n);
            }
            "pbmc3k" => {
                let dir = std::env::var("GP_PBMC3K_DIR").expect("GP_PBMC3K_DIR");
                let (c, m, n) = load_pbmc3k(Path::new(&dir)).unwrap();
                fits(&arm, "pbmc3k", &c, m, n);
            }
            _ => {}
        }
    }
}
