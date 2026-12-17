//! Scale run of `single_cell_module_eigengenes` on synthetic counts: time, peak memory and the
//! smallest `max_memory_bytes` that succeeds, without and with Harmony batch correction.
//!
//! ```text
//! cargo run --release -p bixverse-sc --example hdwgcna_scale -- <mode> <n_cells> [n_modules] [budget]
//! ```
//!
//! Modes: `plain` (no batch correction), `batch` (Harmony on 8 batches, budget `min` or bytes or none),
//! `probe` (budgets one byte under the minimum and far under it, must return the named error),
//! `bisect` (binary search of the smallest budget that succeeds, against the formula; use few cells).
//!
//! Data: Poisson counts (the density is printed); `n_modules` modules of 40 genes whose
//! expression follows one factor per module, a cell-type shift and a batch shift per module, and 1,000
//! unstructured genes as the grey programme. Memory is `VmHWM` after resetting it once the data are
//! built, so it covers the call and the resident counts, not the generation.

use std::{env, fs, time::Instant};

use bixverse_sc::mc_generation::hdwgcna_modules::*;
use bixverse_sc_data::store::in_memory::*;
use rayon::prelude::*;

const TARGET: f64 = 1e4;
const MODULE_SIZE: usize = 40;
const GREY: usize = 1000;
const N_BATCHES: usize = 8;
const N_TYPES: usize = 5;

/// xorshift64*, enough for synthetic counts.
struct Rng(u64);
impl Rng {
    fn unif(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn gauss(&mut self) -> f64 {
        (0..12).map(|_| self.unif()).sum::<f64>() - 6.0
    }
    /// Knuth's product method, fine for the small rates used here.
    fn poisson(&mut self, lambda: f64) -> u32 {
        let limit = (-lambda).exp();
        let (mut k, mut p) = (0u32, 1.0);
        loop {
            p *= self.unif();
            if p <= limit {
                return k;
            }
            k += 1;
        }
    }
}

fn status_kib(key: &str) -> f64 {
    fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with(key))
                .and_then(|l| l.split_whitespace().nth(1)?.parse().ok())
        })
        .unwrap_or(f64::NAN)
}

fn gib(kib: f64) -> f64 {
    kib / 1024.0 / 1024.0
}

/// Cell-major counts, batches and the gene sets (modules, then grey last).
struct Synthetic {
    values: Vec<u32>,
    indices: Vec<u32>,
    indptr: Vec<usize>,
    n_genes: usize,
    batch: Vec<usize>,
    sets: Vec<Vec<usize>>,
}

impl Synthetic {
    fn new(n_cells: usize, n_modules: usize) -> Self {
        let n_genes = n_modules * MODULE_SIZE + GREY;
        let base: Vec<f64> = {
            let mut rng = Rng(7);
            (0..n_genes).map(|_| 0.05 + 0.4 * rng.unif()).collect()
        };
        let rows: Vec<(Vec<u32>, Vec<u32>)> = (0..n_cells)
            .into_par_iter()
            .map(|c| {
                let mut rng =
                    Rng(0x9E3779B97F4A7C15 ^ (c as u64 + 1).wrapping_mul(0xBF58476D1CE4E5B9));
                for _ in 0..4 {
                    rng.unif();
                }
                let (batch, cell_type) = (c % N_BATCHES, (c / N_BATCHES) % N_TYPES);
                let z: Vec<f64> = (0..n_modules)
                    .map(|m| rng.gauss() + 0.6 * ((cell_type + m) % N_TYPES) as f64)
                    .collect();
                let (mut idx, mut val) = (Vec::new(), Vec::new());
                for (g, &rate) in base.iter().enumerate() {
                    let mut lambda = rate;
                    if g < n_modules * MODULE_SIZE {
                        let m = g / MODULE_SIZE;
                        let load = 0.15 * (1.0 + 0.1 * (g % 4) as f64);
                        let shift =
                            0.5 * (((batch + m) % N_BATCHES) as f64 / N_BATCHES as f64 - 0.5);
                        lambda *= (load * z[m] + shift).clamp(-3.0, 3.0).exp();
                    }
                    let count = rng.poisson(lambda);
                    if count > 0 {
                        idx.push(g as u32);
                        val.push(count);
                    }
                }
                (idx, val)
            })
            .collect();
        let (mut values, mut indices, mut indptr) = (Vec::new(), Vec::new(), vec![0usize]);
        for (idx, val) in rows {
            indices.extend(idx);
            values.extend(val);
            indptr.push(values.len());
        }
        let mut sets: Vec<Vec<usize>> = (0..n_modules)
            .map(|m| (m * MODULE_SIZE..(m + 1) * MODULE_SIZE).collect())
            .collect();
        sets.push((n_modules * MODULE_SIZE..n_genes).collect());
        Self {
            values,
            indices,
            indptr,
            n_genes,
            batch: (0..n_cells).map(|c| c % N_BATCHES).collect(),
            sets,
        }
    }

    fn counts(&self) -> InMemoryCounts<'_, u32, u32> {
        InMemoryCounts::new(
            &self.values,
            &self.indices,
            self.indptr.clone(),
            true,
            (self.batch.len(), self.n_genes),
            NormLayer::Derived {
                target_size: TARGET as f32,
            },
            None,
        )
        .unwrap()
    }

    /// The smallest budget the two checks of `single_cell_module_eigengenes` accept, with batches.
    fn minimal_budget(&self, with_batch: bool) -> usize {
        let threads = rayon::current_num_threads();
        let cross: usize = self
            .sets
            .iter()
            .map(|s| 8 * s.len() * s.len())
            .sum::<usize>()
            * threads;
        let embed = if with_batch {
            let d: usize = self.sets.iter().map(|s| 50.min(s.len() - 1).max(1)).sum();
            8 * self.batch.len() * d
        } else {
            0
        };
        cross.max(embed)
    }
}

fn run(
    data: &Synthetic,
    budget: Option<usize>,
    with_batch: bool,
) -> Result<ModuleEigengenes, bixverse_sc::errors::ScErrors> {
    let labels = vec![data.batch.clone()];
    let batch = BatchCorrection {
        labels: &labels,
        params: None,
        seed: 1,
    };
    single_cell_module_eigengenes(
        &data.counts().cells(),
        &data.sets,
        TARGET,
        10.0,
        budget,
        with_batch.then_some(&batch),
    )
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mode = args.first().map_or("plain", String::as_str).to_owned();
    let n_cells: usize = args.get(1).map_or(100_000, |s| s.parse().unwrap());
    let n_modules: usize = args.get(2).map_or(50, |s| s.parse().unwrap());
    println!(
        "uptime load: {}; threads {}",
        fs::read_to_string("/proc/loadavg")
            .unwrap_or_default()
            .trim(),
        rayon::current_num_threads()
    );
    let clock = Instant::now();
    let data = Synthetic::new(n_cells, n_modules);
    let nnz = data.values.len();
    println!(
        "{n_cells} cells, {} genes, {n_modules} modules of {MODULE_SIZE} plus {GREY} grey, {nnz} non-zero ({:.1} % dense), built in {:.1?}",
        data.n_genes,
        100.0 * nnz as f64 / (n_cells * data.n_genes) as f64,
        clock.elapsed()
    );
    let _ = fs::write("/proc/self/clear_refs", "5");
    println!(
        "after generation and the peak reset: VmRSS {:.2} GiB, VmHWM {:.2} GiB (equal when the reset worked)",
        gib(status_kib("VmRSS")),
        gib(status_kib("VmHWM"))
    );
    let rss0 = status_kib("VmRSS");

    match mode.as_str() {
        "plain" | "batch" => {
            let with_batch = mode == "batch";
            let budget = match args.get(3).map(String::as_str) {
                Some("min") => Some(data.minimal_budget(with_batch)),
                Some(b) => Some(b.parse().unwrap()),
                None => None,
            };
            println!("mode {mode}, max_memory_bytes {budget:?}");
            let clock = Instant::now();
            let result = run(&data, budget, with_batch);
            let secs = clock.elapsed().as_secs_f64();
            match result {
                Ok(me) => println!(
                    "ok in {secs:.1} s; {} programmes, corrected {}, not corrected {}; peak {:.2} GiB (VmHWM), {:.2} GiB above the resident counts",
                    me.uncorrected.ncols(),
                    me.corrected.is_some(),
                    me.not_corrected.len(),
                    gib(status_kib("VmHWM")),
                    gib(status_kib("VmHWM") - rss0)
                ),
                Err(e) => println!("error after {secs:.1} s: {e}"),
            }
        }
        "probe" => {
            let min = data.minimal_budget(true);
            for budget in [min - 1, 1] {
                let clock = Instant::now();
                match run(&data, Some(budget), true) {
                    Ok(_) => println!("budget {budget}: UNEXPECTEDLY ok"),
                    Err(e) => println!("budget {budget}: error in {:.2?}: {e}", clock.elapsed()),
                }
            }
            println!("minimum by formula {min}");
        }
        "bisect" => {
            for with_batch in [false, true] {
                let formula = data.minimal_budget(with_batch);
                let (mut lo, mut hi) = (0usize, formula.saturating_mul(2).max(1));
                assert!(run(&data, Some(hi), with_batch).is_ok());
                while lo + 1 < hi {
                    let mid = lo + (hi - lo) / 2;
                    if run(&data, Some(mid), with_batch).is_ok() {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                println!(
                    "with_batch {with_batch}: smallest budget that succeeds {hi}, formula {formula}, equal {}",
                    hi == formula
                );
            }
        }
        other => panic!("unknown mode {other}"),
    }
}
