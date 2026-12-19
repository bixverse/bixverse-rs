//! Thread-scaling timings for `nmf_hals` and `stabilised_nmf` at pools of 8
//! and 16 threads. Prints one `PT` line per cell, with a hash of the factor
//! bits (`wh`), and asserts nothing.
//!
//! `PT_WHICH` picks the datasets, comma separated: `S5` and `S10` (sparse
//! 2000 x 25000 at 5 % and 10 % non-zero) and `D` (dense 2000 x 5000).
//! Results are in `dev/benchmarks/nmf-threads.md`.
#![cfg(feature = "large_scale_diagnostics")]

use std::hash::Hasher;
use std::time::Instant;

use bixverse_methods::methods::nmf_hals::dense::DenseInput;
use bixverse_methods::methods::nmf_hals::sparse::SparseInput;
use bixverse_methods::methods::nmf_hals::{HalsOpts, NmfInit, NmfInput, nmf_hals, stabilised_nmf};
use bixverse_methods::prelude::*;
use faer::Mat;
use rayon::{ThreadPool, ThreadPoolBuilder};
use rustc_hash::FxHasher;

/// Rank of every fit.
const K: usize = 12;

/// Uniform draws in [0, 1) from a fixed LCG, so the datasets never change.
fn lcg(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64) / ((1u64 << 53) as f64)
    }
}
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
/// Wall time of `f` in ms, with its result.
fn ms<T>(f: impl FnOnce() -> T) -> (f64, T) {
    let t = Instant::now();
    let r = f();
    (t.elapsed().as_secs_f64() * 1e3, r)
}
/// Sparse planted rank-`K` input with a fraction `p` of non-zeros.
fn make_sparse(m: usize, n: usize, p: f64, seed: u64) -> SparseInput<f32, f32> {
    let mut r = lcg(seed);
    let w: Vec<f64> = (0..m * K)
        .map(|_| {
            let u = r();
            u * u
        })
        .collect();
    let h: Vec<f64> = (0..K * n)
        .map(|_| {
            let u = r();
            u * u
        })
        .collect();
    let mut data = Vec::<f32>::new();
    let mut idx = Vec::<u32>::new();
    let mut indptr = vec![0u64];
    for i in 0..m {
        for j in 0..n {
            if r() < p {
                let rate: f64 = (0..K).map(|c| w[i * K + c] * h[c * n + j]).sum();
                data.push((rate * 20.0 + 0.1 + 0.5 * r()) as f32);
                idx.push(j as u32);
            }
        }
        indptr.push(data.len() as u64);
    }
    let csr = CompressedSparseData2::<f32, f32>::new_csr(&data, &idx, &indptr, None, (m, n));
    SparseInput::<f32, f32>::from_primary(&csr).unwrap()
}

/// Dense planted rank-`K` input.
fn make_dense(m: usize, n: usize, seed: u64) -> Mat<f32> {
    let mut r = lcg(seed);
    let w: Vec<f64> = (0..m * K)
        .map(|_| {
            let u = r();
            u * u
        })
        .collect();
    let h: Vec<f64> = (0..K * n)
        .map(|_| {
            let u = r();
            u * u
        })
        .collect();
    Mat::<f32>::from_fn(m, n, |i, j| {
        ((0..K).map(|c| w[i * K + c] * h[c * n + j]).sum::<f64>() * 20.0 + 0.1) as f32
    })
}

/// The machine load, printed with each cell so a busy run can be spotted.
/// Empty off Linux, where `/proc/loadavg` does not exist.
fn loadavg() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .unwrap_or_default()
        .trim()
        .to_string()
}

/// Hash of the bits of the factors, to compare results between builds and
/// pool sizes.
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

/// Times one fit and `stabilised_nmf` with 4 and 20 restarts, median of 3.
fn run<In: NmfInput<f32> + Sync>(label: &str, v: &In) {
    let o = HalsOpts::<f32>::default();
    for &t in &[8usize, 16] {
        let p = pool(t);
        let mut xs = vec![];
        let mut it = 0;
        let mut wh = 0;
        for _ in 0..3 {
            let (d, r) = ms(|| {
                p.install(|| {
                    nmf_hals(
                        v,
                        K,
                        &HalsOpts {
                            init: NmfInit::Random { seed: 1000 },
                            ..o.clone()
                        },
                        0,
                    )
                    .unwrap()
                })
            });
            it = r.n_iter;
            wh = bits_hash([&r.w, &r.h]);
            xs.push(d);
        }
        println!(
            "PT {label} fit t={t} ms={:.0} iters={it} ms_per_iter={:.2} wh={wh:016x} load='{}'",
            median(&xs),
            median(&xs) / it as f64,
            loadavg()
        );
        for &n_runs in &[4usize, 20] {
            let mut xs = vec![];
            let mut wh = 0;
            for _ in 0..3 {
                let (d, r) =
                    ms(|| p.install(|| stabilised_nmf(v, K, n_runs, 1000, &o, 0).unwrap()));
                wh = bits_hash(std::iter::once(&r.w_all).chain(&r.h_per_run));
                xs.push(d);
            }
            println!(
                "PT {label} stab n_runs={n_runs} t={t} ms={:.0} runs={:?} wh={wh:016x} load='{}'",
                median(&xs),
                xs.iter().map(|x| *x as u64).collect::<Vec<_>>(),
                loadavg()
            );
        }
    }
}

/// Runs the datasets named in `PT_WHICH` (all three by default).
#[test]
#[ignore = "minutes-long timing probe: run with --ignored"]
fn timing() {
    let which = std::env::var("PT_WHICH").unwrap_or_else(|_| "S5,S10,D".into());
    for w in which.split(',') {
        match w {
            "S5" => run("S5", &make_sparse(2000, 25000, 0.05, 11)),
            "S10" => run("S10", &make_sparse(2000, 25000, 0.10, 12)),
            "D" => {
                let v = make_dense(2000, 5000, 13);
                run("D", &DenseInput::<f32>::new(v.as_ref()).unwrap());
            }
            _ => {}
        }
    }
}
