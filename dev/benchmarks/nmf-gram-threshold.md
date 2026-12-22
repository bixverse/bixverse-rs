# NMF Gram threshold: parallel against sequential Grams

Timings for `GRAM_PAR_MIN_OPS` (50 000 000, from 3b77d2d9), the `long * k^2` product from which the two
`k x k` Grams of `nmf_hals` run in parallel. The constant is documented as a cautious guess, not tuned.
Raw numbers are in `nmf-gram-threshold-timings.csv`, the tables below come from
`nmf_gram_tables.py`, and the probe is `crates/bixverse-methods/tests/nmf_gram_probe.rs`.

## Setup

- Built on 858557cf (main after the 0.15.0 merge stack), release profile, f32, rustc 1.100.1.
- One machine: laptop, Ryzen AI 7 450, 8 cores and 16 threads, 28 GB, Linux 7.0.0. Pools were not
  pinned. No other timing run was started during these, but background load was not controlled. The
  load average printed with each cell in the CSV includes the benchmark's own 16 threads.
- Three arms, differing only in the constant: stock (50 000 000), `seq` (`usize::MAX`, every Gram
  sequential) and `par` (`0`, every Gram parallel). Each arm is its own build of the same test file.
- Six passes, each pass one process per arm with the arm order rotated through all six permutations.
  Every number below is the median of the six passes. Across the 48 fit cells the median spread
  (max minus min over median) is 4.3 %, and the largest is 64 % (the 29 to 48 ms PBMC3k fits with
  `par`).
- Fits: `nmf_hals`, random init (seed 1000), `HalsOpts` defaults except `max_iter = 40` and
  `tol = 0`, so no arm can stop early. The timing is around `nmf_hals` only, inside a rayon pool of
  16 threads (8 as well at k = 64). Data loading and preprocessing are not timed. Only real data was used.
- `faer_parallelism()` returns all hardware threads whatever the pool size, so "par" means
  `Par::Rayon(16)` inside a pool of 8 or 16.
- Data. IFN-beta: Kang et al. (GSE96583) batch 2, the 24 679 singlets (12 315 control, 12 364
  stimulated), 35 635 genes. PBMC3k: the 10x `hg19` filtered matrices, 2 700 cells, 32 738 genes, no
  QC. Raw counts divided by the per-gene SD (`NmfPreprocessing::SdScaling`). Two gene sets per
  data set: the 2000 Seurat-v1 HVGs (the rule of the Kang NMF benchmark) and every gene detected in
  at least 3 cells (15 706 for Kang, 13 714 for PBMC3k). The matrix is cells x genes, so `W` has one
  row per cell: the `W^T W` Gram sees `m * k^2` and `H H^T` sees `n * k^2`.
- The Gram alone: `gram_wt_w` (a `long x k` factor) and `gram_h_ht` (a `k x long` factor) on random
  f32 factors, median of 31 calls (11 above 100M), at pools of 8 and 16 threads.

Reproduce (per arm, after setting the constant; the data paths are only needed for `kang` and
`pbmc3k`):

```bash
GP_ARM=stock GP_WHICH=micro,kang,pbmc3k GP_KANG_DIR=<GSE96583 batch 2 files> \
GP_PBMC3K_DIR=<filtered_gene_bc_matrices/hg19> \
cargo test --release -p bixverse-methods --features large_scale_diagnostics \
  --test nmf_gram_probe probe -- --ignored --nocapture
```

Tables: `python3 dev/benchmarks/nmf_gram_tables.py <logs> --csv-out nmf-gram-threshold-timings.csv`, where
each log holds one run's output with `p<pass> ` in front of every line.

## Results: fits

Columns `seq`, `stock` and `par` are milliseconds for 40 iterations. The `gate` column says what the
stock constant picks for that cell. `same bits` compares a hash of `W` and `H` across the three arms.

| data | genes | k | threads | W Gram ops | H Gram ops | seq ms | stock ms | par ms | stock / seq | par / seq | gate | same bits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kang | all | 12 | 16 | 3.6M | 2.3M | 1,059 | 1,097 | 2,126 | 1.04x | 2.01x | sequential | yes |
| kang | all | 40 | 16 | 39.5M | 25.1M | 3,406 | 3,421 | 4,965 | 1.00x | 1.46x | sequential | yes |
| kang | all | 64 | 8 | 101.1M | 64.3M | 6,412 | 12,312 | 12,372 | 1.92x | 1.93x | parallel W+H | yes |
| kang | all | 64 | 16 | 101.1M | 64.3M | 5,340 | 8,024 | 8,158 | 1.50x | 1.53x | parallel W+H | yes |
| kang | hvg | 12 | 16 | 3.6M | 0.3M | 139 | 141 | 325 | 1.01x | 2.34x | sequential | yes |
| kang | hvg | 40 | 16 | 39.5M | 3.2M | 468 | 498 | 779 | 1.06x | 1.66x | sequential | yes |
| kang | hvg | 64 | 8 | 101.1M | 8.2M | 978 | 1,934 | 1,922 | 1.98x | 1.96x | parallel W | yes |
| kang | hvg | 64 | 16 | 101.1M | 8.2M | 880 | 1,362 | 1,375 | 1.55x | 1.56x | parallel W | yes |
| pbmc3k | all | 12 | 16 | 0.4M | 2.0M | 189 | 188 | 334 | 1.00x | 1.77x | sequential | yes |
| pbmc3k | all | 40 | 16 | 4.3M | 21.9M | 613 | 616 | 1,076 | 1.00x | 1.76x | sequential | yes |
| pbmc3k | all | 64 | 8 | 11.1M | 56.2M | 1,183 | 2,226 | 2,224 | 1.88x | 1.88x | parallel H | yes |
| pbmc3k | all | 64 | 16 | 11.1M | 56.2M | 1,004 | 1,556 | 1,623 | 1.55x | 1.62x | parallel H | yes |
| pbmc3k | hvg | 12 | 16 | 0.4M | 0.3M | 29 | 29 | 48 | 1.00x | 1.67x | sequential | yes |
| pbmc3k | hvg | 40 | 16 | 4.3M | 3.2M | 94 | 94 | 144 | 1.01x | 1.53x | sequential | yes |
| pbmc3k | hvg | 64 | 8 | 11.1M | 8.2M | 213 | 212 | 367 | 0.99x | 1.72x | sequential | yes |
| pbmc3k | hvg | 64 | 16 | 11.1M | 8.2M | 180 | 182 | 272 | 1.01x | 1.50x | sequential | yes |

## Results: the Gram alone

Entries are sequential time over parallel time: above 1 the parallel Gram is faster. `w` is `W^T W`
on a `long x k` factor, `h` is `H H^T` on a `k x long` factor, `long` is the summed dimension. Random
factors, so these say nothing about the real fits.

### 16 threads

| ops (long x k^2) | w k=12 | w k=20 | w k=40 | w k=64 | h k=12 | h k=20 | h k=40 | h k=64 |
|---|---|---|---|---|---|---|---|---|
| 1M | 0.51 | 0.55 | 0.50 | 0.67 | 0.56 | 0.75 | 0.84 | 0.95 |
| 3M | 0.46 | 0.61 | 0.48 | 0.57 | 0.48 | 0.66 | 0.80 | 1.00 |
| 10M | 0.51 | 0.68 | 0.55 | 0.72 | 0.53 | 0.71 | 0.90 | 1.14 |
| 20M | 0.51 | 0.70 | 0.58 | 0.80 | 0.52 | 0.73 | 0.92 | 1.19 |
| 35M | 0.53 | 0.71 | 0.58 | 0.80 | 0.54 | 0.75 | 0.94 | 1.19 |
| 50M (stock gate) | 0.54 | 0.70 | 0.58 | 0.81 | 0.52 | 0.83 | 0.94 | 1.20 |
| 70M | 0.55 | 0.71 | 0.59 | 0.81 | 0.54 | 0.80 | 0.95 | 1.22 |
| 100M | 0.55 | 0.69 | 0.58 | 0.81 | 0.52 | 0.79 | 0.96 | 1.18 |
| 200M | 0.55 | 0.67 | 0.58 | 0.79 | 0.52 | 0.77 | 0.96 | 1.23 |
| 500M | 0.54 | 0.69 | 0.58 | 0.77 | 0.55 | 0.77 | 0.94 | 1.19 |
| 1,000M | 0.54 | 0.70 | 0.59 | 0.78 | 0.56 | 0.77 | 0.95 | 1.19 |

### 8 threads

| ops (long x k^2) | w k=12 | w k=20 | w k=40 | w k=64 | h k=12 | h k=20 | h k=40 | h k=64 |
|---|---|---|---|---|---|---|---|---|
| 1M | 0.85 | 0.86 | 0.73 | 1.28 | 0.61 | 0.93 | 1.12 | 1.51 |
| 3M | 0.56 | 0.72 | 0.52 | 0.78 | 0.55 | 0.87 | 0.93 | 1.27 |
| 10M | 0.57 | 0.73 | 0.56 | 0.83 | 0.58 | 0.74 | 1.00 | 1.40 |
| 20M | 0.59 | 0.75 | 0.56 | 0.82 | 0.59 | 0.74 | 0.99 | 1.42 |
| 35M | 0.59 | 0.75 | 0.56 | 0.85 | 0.61 | 0.78 | 1.00 | 1.45 |
| 50M (stock gate) | 0.61 | 0.74 | 0.54 | 0.85 | 0.60 | 0.85 | 1.00 | 1.46 |
| 70M | 0.61 | 0.74 | 0.55 | 0.85 | 0.62 | 0.85 | 1.02 | 1.43 |
| 100M | 0.60 | 0.73 | 0.57 | 0.84 | 0.59 | 0.84 | 1.03 | 1.43 |
| 200M | 0.61 | 0.72 | 0.56 | 0.83 | 0.60 | 0.81 | 1.05 | 1.48 |
| 500M | 0.61 | 0.73 | 0.60 | 0.86 | 0.62 | 0.82 | 1.03 | 1.47 |
| 1,000M | 0.62 | 0.75 | 0.60 | 0.89 | 0.63 | 0.81 | 1.04 | 1.48 |

## Where the extra time goes

Instrumented builds (static timers around the two Grams, the two sparse products, the HALS sweeps and
the column normalisation; not part of this branch), real data, 3 passes, medians. Excess over the `seq`
arm in milliseconds for 40 iterations, stock arm, the six cells where the stock constant picks a
parallel Gram:

| data | genes | k | threads | total | both Grams | sparse products | sweeps and normalisation |
|---|---|---|---|---|---|---|---|
| kang | all | 64 | 16 | +2,909 | +441 | +2,187 | +232 |
| kang | all | 64 | 8 | +4,608 | -1 | +4,108 | +415 |
| kang | hvg | 64 | 16 | +525 | +120 | +238 | +164 |
| kang | hvg | 64 | 8 | +719 | +14 | +392 | +319 |
| pbmc3k | all | 64 | 16 | +658 | +197 | +367 | +91 |
| pbmc3k | all | 64 | 8 | +803 | -13 | +674 | +130 |

Most of the excess is in the sparse products and sweeps that run after the Gram, not in the Gram call.
The `par` arm at k = 12 and 40 shows the same split.

## What was ruled out

Real data, 3 interleaved passes, medians, ratio to `seq` run on the same CPU set. These runs used
separate builds of the probe with `spindle` added as a scratch dev-dependency (reverted, not in this
branch) so `spindle::SPIN_LIMIT` could be set from the environment.

- Spin-wait in the Gram's barriers: with `SPIN_LIMIT = 0` the `par` arm at k = 12 drops from 1.96x to
  1.61x (Kang, all genes) and from 3.11x to 1.60x (Kang, 2000 HVGs), but the stock arm at k = 64 does
  not move (1.51x to 1.50x, 1.54x to 1.47x, 1.62x to 1.49x for Kang all genes, Kang HVGs and PBMC3k all
  genes). Spinning explains part of the small-rank cost and none of the k = 64 cost.
- SMT sharing: pinned to four physical cores with one thread each (PBMC3k, 3 passes), `par` is still
  1.9x to 2.2x slower than `seq` on the same four cores, on both the four cores that clock to 5.2 GHz
  and the four that clock to 3.6 GHz.
- Cost of waking threads: one PBMC3k-only run of each arm shows 68.7 s of user CPU time for `par`
  against 34.5 s for `seq`, and 1.7 s against 0.3 s of system time. The extra time is mostly user time
  spent running, not kernel time spent waking or waiting.
- Page faults: 40 535 (`seq`), 41 255 (`par`) in the same run.

The cause is not established. Hardware counters were not available (`perf_event_paranoid` is 4), so
cache and bandwidth effects of the parallel Gram on the work that follows it were not measured.

## Notes

- Where the stock constant picks sequential Grams, it matches `seq` (0.99x to 1.06x, 10 cells). Where
  it picks a parallel Gram, the fit is slower than `seq`: 1.50x to 1.98x, 6 cells, all at k = 64.
  No fit cell in this benchmark had a parallel Gram win.
- `par` is slower than `seq` in all 16 fit cells, by 1.46x to 2.34x. The factors are bit for bit the
  same in all arms in every cell.
- None of the real-data cells at the default rank 12 reaches the threshold: the largest `m * k^2` is
  3.6M for the Kang cells and 2.0M for the PBMC3k all-genes cell. Crossing the stock constant on these
  data takes a high rank: k = 46 or more for the Kang W Gram, 57 or more for the Kang all-genes H
  Gram, 61 or more for the PBMC3k all-genes H Gram. The gate is therefore tested only at k = 64, on
  cells of at most 24 679 rows, and nothing here says where a threshold should sit.
- The Gram alone does not reproduce the fits. `w`: sequential is faster at every size and rank at 16
  threads (0.46x to 0.81x). `h`: sequential is faster at k = 12 and 20, about even at k = 40, and the
  parallel Gram is 1.14x to 1.23x faster at k = 64 at 16 threads. Yet in the PBMC3k all-genes k = 64
  fit the stock arm is 1.55x slower than `seq`, with only the H Gram above the constant. The same
  difference per Gram call is about 14 ms in the fit (a subtraction of totals, not a measured call)
  against about 0.6 ms alone. Whether the cost sits in faer's parallel Gram or in the way `nmf_hals`
  nests it among the rayon sparse products has not been separated.
- Not covered: one CPU topology (x86, no Apple Silicon, which the constant may have been tuned on),
  f32 only, factor lengths above 24 679 rows, `stabilised_nmf` restarts, dense input, the GPU and MLX
  paths. The load average was 8 to 13 during the runs and includes the benchmark's own threads; no idle
  baseline was recorded. Stock and `seq` are separate builds; two sequential cells differ by up to 6 %,
  which is the build-to-build noise floor of this comparison.
