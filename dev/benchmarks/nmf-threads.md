# NMF thread scaling: Grams and restart pool

Timings of hals-base (`nmf_hals` as merged in #176) against hals-threadfix (the same solver with
sequential Grams and the restarts in the caller's pool). The raw numbers are in
`nmf-threads-timings.csv` next to this file.

## Setup

- Release build, f32, k = 12, default `HalsOpts`, random init.
- Wall time in ms, median of 3 runs. The pool is `ThreadPoolBuilder::num_threads(t)` with `install`.
- One machine: laptop, Ryzen AI 7 450, 4 fast + 4 compact cores, 16 threads, pools not pinned.
  Machine state: the 1-minute load average was below 1 (0.90, 0.87, 0.85) before each column and
  nothing else was started during the runs. The columns were run one after the other, not
  interleaved, about 8 minutes each.
- Datasets, regenerated from the probe's own seeds: sparse 2000 x 25000 at 5 % (S5) and 10 % (S10)
  non-zero, dense 2000 x 5000 (D). Iteration counts per fit: 90 (S5), 60 (S10), 70 (D).
- "fit" is one `nmf_hals` (seed 1000). `n_runs=N` is `stabilised_nmf` with N restarts.

Compares: hals-base (`1192def7`) vs hals-threadfix. Grams only is the commit that puts `gram_wt_w` and
`gram_h_ht` on `Par::Seq`; hals-threadfix also runs the restarts in the caller's pool.

Reproduce, on each commit:
`cargo test --release -p bixverse-methods --features large_scale_diagnostics --test nmf_threads_probe timing -- --ignored --nocapture`

## Results

| case | threads | hals-base | Grams only | hals-threadfix | Grams only vs hals-base | hals-threadfix vs hals-base |
|---|---|---|---|---|---|---|
| S5 fit | 8 | 1022 | 591 | 541 | 1.73x | 1.89x |
| S5 n_runs=4 | 8 | 5833 | 5804 | 2187 | 1.00x | 2.67x |
| S5 n_runs=20 | 8 | 26417 | 26379 | 16124 | 1.00x | 1.64x |
| S5 fit | 16 | 1040 | 517 | 526 | 2.01x | 1.98x |
| S5 n_runs=4 | 16 | 5868 | 5859 | 1848 | 1.00x | 3.18x |
| S5 n_runs=20 | 16 | 16272 | 16243 | 11829 | 1.00x | 1.38x |
| S10 fit | 8 | 1382 | 784 | 774 | 1.76x | 1.79x |
| S10 n_runs=4 | 8 | 8791 | 8780 | 4141 | 1.00x | 2.12x |
| S10 n_runs=20 | 8 | 44394 | 44332 | 27192 | 1.00x | 1.63x |
| S10 fit | 16 | 1041 | 647 | 640 | 1.61x | 1.63x |
| S10 n_runs=4 | 16 | 8810 | 8807 | 2752 | 1.00x | 3.20x |
| S10 n_runs=20 | 16 | 27358 | 27299 | 19573 | 1.00x | 1.40x |
| D fit | 8 | 149 | 149 | 147 | 1.00x | 1.01x |
| D n_runs=4 | 8 | 563 | 552 | 509 | 1.02x | 1.11x |
| D n_runs=20 | 8 | 2672 | 2636 | 1847 | 1.01x | 1.45x |
| D fit | 16 | 299 | 289 | 274 | 1.03x | 1.09x |
| D n_runs=4 | 16 | 566 | 551 | 572 | 1.03x | 0.99x |
| D n_runs=20 | 16 | 1831 | 1808 | 1713 | 1.01x | 1.07x |

Single-fit time per iteration, hals-base / Grams only / hals-threadfix (ms): S5 t=8 11.35 / 6.56 / 6.02,
t=16 11.56 / 5.74 / 5.84; S10 t=8 23.03 / 13.07 / 12.90, t=16 17.34 / 10.78 / 10.66;
D t=8 2.13 / 2.13 / 2.10, t=16 4.27 / 4.12 / 3.91.

## Notes

- The sequential Grams speed up a single sparse fit (1.6x to 2.0x) and nothing else: no change inside
  `stabilised_nmf` on hals-base, none on dense input.
- The restart pool speeds up `stabilised_nmf`: 2.1x to 3.2x with 4 restarts and 1.4x to 1.6x with 20
  on sparse input, 1.0x to 1.45x on dense.
- The three runs of a cell agree within 15 %. Dense cells vary 10 to 15 % between sessions. A second
  run of the hals-base S5 cells agreed within 1 %, except the 16-thread fit (1040 and 1111 ms).
- The dense big products still use `faer_parallelism()`: a dense fit is 2x slower at 16 threads than at 8.
  Taking the faer thread count from the caller's pool does not change that (dense fit, ms per
  iteration: 1.88 to 1.87 at 8 threads, 4.51 to 4.62 at 16), so it was left alone.
- One topology only; no `n_runs` between 4 and 20.
- Random-init output is bitwise identical for pools of 1, 2, 4 and 16 threads; the golden snapshot is
  bit-exact before and after.
