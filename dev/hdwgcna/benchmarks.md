# hdWGCNA benchmark record

Status: the planned rerun (three runs each on the small and medium subsets) is PENDING. The machine was not quiet on 2026-12-16 (load average about 2.9 on 16 threads, another session running), and AGENTS.md says timings only count on a quiet machine. Nothing below is a baseline.

## Measured earlier (single runs, release, different load, not repeated)

| What | Small (2,052 cells, 500 genes) | Medium (5,006 cells, 1,000 genes) | Source |
|---|---|---|---|
| 2A prep plus `construct_network` | about 1.0 s, 0.14 GiB | about 1.9 s, 0.32 GiB | `hdwgcna_zhou_prep` example, handoff of 2026-12-15 |
| 2B eigengenes | 84 ms | 524 ms | `hdwgcna_zhou_modules` example |
| 2B kME (over the INH cells) | 4.2 ms | 13 ms | same |
| 2B peak RSS including loading | 0.20 GiB | 0.63 GiB | same |
| R pipeline, for scale only | 41 s, 1.65 GiB | 58 s, 2.37 GiB | not like for like (R includes Seurat object handling) and not retimed |

## Scale run of `single_cell_module_eigengenes` (2026-12-17, TIMINGS PROVISIONAL)

`cargo run --release -p bixverse-sc --example hdwgcna_scale -- <mode> <n_cells> [n_modules] [budget]` (`crates/bixverse-sc/examples/hdwgcna_scale.rs`). Synthetic Poisson counts, 100,000 cells, 3,000 genes (50 modules of 40 genes plus 1,000 grey genes; 51 programmes), 72.4 M non-zeros (24.1 % dense, 0.55 GiB resident as `u32` values and indices), 8 batches, 5 cell types, in-memory reader, 16 threads. Memory is `VmHWM` after resetting the peak counter once the data exist (checked: `VmRSS` equals `VmHWM` after the reset), so it includes the resident counts; "above counts" subtracts them.

Machine: not quiet. Load average at the start of the runs was 2.5 to 11 (1 minute) with another session active and my own 16-thread jobs lagging in the average; AGENTS.md says timings only count on a quiet machine, so the times below are provisional. Memory is not load-dependent in principle but varied between identical runs (see below).

| Run | Time | Peak (VmHWM) | Above counts |
|---|---|---|---|
| plain (no batch), no budget | 9.8 s, 9.4 s | 2.46 GiB, 2.39 GiB | 1.91, 1.84 GiB |
| plain, budget 138,240,000 (the minimum) | 12.3 s | 3.43 GiB | 2.88 GiB |
| Harmony (8 batches, defaults, `k` = 100), no budget | 21.4 s | 3.65 GiB | 3.10 GiB |
| Harmony, budget 1,600,000,000 (the minimum) | 20.8 s | 2.72 GiB | 2.18 GiB |

Memory varies by up to 1 GiB between identical plain runs (2.39 to 3.43 GiB). I did not profile where it comes from; the cross-product budget formula (`8 * sum(m^2) * threads`, 138 MB here) is far below the measured peak, so the budget bounds the cross-products and the PC embedding only, not the process (reading buffers, Harmony's own copies and rayon per-thread state are outside it).

Budget (`max_memory_bytes`):

| Mode | Smallest budget that succeeds | How found |
|---|---|---|
| plain | 138,240,000 (`8 * (50 * 40^2 + 1000^2) * 16 threads`) | 138,239,999 errors, 138,240,000 succeeds (100k cells); a binary search at 3,000 cells gives the same value |
| Harmony | 1,600,000,000 (`8 * 100,000 * (50 * 39 + 50)` for the PC embedding, which exceeds the cross-products) | 1,599,999,999 errors, 1,600,000,000 succeeds (100k cells); search at 3,000 cells gives the cross-product bound, 138,240,000 |

Below the minimum the call returns an `Err` before reading any cell, in about 20 ms, and does not crash:
- `the Harmony PC embedding needs 1600000000 bytes, over the budget of 1599999999`
- `the cross-products need about 138240000 bytes, over the budget of 1` (a budget of 1 fails the cross-product check first)

The cross-product bound scales with the thread count, so the minimum is machine-dependent (16 threads here).

Not measured: R on the same data, a store-backed reader (disk reads), more than one repeat per row, modules larger than 40 genes.

## Historical micro-benchmark

`cargo run --release -p bixverse-methods --example hdwgcna_bench`: 128 samples x 64 genes, power 6, `min_module_size` 2, 5 warm-ups and 10 runs, `construct_network` only. Median 8.668 ms, minimum 4.369 ms, maximum 16.116 ms (AMD Ryzen AI 7 450, 8 cores and 16 threads, rustc 1.100.1). It measures the single-block engine on a tiny matrix; do not extrapolate.

## To do when the machine is quiet

Announce the run, record `uptime`, run `hdwgcna_bench`, `hdwgcna_zhou_prep` and `hdwgcna_zhou_modules` three times each on both subsets (`regen_real_subsets.sh` builds the small subset inputs), and tabulate median, spread, VmHWM, rustc and CPU. Scalability beyond 1,000 genes (dense genes x genes TOM, per-thread Gram memory for large modules) is the next phase's subject.
