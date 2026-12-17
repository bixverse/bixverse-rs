# PR draft: hdWGCNA port (`feat/hdwgcna`)

**Title:** feat: hdWGCNA network construction, module eigengenes with optional Harmony, kME and hubs

## Licence and provenance (needs your call)

GPL R sources (hdWGCNA, WGCNA, dynamicTreeCut) and WGCNA_rs (GPL-2.0-or-later) were consulted. The full log is in `dev/hdwgcna/provenance.md`. dynamicTreeCut was first written from published prose and black-box runs; later changes were made after reading `treeCut.R`, and the log names the commits. The similarity audit (`dev/hdwgcna/review.md`, section 3) found no copied runs beyond parameter declarations: the longest matches with WGCNA_rs are the `TreeCutParams` field list (58 tokens), its `Default` values (37) and one preset constant array (19). Is this acceptable under bixverse's MIT licence? If not, the tree cut is what I would rewrite or drop.

## Breaking changes (need your OK)

- Six `pub` fields are removed from `TreeCutParams`.
- `HdWgcnaParams::soft_power` becomes `SoftPower`: `Auto { scale_free_fit_cut }` or `Fixed(1..=50)`.
- `single_cell_module_eigengenes` takes a new `batch: Option<&BatchCorrection>` argument.

## What it adds

- `methods::dynamic_tree_cut`: dynamicTreeCut's hybrid cut, stage 1 (no PAM), average linkage.
- `methods::hdwgcna`: soft-power table (`pickSoftThreshold`) and selection, and `construct_network` (Pearson or bicor, signed or unsigned, TOM via the existing `calc_tom`, tree cut, trimming, iterative eigengene merge, eigengenes, kME).
  - `SoftPower` is `Auto { scale_free_fit_cut }` or `Fixed(1..=50)`; powers outside 1 to 50 are rejected, as in WGCNA.
- `methods::module_programmes`: eigengene ordering, kME matrix, reassignment, hubs and module naming. It does not depend on hdWGCNA.
- `mc_generation::hdwgcna_prep` and `hdwgcna_modules`: gene selection, metacell expression, and `single_cell_module_eigengenes` (exact per-module SVD over streamed cells) with optional `BatchCorrection` (hdWGCNA's `group.by.vars`, per-module Harmony). `kme_from_store`, `module_gene_sets`.
- AUCell / UCell interop test.
- Examples `hdwgcna_zhou_prep`, `hdwgcna_zhou_modules`, `hdwgcna_scale`; R reference generators, fixtures and a pinned R environment under `dev/hdwgcna/`.

## Validation

Oracles: R 4.6.2, WGCNA 1.74, dynamicTreeCut 1.63-1, hdWGCNA 0.4.13, harmony 2.0.5, Seurat 6.0.1.

- Power table against `pickSoftThreshold`: about 1e-14. Auto selection gives R's power on all five Zhou references (8, 12, 12, 8, 8).
- Tree cut: 90 fixture partitions equal up to label numbering. 600 seeded random trees: 474 identical, 126 renumbering only, 0 real mismatches. 8 real dendrograms: 7 identical, 1 renumbering only, 0 mismatches.
- `construct_network` against `blockwiseConsensusModules`: partitions identical on the fixtures; eigengenes and kME to 1e-10; adjacency, TOM and heights to 1e-12.
- Harmony eigengenes against R: per-module r 0.976 to 0.998, within 0.02 of R's own seed-to-seed r. Batch share after correction within 0.02 of R's. Downstream hub overlap 29/30 and 69/70 (R against R: 29/30 and 70/70).
- Scale, provisional (shared machine): 100k cells, 50 modules, 9 to 10 s plain, 21 s with Harmony.
- Gates run 2026-12-17 on this branch (Linux x86_64):
  - `cargo test -p bixverse-methods --features dge --no-fail-fast`: 386 passed, 1 ignored.
  - `cargo test -p bixverse-sc --features multi-modal,cnv --no-fail-fast`: 826 passed, 1 ignored (the auto-power test needs the R reference directories).
  - `cargo fmt --all --check` clean. Clippy: nothing in an hdWGCNA file; the only warnings are in `simd.rs` and `milo/de.rs`.

## Scope and TODOs

In scope: soft power, TOM, dynamic tree cut, merge, eigengenes with optional Harmony, kME, reassignment, hubs, AUCell / UCell interop. Out of scope, not planned: plotting, module preservation, DME, projection, TF networks, compact.

TODOs, not built and not validated: PAM stage and linkages other than average; `vars.to.regress`; Gaussian kernel for Harmony; grouping modules with extra passes when their PCs exceed `max_memory_bytes`; consensus networks and `TestSoftPowersConsensus`; `reassignThresholdPS` inside `blockwiseConsensusModules`. Full list: `README.md`, "Scope".

Not verified: GPU and MLX twins, platforms other than Linux x86_64, stores on disk at scale, the fastcluster tree WGCNA cuts, trees above 150 objects. The Python and R bindings are not in this change.

## Known deviations from R

Ties in reassignment go to the lowest module (R errors). A constant eigengene counts as uncorrelated (R's `orderMEs` errors). `merge_cut_height` above 1 is rejected, as in `mergeCloseModules`. A failed power selection is an error that names the best fit reached. Metacell centres are random, so they match R in distribution only.

## Status

Based on `dev`; will be rebased after #168. You decide whether this is one PR or a split, and whether to keep it.
