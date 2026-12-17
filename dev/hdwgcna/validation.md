# hdWGCNA validation record

State: branch `feat/hdwgcna` on `origin/dev` `75c446c2`. Numbers below were measured at the commits named in each row; the environment is pinned in `r-env/versions.tsv`. Reproducing the inputs is not the same as validating end to end: see "Pending".

## What is validated

| Layer | Evidence | Result |
|---|---|---|
| Phase 1 network engine (soft power table, signed adjacency and TOM, bicor, average linkage, dynamic tree cut stage 1, merge, trim) | fixtures `hdwgcna_fixtures`, `hdwgcna_softpower_fixtures`, `hdwgcna_trimming_fixtures`, `dynamictreecut_fixtures` from WGCNA 1.74 and dynamicTreeCut 1.63-1 | power diagnostics about 1e-14 (tolerance 1e-9); adjacency, TOM, heights 1e-12; eigengenes and kME 1e-10; 90 tree-cut partitions equal up to label numbering |
| Phase 2A prep (gene selection, metacells, normalised datExpr) | `hdwgcna_prep`, `hdwgcna_chain` against hdWGCNA 0.4.13 | datExpr 1e-13, power table 1e-15, `construct_network` ARI 1.0 on the small and medium subsets, with R's metacell windows as input |
| Phase 2B (single-cell eigengenes, kME, order, reassignment, hubs, names) | `module_programmes` (9), `hdwgcna_modules` (12), real subsets | see below |

Phase 2B on the real subsets (small: 2,052 cells x 500 genes; medium: 5,006 x 1,000), nine module sets from independent R runs: eigengenes against R's irlba PC1 worst 2.6e-14; against exact SVD worst 6.2e-13; kME worst 9.2e-14; hub genes, names and reassignment identical. R's irlba against exact SVD differs by about 1e-13, so the two references are interchangeable at this size. Source: `hdwgcna_zhou_modules` example.

Mutation checks (reported, not rerun by the consolidation): 14 mutations of the pure functions, all caught after strengthening the fixture; 15 of the single-cell functions, 4 initial survivors fixed, all then caught; 3 of the cell-selection path, 2 caught, 1 equivalent mutant (an explicit range check the reader repeats).

## Deliberate divergences from R

Ties in reassignment go to the lowest module (R errors); a constant eigengene counts as uncorrelated (R's `orderMEs` errors); exact SVD and irlba are both measured; no PAM stage; no manual reassignment modes; no `variable` gene selection; intramodular degree is not ported (R zeroes a triangle, so the result depends on gene order); `merge_cut_height` is accepted up to 2.0 whereas R rejects values above 1 (`mergeCloseModules`) and `blockwiseConsensusModules` warns and returns the modules unmerged (open question for the maintainer, `review.md` finding 9). Tree-cut label numbering: where clusters have equal size this code orders them by lowest object index and R by branch creation order. That changes only the label numbers, not which genes share a cluster: 126 of 600 random trees differ by renumbering only and none differ in membership (section "Tree-cut early exit and random-tree parity" below). The two rules were not proved equivalent, so a tree where they change membership is not excluded. Eigengenes are reproducible to rounding, not bit for bit, across thread counts. Details in `reuse-audit.md`.

## Pending (not done, do not read as validated)

- PAM stage: hdWGCNA's `ConstructNetwork` passes `pamStage = FALSE` by default, so the default path never uses it and this code does not implement it. A user who sets `pamStage = TRUE` gets a different R result that is not reproduced here (R's `blockwiseConsensusModules` itself defaults to `pamStage = TRUE`, `pamRespectsDendro = TRUE`). Not validated, not implemented.
- Harmony-corrected eigengenes are not implemented. They are opt-in in hdWGCNA 0.4.13 (`group.by.vars = NULL` by default, `R/ModuleEigengenes.R` 184-201), so the default eigengene output is the non-harmonised one; `hmes.f64` was used only as an input to kME and reassignment.
- Benchmark timings: not remeasured. `handoff.md` lists the benchmark rerun on a quiet machine as open, and the regeneration below ran on a shared machine, so its `timings.R` and `peak_rss_gib.R` files are not benchmarks.
- Platforms other than Linux x86_64: not run. `bixverse-rs` with `mlx` does not compile on Linux (`benches/pca_input_bench.rs`, not this branch's file; not checked on `origin/dev`).
- Largest real run 5,006 cells x 1,000 genes. Real data moves at most one gene in reassignment, so that path is exercised mainly by the toy.
- The upstream 0.15.0 work was validated by a local merge only: `compat-0.15.md`.

## Regenerating

```
Rscript dev/hdwgcna/r-env/install.R && Rscript dev/hdwgcna/r-env/check.R   # library: $HDWGCNA_R_LIB, r-env/README.md
R_LIBS=$HDWGCNA_R_LIB dev/hdwgcna/regen_fixtures.sh                      # 8 fixtures, byte identity; about 2 min
R_LIBS=$HDWGCNA_R_LIB dev/hdwgcna/regen_real_subsets.sh <work_dir>       # small subset and seed-1 reference; about 1 min
```

Result on 2026-12-16 in a library built by `install.R`: 8 of 8 fixtures byte-identical after canonicalising module numbers in `gen_hdwgcna_fixtures.R` (R's numbering differed between package builds, the partition did not); 18 of 18 files of the small chain identical. Zhou input: `~/.cache/bixverse-data/hdwgcna/Zhou_2020_control.rds`, sha256 `b270f152b0b7c8a3d0c1788643318c4a5a1233599a70d87e19d9b190edaa6627`, original URL not recorded.

## Rust suites

Counts at the fixture canonicalisation, 2026-12-16: methods 379, sc 808. They have since grown with the review fixes; the gate numbers are in `handoff.md`.

## Tree-cut early exit and random-tree parity

Measured 2026-12-16 against dynamicTreeCut 1.63.1, R 4.6.2 in the pinned library (`r-env/check.R` passes). The fix and these tests were written after `treeCut.R` had been read in the review (see `provenance.md`, "Tree-cut sources read after the original implementation").

**Early exit.** R's `cutreeHybrid` returns all zeros when fewer than `minClusterSize` merges lie at or below the cut (`treeCut.R` 270-276). `dynamic_tree_cut_hybrid` had no such check and labelled a branch of `min_cluster_size` objects when exactly `min_cluster_size - 1` merges were below the cut. Fix: `a3306d0c`. Regression test `test_fewer_merges_below_cut_than_min_cluster_size_gives_no_clusters` with fixture `dynamictreecut_early_exit_fixtures` (generator `gen_dtc_early_exit_fixture.R`, 7 cases for `min_cluster_size` 2 to 5, three of which cut normally and four of which exit early). It failed before the fix (labels `[1, 1, 1, 1, 1, 0, ...]` against R's all zeros) and passes after.

**Random trees.** `dtc_random_parity.R` writes 600 seeded trees and R's labels; `crates/bixverse-methods/tests/dtc_random_parity.rs` (ignored by default) runs our cut on the same merge matrix, heights and distances and compares the labels exactly:

```sh
R_LIBS=<lib> Rscript dev/hdwgcna/dtc_random_parity.R <file> 600
DTC_RANDOM_PARITY=<file> cargo test -p bixverse-methods --features dge --test dtc_random_parity -- --ignored --nocapture
```

Case `i` uses `set.seed(20261216 + i)`. Average linkage, stage 1 only (`pamStage = FALSE`), `n` in 6, 8, 12, 20, 35, 60, 100, 150; `minClusterSize` 1, 2, 3, 5, 10, 20, 30; `deepSplit` 0 to 4; cut height NULL, a quantile of the joining heights, or a joining height; families `gauss`, `grid`, `dup` (duplicated points) and `noise`, 150 each. Coverage in the generated file: 289 trees with tied joining heights (all `grid` and `dup`), 269 with two or more clusters in R's labels, 270 with R labelling everything 0, 104 explicit cuts where the early exit applies, 10 with exactly `min_cluster_size - 1` merges at or below the cut.

| Outcome | With the fix | Without it (`HEAD~1` source) |
|---|---|---|
| identical labels | 474 | 472 |
| identical up to renumbering | 126 | 126 |
| real mismatch | 0 | 2 (both R all zeros, one NULL cut and one quantile cut) |
| Rust error | 0 | 0 |

The 126 renumbered cases all have at least two clusters of equal size: renumbering with all non-zero cluster sizes distinct occurs 0 times. They are the size-tie rule: this code orders equal-size clusters by lowest object index, R by branch creation order. The code does not show whether the two rules coincide on every tree; they differ on these 126.

Not covered: the PAM stage and external splits (not implemented here), complete and single linkage, trees above 150 objects, non-Euclidean distances, and `deepSplit` or `minClusterSize` outside the ranges above. Other behaviours of core size 0 or 1 are included only as far as these random trees reach them.

## Regeneration of the real-data references (2026-12-16, after `a3306d0c`)

Pinned environment: `r-env/check.R` reports R 4.6.2 and 17 packages matching `versions.tsv` (hdWGCNA 0.4.13, WGCNA 1.74, dynamicTreeCut 1.63-1). `dev/hdwgcna/regen_pending_references.sh <work_dir>` rebuilds the medium-subset seed-1 reference and the seven reseeded references (`rs_small/seed1-4`, `rs_medium/seed1-3`) with the current generator `dev/hdwgcna_phase2_reference.R`; `regen_real_subsets.sh` rebuilds the small seed-1 reference. Zhou input sha256 `b270f152b0b7c8a3d0c1788643318c4a5a1233599a70d87e19d9b190edaa6627`.

**Repeatability.** The script was run twice in separate directories: 261 files each, same file list. 241 are byte identical, including every TOM `.rda`, every module table, every eigengene and kME binary. The 20 that differ are not results: 8 `timings.R` and 8 `peak_rss_gib.R` (wall time and memory), 2 `manifest.txt` (they record the absolute work directory in the paths of each file and the checksums are identical) and 2 `subset.rds` (the Seurat command log holds a `time.stamp`, `NormalizeData.RNA` 17:29:10 against 17:37:20; counts, metadata, reductions and every other slot are `identical()`). The small seed-1 reference built by `regen_real_subsets.sh` is byte identical to the one used earlier.

**Independent module sets.** Nine, recomputed from `modules_final.tsv` of the regenerated references: the nine gene partitions are pairwise different (nine distinct hashes of the partition, also at the network stage). Module counts and grey-gene counts: small ref seed 1 (4, 164), rs seed 1-4 (4, 277; 3, 309; 4, 225; 4, 272), medium ref seed 1 (8, 463), rs seed 1-3 (7, 481; 7, 220; 8, 455). `ref_*/seed2-4` remain byte copies of seed 1 and are not counted.

**Phase 2B parity on the regenerated references** (`hdwgcna_zhou_modules`, release build, all nine sets): eigengenes against irlba worst 2.6e-14, against exact SVD worst 6.2e-13; kME worst 9.2e-14; hub genes, order and names identical in nine of nine; reassignment moves 0 genes in six sets and 1 in three, and the result equals R's in all nine. These are the figures recorded before the regeneration; none changed.

**Real-tree parity of the tree cut.** `dev/hdwgcna/dtc_real_tree_parity.R` takes each reference run's saved consensus TOM, builds `hclust(1 - TOM, "average")`, and runs R's `cutreeHybrid` with that run's `deepSplit`, `detectCutHeight`, `minClusterSize` and `pamStage = FALSE`. The same file format feeds `dtc_random_parity.rs`:

```sh
R_LIBS=<lib> Rscript dev/hdwgcna/dtc_real_tree_parity.R <file> <dir/seedN> ...
DTC_PARITY_MIN_CASES=1 DTC_RANDOM_PARITY=<file> cargo test -p bixverse-methods --features dge --test dtc_random_parity -- --ignored --nocapture
```

Since 2026-12-17 the real-tree parity covers 8 dendrograms, not 9: `hdwgcna-phase2/ref_repro/seed1` has no `wgcna_params.R`, which the script needs for each run's `deepSplit`, `detectCutHeight` and `minClusterSize`. That directory holds only files from 2026-12-15 16:07 to 16:12 (`TOM/`, `datexpr.f64`, `metacells.tsv`, `power_table.tsv` and the gene lists); I did not find a log saying whether the file was ever written there, so "lost" is not established. It is left out, not repaired. The 2026-12-16 table below is for the nine.

| Outcome | Count (9 dendrograms, 2026-12-16; since 2026-12-17 the harness covers 8, see below) |
|---|---|
| identical labels | 9 |
| identical up to renumbering | 0 |
| real mismatch | 0 |
| Rust error | 0 |

The tree here is R's `hclust` on the saved TOM, not the `fastcluster` tree WGCNA itself cuts; the saved TOM is the consensus TOM, so the cut was run on the same distances but R's own `blockwiseConsensusModules` tree was not extracted. Stage 1 only: the cluster count is the cut before merging and trimming, so it differs from the final module counts above.

**Network construction defaults.** hdWGCNA 0.4.13 `ConstructNetwork` (`R/ConstructNetwork.R` lines 48-53): `networkType = "signed", TOMType = "signed", TOMDenom = "min", ... deepSplit = 4, pamStage=FALSE, detectCutHeight = 0.995, minModuleSize = 50, mergeCutHeight = 0.2`, passed on to `WGCNA::blockwiseConsensusModules(...)` at lines 127-138 (`TOMType = TOMType`, `pamStage=pamStage`, ...). `pamRespectsDendro` is not passed, so WGCNA's default `TRUE` applies, which has no effect with `pamStage = FALSE`. `HdWgcnaParams::default()` has `network_type` signed, `min_module_size` 50, `deep_split` 4, `detect_cut_height` 0.995, `merge_cut_height` 0.2, no PAM field. The TOM is `bixverse_core::core::base::cors_similarity::calc_tom` (the only TOM implementation in the workspace), called with `signed = false, TomType::Version1`; its `signed` flag changes only the denominator for negative adjacency entries, which a signed network does not have, and `test_tom_and_average_linkage_match_wgcna` matches R's `TOMType = "signed"`, `TOMDenom = "min"` at 1e-12.

## Harmony-corrected module eigengenes (2026-12-17)

Reference: hdWGCNA 0.4.13 `ComputeModuleEigengene(group.by.vars = "Sample")` on the Zhou small (4 modules) and medium (8 modules) subsets, harmony 2.0.5, Seurat 6.0.1, one R job at a time. `dev/hdwgcna_phase2_reference.R` now also dumps per module `me_pca/`, `hme_pca/` and two direct Harmony replicates `hme_rep/` (seeds 11 and 12, the noise floor); `dev/hdwgcna_check_harmony_dumps.R` checks them against `mes.f64` and `hmes.f64` (gap 0 for small). All pre-existing outputs were byte-identical to the earlier run. Harmony is run-to-run stochastic in R: r between two seeds is 0.977 to 0.994, so no `r >= 0.999` assert exists.

Gates (`hdwgcna_zhou_modules`, release build; thresholds from `harmony-design.md` sections 6.2, 6.3 and 7 item 9):

| Gate | small | medium |
|---|---|---|
| r(Rust, R) per module, at least 0.95 | 0.976 to 0.994 (median 0.9884), pass | 0.991 to 0.998 (median 0.9960), pass |
| r(Rust, R) at least r(R, R') - 0.02 | pass | pass |
| corrected batch share (eta2 within cell type) within 0.02 of R's, every module | pass (largest gap 0.0031; median 0.289 to 0.184, R 0.186) | pass (largest gap 0.0102; median 0.272 to 0.149, R 0.143) |
| corrected below raw where raw > 0.02 | pass | pass |
| cell-type share kept at 0.9 of raw | pass | pass |
| negative control (Sample permuted within cell type), worst r to uncorrected at least 0.95 | 0.9860 | 0.9927 |

The first mixing gate (median at least halved) failed with the numbers above, because R does not halve it either; it was replaced (design, item 9).

Downstream, INH group (small 1,155 cells, medium 2,314): kME from R's Harmony eigengenes matches R to 1.3e-14 and 9.2e-14, reassignment moves 0 and 1 genes, 0 differ from R, hubs identical. From the Rust Harmony eigengenes: kME gap to R 2.9e-2 and 2.4e-2 (the Harmony noise, max |kME| 0.68 and 0.75), reassignment 0 and 1 genes moved, 0 differ from R, hubs 29 of 30 and 69 of 70 shared with R. Not compared against R's own seed-to-seed hub variation.

Tree-cut override deletion: the 600-tree harness gives 474 exact, 126 renumbering only, 0 real mismatches, 0 Rust errors (as before); the real-tree harness on the 8 reference dendrograms that still have their TOM: 7 exact, 1 renumbering only, 0 mismatches. Pinned `dynamicTreeCut` 1.63-1 and `fastcluster` 1.3.0 were reinstalled from CRAN into a scratch library for this (the older library was gone).

Suites after the change: methods `--features dge` 370 lib tests and every test binary passed; sc `--features multi-modal,cnv` 776 lib tests and all binaries passed (`--no-fail-fast`: `hdwgcna_chain` 5, `hdwgcna_harmony` 9, `hdwgcna_modules` 17, `hdwgcna_prep` 7); clippy with `-p bixverse-sc -p bixverse-methods --all-targets` reports nothing in an hdWGCNA file; `cargo fmt --all --check` clean.

### Soft power, kME baseline and environment (2026-12-17, later)

Soft power: `HdWgcnaParams::soft_power` is `SoftPower::Auto { scale_free_fit_cut }` or `SoftPower::Fixed(power)`; power selection is bicor, candidates 1 to 10 then 12 to 30 by 2, power above 3 (all internal). With the default `Auto` and Pearson `network_correlation` the automatic power on R's own datExpr is:

| Reference | Rust | R | Pearson selection (not used) |
|---|---|---|---|
| `ref/seed1` | 8 | 8 | 7 |
| `ref_small/seed1` | 12 | 12 | 12 |
| `ref_small_s2/seed2` | 12 | 12 | 12 |
| `ref_medium/seed1` | 8 | 8 | 8 |
| `ref_medium_s2/seed2` | 8 | 8 | 8 |

Run by `test_auto_power_matches_r_on_reference_runs` (`crates/bixverse-sc/tests/hdwgcna_chain.rs`, `--ignored`, `HDWGCNA_REF_DIRS=<dir/seedN>:...`).

kME and hubs from R's two direct Harmony replicates per module (seeds 11 and 12, `hme_rep/`, PC1 signed to the uncorrected eigengene; no new R job), INH group, from `hdwgcna_zhou_modules`:

| | small (30 hubs) | medium (70 hubs) |
|---|---|---|
| R replicate to replicate: kME max gap (mean) | 2.6e-2 (4.9e-3) | 1.6e-2 (2.3e-3) |
| R replicate to replicate: hubs shared | 29 of 30 | 70 of 70 |
| R main run to the two replicates: kME max gap | 2.7e-2 and 2.4e-2 | 2.4e-2 and 2.0e-2 |
| R main run to the two replicates: hubs shared | 28 and 29 | 69 and 69 |
| Rust to R main run: kME max gap | 2.9e-2 | 2.4e-2 |
| Rust to R main run: hubs shared | 29 | 69 |
| Rust to the two replicates: kME max gap | 2.6e-2 and 3.1e-2 | 1.5e-2 and 1.6e-2 |
| Rust to the two replicates: hubs shared | 29 and 30 | 69 and 69 |

The Rust kME gap to R's main run (2.9e-2, 2.4e-2) is of the size R's own main run shows against its replicates (2.7e-2 and 2.4e-2; 2.4e-2 and 2.0e-2), and the hub overlaps are the same (one hub differs at most). Two replicates and one subset size each are a small sample of R's variation.

R environment (`dev/hdwgcna/r-env/check.R`): on the default library it failed, R 4.6.2 matched, and nine pinned packages were missing: dynamicTreeCut 1.63-1, fastcluster 1.3.0, impute 1.88.0, WGCNA 1.74, WriteXLS 6.8.0, enrichR 3.4, tester 0.3.1, GeneOverlap 1.48.0 and hdWGCNA 0.4.13; the prerequisite rows (preprocessCore, Seurat 6.0.1, SeuratObject 5.4.0, harmony 2.0.5, UCell, irlba, Matrix, FNN) matched. Restored only from the pinned versions with `Rscript dev/hdwgcna/r-env/install.R <lib>` (about 1 min, CRAN and Bioconductor 3.23 and 3.24 sources, hdWGCNA from `references/hdwgcna/hdWGCNA` at `099a331b`): `check.R` then exits 0, "17 packages + R 4.6.2", and `library(hdWGCNA)` loads 0.4.13. The library was first built in a session scratch directory; it is now at `~/.local/share/R/hdwgcna-oracle` (`HDWGCNA_R_LIB`, `dev/hdwgcna/r-env/README.md`), rebuilt from the pins, and `check.R` exits 0 there too. The library the earlier references were made in is gone, so the references on disk were not regenerated here.

