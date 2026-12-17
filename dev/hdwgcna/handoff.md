# hdWGCNA handoff (2026-12-16, end of day)

## Remaining work (scope frozen 2026-12-17)

The PR description is `pr-draft.md`. The remaining work is non-code only, all to be agreed with Gregor: the maintainer's licence decision (decision 1 below), the target branch, and the PR split (see "Proposed PR split"). Scope and TODOs: `README.md`, "Scope". The items under "Pending, not done" are reruns and verification, not features.

## Resume prompt for the next session

> Read `dev/hdwgcna/handoff.md` in `worktrees/bixverse-hdwgcna`. Before changing anything, check every claim in "Current state" against git (`git worktree list`, `git log --oneline`, `git status --short`, `git cat-file -e` on each hash) and report the differences. Then wait for instructions. Rules: no push, no PR, no change to scbix, `main` or `origin/dev`, no new hdWGCNA features, leave `merge_cut_height` as it is until the maintainer decides, and run one R job at a time.

## Current state

Everything is local. Nothing is pushed, no PR is open, scbix is untouched. `origin/dev` is `75c446c2` and `origin/review-0.15.0` is `37171e6c`, both unchanged at the fetch of 2026-12-17; `origin/main` is `6a03dcf6` (2026-12-05), no earlier value recorded to compare. All three trees were clean (`git status --short` empty) before this commit.

| Branch | Tip | Worktree (under `worktrees/`) | Ahead of `origin/dev` |
|---|---|---|---|
| `feat/hdwgcna` | `d883941c` (this row is as of that commit) | `bixverse-hdwgcna` | 78 at `d883941c` |
| `feat/hdwgcna-on-0.15-v2` | `a2f3853c` | `bixverse-hdwgcna-on-0.15-v2` | 94 |
| `feat/hdwgcna-on-0.15` (old, kept for comparison) | `659ba1ee` | `bixverse-hdwgcna-on-0.15` | 92 |

Commits after the consolidation handoff `9101a261` (15:53 on 2026-12-16), in order:
- `feat/hdwgcna`: `5434e3f9` tree-cut provenance review (`review.md` section 3); `e9599521` provenance record; `a3306d0c` early-exit fix and regression test; `2af352b8` 600-tree parity harness; `50743295` regenerated references, real-tree parity, verified and pending split; `b9fd89ec` handoff. Decisions of 2026-12-17: `e54ed772` tree-cut header line, `84a0db21` `merge_cut_height` above 1 rejected, `ed7eb317` comment at the `calc_tom` call, `33e77bb5` tie order decided, `89b0ce6b` Harmony eigengenes are opt-in in hdWGCNA 0.4.13. The provenance exposure section is in the commit after `89b0ce6b`.
- `feat/hdwgcna-on-0.15-v2`, from `9101a261`: `1319b3a2` merge of `origin/review-0.15.0`; `65833cbe` and `2aa566b4` AUCell/UCell interop test (cherry-picked from the old merge branch); `b9c57302` compat doc rerun; `a2f3853c` note on why sc is 792. It does not contain `a3306d0c` or later.

Last gates (Linux x86_64, from the logs of this session):

| Run | methods `--features dge` | sc `--features multi-modal,cnv` | clippy |
|---|---|---|---|
| `feat/hdwgcna` at `d883941c` (2026-12-17, later) | 384 passed, 1 ignored (`--no-fail-fast`, all binaries) | 822 passed, 1 ignored (`--no-fail-fast`) | AGENTS.md workspace line, `--keep-going`: no diagnostic in an hdWGCNA file (one in the scale example was fixed after the run and rechecked with `-p bixverse-sc`); the same `pca_input_bench` mlx error and unchanged warnings elsewhere |
| `feat/hdwgcna` at `6bcd87c5` (2026-12-17) | 370 lib tests and every binary passed, 1 ignored | 822 passed over all binaries (`--no-fail-fast`), 1 ignored | the AGENTS.md workspace line with `--keep-going`: no diagnostic in an hdWGCNA file; one error, `crates/bixverse-rs/benches/pca_input_bench.rs` needs `mlx_available` (no libmlxc on this machine); other warnings in `milo/de.rs`, `simd.rs`, `accelerate_gemm_bench.rs`, `sctransform.rs`, `gene_trends.rs`, none changed by this branch |
| `feat/hdwgcna` at `a3306d0c` plus the parity test, then uncommitted (`2af352b8`) | 382 passed, 1 ignored (the random-tree test needs R output) | 813 passed | `--workspace --exclude bixverse-rs --all-targets`, default features: exit 0; diagnostics only in `bixverse-core/src/utils/simd.rs` and `bixverse-sc/src/sc_analysis/milo/de.rs`, none in an hdWGCNA file |
| `feat/hdwgcna` at `50743295` | 382 passed, 1 ignored (methods rerun after the last code edit) | not rerun (nothing it uses changed) | `-p bixverse-methods --features dge --all-targets`: only the `simd.rs` warnings |
| v2 at `2aa566b4` | 381 passed | 792 passed | same workspace line: exit 0 |

Clippy excluded `bixverse-rs` (so no `mlx`, GPU or other facade features); the `mlx` package name matched nothing on Linux. `cargo fmt --check` was clean on the two edited Rust files only.

## Verified today

- 0.15.0 compatibility: no conflicts; 792 sc tests is expected because #167 deleted 51 tests upstream (813 - 51 + 30 = 792); the changed sources match `origin/review-0.15.0` byte for byte. Evidence: `compat-0.15.md` on the v2 branch (`a2f3853c`); on `feat/hdwgcna` that file still holds the earlier run.
- `bixverse-r`: no call or binding of `single_cell_module_eigengenes`, `kme_matrix` or `module_gene_sets`; `cargo test -p bixverse-r`, with and without `single-cell,multi-modal,cnv`: 6 passed each. Evidence: session record only, no file. The R package bixverse is downstream and was not checked.
- Tree-cut provenance review against WGCNA_rs: `review.md` section 3 (58-token field-list span, 37-token default span, 19-token preset span; rules defined in R source only; WGCNA_rs licence). `provenance.md`, last section, records that `treeCut.R` was read before the fix.
- Early exit (`treeCut.R` 270-276): `a3306d0c`; fixture `dynamictreecut_early_exit_fixtures`; the test failed before and passes after. `validation.md`.
- Random-tree parity: 600 seeded trees, 474 identical, 126 renumbering only, 0 real mismatches; the pre-fix source gave 2. `validation.md`, `dtc_random_parity.R`.
- Real-tree parity: 9 of 9 dendrograms identical at the time (rerun 2026-12-17 after the override deletion: 8 dendrograms, 7 exact, 1 renumbering only, 0 mismatches; the ninth reference directory, `ref_repro`, no longer has its `wgcna_params.R`) (R's `hclust` on the saved consensus TOM, not the fastcluster tree). `validation.md`, `dtc_real_tree_parity.R`.
- TOM and PAM: `calc_tom` (`bixverse-core`, `cors_similarity.rs:1059`) is the only TOM in the workspace; hdWGCNA 0.4.13 passes `pamStage=FALSE` by default. `validation.md`, last section.
- Regenerated references: two runs of `regen_pending_references.sh` are byte-identical except timings, RSS, manifest paths and a Seurat time stamp; nine distinct module partitions; Phase 2B parity figures unchanged. `validation.md`.

## Harmony-corrected eigengenes (2026-12-17)

Spec and decisions: `harmony-design.md`. Numbers: `validation.md`, last section.

API (`crates/bixverse-sc/src/mc_generation/hdwgcna_modules.rs`):

```rust
pub fn single_cell_module_eigengenes<S: SingleCellReading>(
    reader: &S, gene_sets: &[Vec<usize>], target_size: f64, scale_max: f64,
    max_memory_bytes: Option<usize>, batch: Option<&BatchCorrection<'_>>,
) -> Result<ModuleEigengenes, ScErrors>
pub struct BatchCorrection<'a> { pub labels: &'a [Vec<usize>], pub params: Option<HarmonyParamsV2>, pub seed: usize }
// params None: HarmonyParamsV2::default() with k = min(round(N / 30), 100), floored at 1. Module p runs with seed + p.
pub struct ModuleEigengenes { pub uncorrected: Mat<f64>, pub corrected: Option<Mat<f64>>, pub not_corrected: Vec<usize> }
impl ModuleEigengenes { pub fn for_kme(&self) -> &Mat<f64> } // corrected when present, else uncorrected
```

`batch = None` computes what it computed before. Modules under 3 genes and constant eigengenes are listed in `not_corrected` and keep their uncorrected column. The PC cap is 50. If the modules' PCs exceed `max_memory_bytes` the call errors with the budget and the bytes needed.

`HdWgcnaParams::soft_power: SoftPower` (`Auto { scale_free_fit_cut }`, default 0.8, or `Fixed(u32)`).

Tree cut: the six override fields of `TreeCutParams` are gone (`min_cluster_size`, `deep_split`, `cut_height` remain); the unit tests drive `cut_with_criteria` with resolved thresholds.

TODO (not done, not validated):
- PAM stage (`pamStage = TRUE`) and linkages other than average.
- `vars.to.regress` in `ModuleEigengenes`.
- Gaussian kernel.
- Grouping modules with extra passes over the cells when their PCs exceed `max_memory_bytes` (`shortcut:` comment in `single_cell_module_eigengenes`).
- Decision 1 of the Harmony design is done: `SoftPower::{Auto { scale_free_fit_cut }, Fixed(power)}`; power selection is fixed to bicor with R's candidates and minimum; `soft_power_correlation`, `power_range`, `min_power` are gone. Auto power equals R on all five references (8, 12, 12, 8, 8); `harmony-design.md` section 7, item 10.
- kME and hubs from the Rust Harmony eigengenes sit within R's own replicate-to-replicate spread (kME max gap 2.9e-2 and 2.4e-2 against 2.6e-2 and 1.6e-2 between R replicates; hubs 29 of 30 and 69 of 70 against 29 of 30 and 70 of 70); `validation.md`, last section.
- R environment: `check.R` failed on the default library (nine pinned packages missing); restored from the pins with `install.R` into a scratch library, then exit 0. Real-tree parity now covers 8 dendrograms (`ref_repro` has no `wgcna_params.R`). `validation.md`.
- Not verified: runtime and memory at 50 modules x 100k cells, `d = 1` and `k > N`, the GPU and MLX twins, v2 branch (`feat/hdwgcna-on-0.15-v2`) does not have these commits.

## State of 2026-12-17 (afternoon)

- Soft-power fallback: when no candidate above 3 reaches the cut, `select_power` (so `SoftPower::Auto`) returns an error naming the best R2 reached above the minimum and its power. R takes `min()` of an empty vector (`Inf` with a warning), prints "Using soft_power = Inf", and `WGCNA::blockwiseConsensusModules` stops with "power must be between 1 and 50."; the read and the run are in `provenance.md` (last section). Tests: `test_auto_power_errors_when_no_candidate_meets_fit_cutoff`, `test_auto_power_without_a_qualifying_power_is_an_error_not_a_fallback`. `SoftPower::Fixed(p)` still checks only `p > 0` (R also rejects `p > 50`).
- R library: `dev/hdwgcna/r-env/install.R` and `check.R` use `$HDWGCNA_R_LIB`, default `~/.local/share/R/hdwgcna-oracle` (`r-env/README.md`); rebuilt from the pins there, `check.R` exits 0. The generators take `R_LIBS` as before.
- Scale: `benchmarks.md`, section "Scale run": 100k cells, 50 modules, 9 to 10 s plain and 21 s with Harmony (provisional, machine busy), peak 2.4 to 3.4 GiB plain and 2.7 to 3.7 GiB with Harmony; smallest budgets 138,240,000 (plain, 16 threads) and 1,600,000,000 (Harmony); a smaller budget returns the named error.
- gitnexus: `gitnexus analyze` rewrote `AGENTS.md` and `CLAUDE.md` and created `.claude/skills/gitnexus-*` (its default). It has `--skip-agents-md` (skip updating the gitnexus section in `AGENTS.md` and `CLAUDE.md`), `--skip-skills` (skip installing the standard skill files) and `--index-only` (index only, no context files). Use `gitnexus analyze --index-only .` here: with it the status stayed clean. `.gitnexus/`, `.codegraph/` and `.claude/skills/gitnexus-*` are in `.git/info/exclude` of the shared repository (local only, not `.gitignore`; the worktrees share that file). An earlier commit swept the generated edits in by `git add -A` and was amended before any push.

## Review preparation (2026-12-17, evening)

Stacked local branches, none pushed: `feat/hdwgcna-1-engine` (`907a4f67`, on `origin/dev`), `feat/hdwgcna-2-network` (`eeb5dcbd`), `feat/hdwgcna-3-single-cell` (same tree as `feat/hdwgcna`, which keeps the full history). Each branch passed its own gates: methods suite 356, 386 and 386 passed (1 ignored), sc suite 826 passed on the last branch, `cargo check -p bixverse-sc --all-targets` clean on the first two, `cargo fmt --all --check` clean, clippy with nothing in an hdWGCNA file (only `simd.rs` and `milo/de.rs`, which `origin/dev` has too). Docs went with the branch they describe; `provenance.md`, `review.md`, the audits, the tree-cut spec and `r-env` are in the first.

Fresh-context review of the code added on 2026-12-17 (a subagent that read the code and ran probes against `harmony_v2`; it did not run the repository suites). Fixed test-first: `SoftPower::Fixed` accepted powers above 50; a batch label far above the cell count aborted the process in Harmony's allocator (`1 << 40`) or overflowed (`usize::MAX`); a Harmony `k` of 0 panicked; a seed above `u32::MAX` overflowed; a NaN tree-cut `cut_height` silently became the root height; a misleading test comment. Documented, not changed: `max_memory_bytes` is not a bound on the process peak (the `shortcut:` comment and the doc say so); corrected eigengenes carry f32 rounding. Open:
- Breaking public API changes (six `pub` fields removed from `TreeCutParams`, `HdWgcnaParams::soft_power` is now `SoftPower`): decided in the design (section 7, items 1 and 5), but AGENTS.md says to ask the maintainer before removing `pub` items; the branches are unpublished.
- `hdwgcna_scale.rs` recomputes the library's budget formulas (only its `bisect` mode checks them against the library), uses Linux `/proc`, and panics on bad arguments.
- Tests still missing: a second module-seed check beyond "seeds differ", `n_cells = 2` result values (only "does not panic"), a fixed `k` larger than the cell count.
- `Some(HarmonyParamsV2::default())` has `k = 100` and fails on fewer than 100 cells; documented on `BatchCorrection::params`.

## Decisions waiting

Maintainer:
1. Licence posture for the tree cut and the WGCNA_rs spans (`review.md` section 3, `provenance.md`). No conclusion drawn in the record. WGCNA_rs states `GPL-2.0-or-later` and has no LICENSE file.

Thom:
2. The module header line "No dynamicTreeCut source was read" (`dynamic_tree_cut.rs`, top): true of the original work, incomplete as history now (`provenance.md`). **Decided 2026-12-17:** keep the sentence and add one line saying changes from `5434e3f9` onward were made with knowledge of `treeCut.R`.
3. `merge_cut_height` range: was accepted up to 2.0, R rejects values above 1 (`review.md` finding 9). **Decided 2026-12-17:** reject above 1.0, as R does; test at 1.0 (accepted) and just above (rejected). No test, fixture or doc used a value above 1 except the old rejection test at 2.01, now 1.01.
4. Tie order: keep ours (lowest object index; only label numbers differ, documented in `validation.md`) or match R's branch-creation order. **Decided 2026-12-17:** keep ours, unchanged.
5. `calc_tom` is called with `signed = false` where hdWGCNA passes `TOMType = "signed"`. Equivalent for non-negative adjacency and the R fixture matches at 1e-12; **Decided 2026-12-17:** leave `signed = false`; a one-line comment at the call in `hdwgcna.rs` explains why it equals `TOMType = "signed"`.
6. Three stacked PRs and the squash policy, to settle with the maintainer.
7. Rebase plan for when #168 lands (its base is `feat-mc-refactor`, not `dev`; at the 2026-12-17 fetch `origin/feat-mc-refactor` is `b6cca870`, 33 commits ahead of `origin/dev` and containing it; `feat/hdwgcna` and v2 sit on `origin/dev` `75c446c2`). First run `git diff --stat origin/dev...origin/feat-mc-refactor -- crates/bixverse-sc/src/mc_generation crates/bixverse-sc/src/mc_processing` to see whether the meta cell code the hdWGCNA prep and modules use has changed. Result at the 2026-12-17 fetch: 3 files, 4 insertions and 1001 deletions (`mc_generation/cell_aggregation_utils.rs` +4/-5, `mc_processing/hvg_pca.rs` deleted, `mc_processing/mod.rs` -5), so the rebase is not a no-op; whether `hdwgcna_prep.rs` uses the deleted `hvg_pca.rs` is not checked. Then rebase onto #168's target, rerun the methods and sc gates and the clippy check, and rerun `compat-0.15.md`. Which branch hdWGCNA's own PR targets is for Gregor.

## Pending, not done

- Redo the v2 merge after #168 lands, with today's `feat/hdwgcna` commits (`a3306d0c` and later are not on v2); rerun `compat-0.15.md`.
- Benchmark timings (quiet machine; `benchmarks.md`). The regeneration ran on a shared machine.
- Harmony-corrected eigengenes and the PAM stage: not implemented. Harmony is opt-in in hdWGCNA 0.4.13, not its default: `ModuleEigengenes(group.by.vars = NULL, ...)` and `harmonized <- !is.null(group.by.vars)` (`R/ModuleEigengenes.R` 184-201); `ConstructNetwork` passes `pamStage = FALSE`.
- Not run: GPU, atac and large-test suites, other crates' tests, clippy with `mlx`, Windows and macOS, other linkages, the fastcluster tree WGCNA cuts, trees above 150 objects, `main` drift check.

## Proposed PR split

1. Metacells, only if the branch holds anything not already in #167 (unverified; diff against `origin/review-0.15.0` first).
2. The engine: soft power and tree cut on any feature by sample matrix, reusing `calc_tom`.
3. The hdWGCNA single-cell layer (prep, module eigengenes, kME, reassignment, hubs).

## Where things are

Index in `README.md`. Code: `crates/bixverse-methods/src/methods/{hdwgcna,dynamic_tree_cut,module_programmes}.rs`, `crates/bixverse-sc/src/mc_generation/{hdwgcna_prep,hdwgcna_modules}.rs`. Tests: `crates/*/tests/{hdwgcna_*,module_programmes,dtc_random_parity}*.rs` and fixture modules. R environment: `r-env/`; pinned library of this session was a scratch directory, rebuild with `Rscript dev/hdwgcna/r-env/install.R <lib>`. Regeneration: `regen_fixtures.sh`, `regen_real_subsets.sh`, `regen_pending_references.sh`.

## Rules learned

Seurat's `[` resets the RNG, so `ref_*/seed2-4` are copies of seed 1. Run one R job at a time. Generators overwrite fixture modules: run `regen_fixtures.sh`, which restores them. A worktree must sit under `worktrees/` or it builds into its own `target/`. Target directory is `~/.cache/cargo/bixverse` (sccache); never override it.
