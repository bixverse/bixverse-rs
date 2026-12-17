# hdWGCNA: Harmony-corrected module eigengenes and a trimmed parameter surface

Status: approved by Thom on 2026-12-17 with the decisions in section 7; nothing is built. Built test-first in the order: R dumps, Rust eigengene code, parameter trim (no separate plan document). Written on `feat/hdwgcna` at `a49cd3ea`.
Date: 2026-12-17.

## 1. Decided (not reopened here)

- hdWGCNA defaults stay.
- Batch variables are optional on the eigengene step. Correction uses bixverse's `harmony_v2`, unmodified.
- Where bixverse components and R differ, bixverse is trusted.
- Uncorrected eigengenes are kept next to the corrected ones.
- kME and hubs use the corrected eigengenes when they exist, as hdWGCNA does.
- Public parameters: soft power (auto or fixed), min module size, deep split, detect cut height, merge cut height (0 to 1), network type, correlation type, `max_memory_bytes`, number of hubs.
- The six advanced tree-cut `Option<f64>` fields become internal at their current defaults.
- TODO, not built: PAM stage, other linkages, `vars.to.regress`, Gaussian kernel.

## 2. What the reconnaissance found

### 2.1 `harmony_v2` (bixverse-sc, `sc_batch_correction/harmony_v2.rs`, not modified)

- Entry points: `harmony_v2(pca: MatRef<f32>, batch_labels: &[Vec<usize>], params: &HarmonyParamsV2, seed: usize, verbose: usize) -> Result<Mat<f32>, ScErrors>` and `harmony_v2_with_state` (same arguments, also returns the soft assignments `r`, K x N). GPU and MLX twins exist (`harmony_v2_gpu`, `harmony_v2_mlx`); not needed here.
- Input shape: cells x dims, `f32`. Batch labels: one `Vec<usize>` per variable, each of length N, values are level indices. Level construction and length checks are in `create_batch_infos`.
- Several batch variables are supported (`theta` has length 1 or n_variables, broadcast by `broadcast_param`). Zero variables panics (`assert!(n_vars >= 1)`), so the caller must not call it without a batch.
- `HarmonyParamsV2`: `k` (100), `sigma` (`[0.1]`, length 1 or k), `theta` (`[2.0]`), `lambda` (`[1.0]`), `block_size` 0.05, `max_iter_kmeans` 4, `max_iter_harmony` 10, `epsilon_kmeans` 1e-3, `epsilon_harmony` 1e-2, `window_size` 3, `alpha` 0.2, `tau` 0, `batch_proportion_cutoff` 1e-5, `use_dynamic_lambda` true, `kmeans_params` (e-means by default).
- 1-D input: no check rejects `d = 1`, and I did not run it. It would be degenerate: the clustering works on L2-normalised rows (`normalise_rows_into`), so a 1-D row is +1 or -1 and k-means sees two points. The same cosine normalisation is in R's harmony, so R does not do this either (2.2). Do not feed PC1 alone.
- `k` is not checked against N or d. R's default `nclust` is `min(round(N / 30), 100)`; `HarmonyParamsV2::default().k` is a fixed 100.
- Output is the corrected embedding, same shape, input cell order restored. Results depend on `seed` (cell shuffle and k-means initialisation).

### 2.2 How hdWGCNA 0.4.13 computes harmonised eigengenes

From `R/ModuleEigengenes.R` and `R/getters_and_setters.R` of the pinned checkout (`099a331`), and the installed harmony 2.0.5, Seurat 6.0.1 (`r-env/versions.tsv`):

- Opt-in: `harmonized <- !is.null(group.by.vars)`; default `NULL`. It also stops with "Need to run ScaleData ..." unless a `ScaleData` command is in the object history. The Rust side has no Seurat object, so this guard has no counterpart.
- Per module, not joint. `ModuleEigengenes` loops over `levels(modules$module)` (grey included) and calls `ComputeModuleEigengene` for each.
- Matrix: the module's own genes only. The `data` layer of those genes is scaled (`ScaleData`, linear model), then `RunPCA(features = cur_genes, ...)` with Seurat defaults. I confirmed on a 30-gene toy object that `RunPCA` returns 29 PCs (npcs 50 capped at features minus 1); `weight.by.var = TRUE`, so embeddings are `u * d`.
- Harmony input is the whole PCA embedding of that module (all its PCs, all cells), registered as reduction `ME`, then `harmony::RunHarmony(seurat_obj, group.by.vars = ..., reduction.use = "ME", verbose, ...)`. Only column `pc_dim = 1` of the corrected embedding is kept as the eigengene.
- Settings: none passed except `group.by.vars` and `...`, which is forwarded to both `RunPCA` and `RunHarmony`. So harmony 2.0.5 defaults apply: `theta = 2` per variable, `sigma = 0.1`, `lambda` automatic (`NULL`), `nclust = min(round(N/30), 100)`, `max_iter = 10`. Several `group.by.vars` are allowed.
- Sign: the correction flips by `cor(mean data expression of the module, uncorrected PC1)`. The same sign is applied to the corrected PC1 (`pca_cor < 0`), so both eigengenes point the same way.
- Quirk: the "harmonised loadings" stored with `SetMELoadings(harmonized = TRUE)` are the uncorrected PCA loadings (`ha_loadings <- cur_pca@feature.loadings[, pc_dim]`). Loadings do not feed kME, so this matters only if loadings are exposed.
- Storage: `SetMEs(harmonized = FALSE)` keeps `MEs`, `SetMEs(harmonized = TRUE)` keeps `hMEs`. `orderMEs` is applied to each separately, so the two column orders can differ (the existing reference writes `hme_cols.txt` for this reason).
- Downstream: `ModuleConnectivity(harmonized = TRUE)` and `ReassignModules(harmonized = TRUE)` call `GetMEs(harmonized)`, which returns `hMEs` when present and silently falls back to `MEs` otherwise. `GetHubGenes` reads the kME columns of the module table (non-grey modules, `slice_max(kME, n = n_hubs)`), so hubs follow kME.
- Not read: harmony 2.0.5's own k-means initialisation and seeding. Harmony runs are therefore not expected to be bit-reproducible against bixverse; the validation plan measures that (6).

### 2.3 Call paths from `single_cell_module_eigengenes` to kME and hubs

`single_cell_module_eigengenes` (`bixverse-sc/src/mc_generation/hdwgcna_modules.rs:296`) has no caller in the library crates and no binding (`git grep` over `crates` and `python`). Its callers are the example `hdwgcna_zhou_modules.rs:194` and tests. The chain is composed by the caller:

1. `single_cell_module_eigengenes(reader, gene_sets, target_size, scale_max, max_memory_bytes) -> Mat<f64>` (cells x programmes, grey included). Three streaming passes: moments, per-module Gram matrix, projection; only the top eigenvector of each module's Gram matrix is used.
2. The caller selects the rows of the cells of interest (`group.by` / `group_name`) and passes them to `kme_from_store(reader, cells, eigengenes, genes, target_size) -> Mat<f64>` (genes x programmes). No eigengene choice is made inside; it correlates whatever matrix it is given.
3. `reassign_modules(labels, kme)` (`bixverse-methods/src/methods/module_programmes.rs`, `kme` is genes x (1 + programmes), column 0 grey).
4. `hub_genes(labels, kme, n_hubs)` on the reassigned labels; `reset_module_names` is independent of eigengenes.

The bulk network path is separate and has no cells or batches: `construct_network` (`bixverse-methods/src/methods/hdwgcna.rs:425`) calls its private `module_eigengenes` (bulk PC1) in `trim_modules` (line 601) and `merge_modules` (line 690), then `kme_matrix` (line 581). Harmony does not apply there, and the "kME and hubs use corrected eigengenes" rule concerns only the single-cell chain above.

Consequence of 2.2 for step 1: Harmony needs the top `d_m = min(50, m - 1)` PCs of each module (m genes), not only PC1. The Gram matrix already holds all of them (full eigendecomposition instead of the top eigenvector) and pass 3 would emit `d_m` columns per module instead of one. Memory for the embeddings is `8 * n_cells * sum(d_m)` bytes if all modules are held at once.

## 3. Approaches

**A. Optional batch argument on the eigengene function (recommended).** `single_cell_module_eigengenes` takes `batch: Option<&BatchCorrection>` and returns a struct holding the uncorrected matrix and, when a batch was given, the corrected one. A private shared kernel returns the per-module PCs; the plain path keeps only PC1 and does the same work as today.
- For: matches the decision (optional batch variables on the eigengene step), one entry point, the PCs never leave the function, sign convention applied in one place, `max_memory_bytes` can govern the extra embedding memory.
- Against: the function grows an argument and a different return type. It is unreleased (the file was added on this branch), so no compatibility cost.

**B. Separate correction step.** A public function returns per-module PC embeddings (cells x `d_m`, signed); a second function runs `harmony_v2` on each and returns the corrected PC1.
- For: the Harmony step can be tested alone with R's own PCs (useful for validation), and other corrections could reuse the PCs.
- Against: publishes a large intermediate; the sign rule, the PC cap and the seed handling become the caller's job (the places where R and bixverse can silently disagree); a second public function pair to maintain.

**C. Caller runs Harmony on PC1.** Rejected: 1-D input is degenerate (2.1) and differs from hdWGCNA (2.2).

Pick: A (approved), with the kernel split internally so that the Harmony step can be unit-tested on supplied PCs without making it public (the test sits in the same module).

## 4. Public API after the change

Eigengene step (`bixverse-sc`, `mc_generation/hdwgcna_modules.rs`):

```rust
pub struct BatchCorrection<'a> {
    /// One label vector per variable, length n_cells, values are level indices (store cell order).
    pub labels: &'a [Vec<usize>],
    /// Passed through to `harmony_v2` unchanged.
    pub params: Option<HarmonyParamsV2>,
    pub seed: usize,
}

pub struct ModuleEigengenes {
    /// Cells x programmes, as today.
    pub uncorrected: Mat<f64>,
    /// Same shape and column order; `Some` only when a batch was given.
    pub corrected: Option<Mat<f64>>,
}

impl ModuleEigengenes {
    /// What kME and reassignment should use: corrected when present, else uncorrected.
    pub fn for_kme(&self) -> &Mat<f64>;
}

pub fn single_cell_module_eigengenes<S: SingleCellReading>(
    reader: &S,
    gene_sets: &[Vec<usize>],
    target_size: f64,
    scale_max: f64,
    max_memory_bytes: Option<usize>,
    batch: Option<&BatchCorrection<'_>>,
) -> Result<ModuleEigengenes, ScErrors>;
```

Rules inside:
- `d_m = min(50, m - 1)` PCs per module, the cap of Seurat's default; whole embedding goes to `harmony_v2`, cast to `f32` and back; corrected PC1 is the eigengene. A module with `d_m < 2` (fewer than 3 genes) is not corrected: its corrected column equals its uncorrected one and this is reported, not silent. (The threshold is a choice, 7.)
- Sign: the corrected column gets the sign of its module's uncorrected eigengene (same rule as R).
- Seed per module is derived from `batch.seed` and the programme index, so a rerun is reproducible.
- `batch.params.k` defaults to `min(round(N / 30), 100)` with N the number of cells (decision 2); the caller overrides any `HarmonyParamsV2` field, `k` included, so `BatchCorrection.params` is `Option<HarmonyParamsV2>` and `None` means "defaults with that `k`".
- Zero variables or a label vector of the wrong length is an `ScErrors` error before any pass over the cells.
- `max_memory_bytes` also bounds the embedding memory: `8 * n_cells * sum(d_m)` bytes (all modules' PCs at once) above the budget returns an `ScErrors` error naming the budget and the bytes needed (decision 6). Grouping the modules with extra passes is a TODO, marked in code with a `shortcut:` comment.
- Column order stays the order of `gene_sets` for both matrices. R's `orderMEs` reordering is not reproduced; callers match by name.
- Uncorrected output is unchanged: the existing irlba and exact-SVD parity tests must pass untouched.

kME, reassignment and hubs: no signature change. `kme_from_store`, `reassign_modules` and `hub_genes` take a matrix, so the caller passes `me.for_kme()` rows. This replaces R's silent fallback with an explicit choice.

Parameter surface of the network step (`bixverse-methods`, `HdWgcnaParams`; nothing else is public from the network call):

| Kept as decided | Field |
|---|---|
| soft power, fixed, or auto when `None` | `soft_power: Option<u32>` |
| auto-power fit threshold | `scale_free_fit_cut` |
| min module size | `min_module_size` |
| deep split | `deep_split` |
| detect cut height | `detect_cut_height` |
| merge cut height | `merge_cut_height`, 0 to 1 (already enforced, `84a0db21`) |
| network type | `network_type` |
| correlation type | `network_correlation` |
| max memory | `max_memory_bytes` on the eigengene function (already present) |
| number of hubs | `n_hubs` argument of `hub_genes` (already present) |

Internal after the change: `power_range`, `min_power` (constants at today's values) and `soft_power_correlation` (removed; power selection uses `network_correlation`). See decision 1.

The six advanced fields (`max_core_scatter`, `min_gap`, `max_abs_core_scatter`, `min_abs_gap`, `min_split_height`, `min_abs_split_height`) are in `TreeCutParams` (`dynamic_tree_cut.rs:19`), not in `HdWgcnaParams`. `construct_network` already builds `TreeCutParams` with `..TreeCutParams::default()`. They are named only inside `dynamic_tree_cut.rs` (18 lines) and in docs (`review.md`, `similarity-audit.md`); no other crate, example or integration test uses them. The two unit tests in that file that set them are handled as in decision 5. After the change `TreeCutParams` keeps `min_cluster_size`, `deep_split`, `cut_height`. See open choice 5.

## 5. Not built (TODO list, recorded in `coverage.md` when work starts)

PAM stage, linkages other than average, `vars.to.regress`, Gaussian kernel, grouping of modules with extra passes when their PCs exceed `max_memory_bytes`.

## 6. Validation plan

### 6.1 Fixtures

1. Real data with batches, R reference already exists in the work tree: the Zhou 2020 control data (`Zhou_2020_control.rds`, sha256 pinned in `regen_real_subsets.sh`; 11 samples, `C1` to `C12` without `C10`) subsets small (2,052 cells x 500 genes) and medium (5,006 x 1,000). `dev/hdwgcna_phase2_reference.R` already runs `ModuleEigengenes(o, group.by.vars = "Sample")` and writes `mes.f64`, `hmes.f64`, `me_cols.txt`, `hme_cols.txt` (for example `~/Desktop/VarieThom/projects/tmp/hdwgcna-phase2/ref_small/seed1`, `ref_medium/seed1`). Not checked: how many samples and cells per sample each subset keeps; check before relying on it.
2. Missing, must be built: (a) a dump of each module's PCA embedding (`ME` reduction) and Harmony output (all columns) from the R reference, so Harmony can be compared on identical input; (b) a second R run with a different seed, to measure R's own run-to-run spread; (c) a small synthetic fixture with a planted batch effect (LCG-seeded, in the style of `dev/gen_hdwgcna_fixtures.R`: for example 3 modules, 600 cells, 3 batches, a known additive shift along each module's factor), also run through R `RunHarmony` for a reference. (a) and (b) change `dev/hdwgcna_phase2_reference.R` or add a new script; neither is done.

### 6.2 Agreement with R

- Input equivalence first: Rust module PCs against R's `ME` embeddings, PC by PC as `|r|` over cells (signs of PCs beyond the first are arbitrary), and PC1 against R's uncorrected eigengene as already tested (worst 2.6e-14 against irlba).
- Harmony on identical input: feed R's `ME` embedding to `harmony_v2`; per module, Pearson `r` between the corrected PC1 of bixverse and R `hmes` over all cells.
- Noise floor: the same `r` between two R runs with different seeds. Report all three.
- Tolerance: not guessed here. Proposed rule: per module `r(Rust, R) >= r(R, R') - 0.02`, where `r(R, R')` is the measured floor for that module. A provisional absolute gate of `r >= 0.95` applies until the floor is measured. These two numbers are for Thom to approve (open choice 3). Because bixverse is trusted over R, a miss here is reported and examined, and the batch-mixing gate in 6.3 decides.
- Downstream: kME computed from the Rust corrected eigengenes against R's `kME_*` over the INH group (the existing example compares to `modules_kme_reassigned.tsv`): maximum absolute gap and rank agreement; reassigned labels (genes moved, genes differing from R); hub sets, as Jaccard per module and the existing order check. Reported, with the floor from two R runs alongside.

### 6.3 Batch mixing, before and after (the gate that does not depend on R)

Per module, on the eigengene, restricted within cell type so composition differences do not count as batch:
- `eta2_batch`: share of the variance explained by `Sample` after removing the cell-type mean. Gate (changed 2026-12-17, see section 7, item 9): per module, the corrected `eta2_batch` is within 0.02 (absolute) of R's corrected value on the Zhou small and medium dumps, and below the uncorrected value wherever that is above 0.02. The first version of the gate asked for the overall median to at least halve; R itself does not do that on these data.
- `eta2_celltype`: share explained by cell type. Gate: corrected value at least 0.9 of the uncorrected (biology kept).
- Negative control: permute `Sample` within each cell type and run the correction; the corrected eigengene must stay within the run-to-run spread of itself (`r >= 0.95` to the uncorrected), which detects over-correction.
- Synthetic fixture: planted shift recovered, with batch `eta2` below 0.05 after correction and `r >= 0.9` with the planted factor.
- Confounding caveat: `Sample` is a donor here, and donors differ in cell-type composition. Harmony removes between-donor variation in module PCs, real donor biology included. This is an estimand of hdWGCNA's design, not a bug; the doc for the function should say so.

### 6.4 Regression and unit tests

- Uncorrected path unchanged: existing eigengene parity tests pass as they are.
- `batch = None` gives `corrected = None`; zero variables and wrong lengths error; module with `m < 3` handled as specified; same seed gives the same output; `for_kme()` picks the right matrix.
- Run on a quiet machine, one R job at a time, and record package versions and seeds in `validation.md`.

## 7. Decisions on the open choices (Thom, 2026-12-17)

1. Soft power is public as `SoftPower::Auto { scale_free_fit_cut }` or `SoftPower::Fixed(power)` (replaces `soft_power: Option<u32>` plus `scale_free_fit_cut` of section 4). `power_range` and `min_power` become internal at today's values (1 to 10 and 12 to 30 by 2; above 3). `soft_power_correlation` goes: power selection uses `network_correlation`. **Consequence to check:** R's `TestSoftPowers` defaults to `corFnc = 'bicor'` while `ConstructNetwork` defaults to `corType = "pearson"` (`R/SoftPowers.R` 23 and 76, `R/ConstructNetwork.R` 47), and `HdWgcnaParams::default()` has Bicor for the power table and Pearson for the network. After the change the default auto power is chosen on Pearson. The plan measures whether the selected power on the Zhou references changes and stops for a decision if it does.
2. Harmony `k` defaults to `min(round(N / 30), 100)`, as R does; fields of `HarmonyParamsV2` given by the caller override it, `k` included.
3. Validation thresholds of 6.2 and 6.3 approved as proposed.
4. The two missing R dumps (each module's PCA embedding and Harmony output) are regenerated by editing `dev/hdwgcna_phase2_reference.R`. One R job at a time.
5. The six tree-cut override branches are deleted. The two parity harnesses (`dtc_random_parity.R` with the 600-tree test, `dtc_real_tree_parity.R`) pass unchanged. **Correction to section 4:** the six fields are also set by two unit tests inside `dynamic_tree_cut.rs` (`test_cut_height_and_threshold_boundaries_match_oracle`, `test_fewer_merges_below_cut_than_min_cluster_size_gives_no_clusters`, whose R fixture was generated with `maxAbsCoreScatter = 1e6, minAbsGap = 0`). The plan keeps them by moving the resolved thresholds (`TreeCutCriteria`) into an internal entry point that the two tests call; neither loses an assertion.
6. If the modules' PCs exceed `max_memory_bytes`, return an error naming the budget and the bytes needed. Grouping the modules with extra passes goes on the TODO list, with a `shortcut:` comment in the code.
7. R's rules are kept: modules under 3 genes are excluded from Harmony, the PC cap is 50.
8. This file is at `dev/hdwgcna/harmony-design.md`.

9. Gate change (Thom, 2026-12-17). The "median batch share at least halved" gate of 6.3 is replaced by the per-module "within 0.02 of R's corrected share". Reason: R's own correction does not halve the share on these data (median 0.289 to 0.186 on small, 0.272 to 0.143 on medium), and Rust matches R (0.184 and 0.149). `theta` and the other `harmony2` defaults stay as they are, matching R. The two synthetic tests lost their fixed 0.05 cut-off: `test_planted_batch_effect_is_removed` asserts the batch share falls below 0.9 of raw (default settings give 0.163 to 0.132) and the cell-type share keeps 0.9 of raw; `test_small_and_constant_modules_keep_their_uncorrected_eigengene` asserts only `not_corrected` and equality with the uncorrected eigengene.
10. Power selection correlation (decision 1; Thom, 2026-12-17: keep R parity). Evidence: selecting the power with `network_correlation` (Pearson) instead of bicor changes the automatic power on one of the five reference runs: `ref/seed1` gives 7 with Pearson, 8 with bicor, and R chose 8; `ref_small/seed1` and `ref_small_s2` give 12 and 12 either way, `ref_medium/seed1` and `ref_medium_s2` give 8 and 8. Decision: power selection always uses bicor, as R's `TestSoftPowers` does, as a fixed internal choice and not a public setting. `HdWgcnaParams::soft_power` is `SoftPower::Auto { scale_free_fit_cut }` (default 0.8) or `SoftPower::Fixed(power)`; the candidate range (1 to 10, then 12 to 30 by 2) and the lower bound (power above 3) are internal; `soft_power_correlation`, `power_range`, `min_power` and the top-level `scale_free_fit_cut` are gone. Result with the default `Auto` and Pearson `network_correlation`: 8, 12, 12, 8, 8, equal to R on all five (`test_auto_power_matches_r_on_reference_runs` in `hdwgcna_chain.rs`, ignored by default, needs the reference directories).

### Open choices as first asked (kept for the record)

1. Parameter surface: `power_range`, `min_power`, `scale_free_fit_cut` and `soft_power_correlation` are on `HdWgcnaParams` but not in your list. Keep them as part of "soft power (auto)", or make them internal at today's defaults?
2. Harmony `k`: use `HarmonyParamsV2` as given (default 100) or set `k = min(round(N / 30), 100)` as R does when the caller leaves it unset? With a small N, 100 clusters is more than R would use.
3. Approve the validation thresholds in 6.2 and 6.3 (`floor - 0.02` / `0.95`, `eta2` halving, `0.9` biology retention), or give others.
4. Whether the R references in 6.1 (2a, 2b) may be regenerated (R jobs, one at a time) and `dev/hdwgcna_phase2_reference.R` edited.
5. The six tree-cut fields: delete the override branches (they become unreachable once the fields go) or keep them as `pub(crate)`? Deleting is smaller; keeping preserves the option of exposing them again.
6. Memory when all modules' PCs do not fit: group the modules with an extra pass over the cells (proposed), or fail with a clear error that names the budget?
7. Minimum module size for correction (`m >= 3`) and the PC cap of 50 (Seurat's default). Both follow R today; say if bixverse should differ.
8. File location: the request named `docs/superpowers/specs/`, which does not exist in this repository (the hdWGCNA documents are in `dev/hdwgcna/`). I created it as asked; move it if you prefer `dev/hdwgcna/`.

## 8. Not checked

- Whether harmony 2.0.5 and `harmony_v2` agree numerically on identical input (this is what 6.2 measures).
- `harmony_v2` with `d = 1`, and with `k` larger than N, were not run.
- Runtime and memory of per-module Harmony at 50 modules x 100k cells: no measurement; the memory formula in 2.3 is arithmetic only.
- The Zhou subsets' sample counts, and the GPU and MLX twins.
