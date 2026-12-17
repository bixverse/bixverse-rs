# Independent review of the hdWGCNA port

Internal validation by fresh-context agents (2026-12-16). It is not a substitute for maintainer review. Reviewers received the code, the fixture generators and the installed R packages, not my conclusions; they did not edit the repository.

## 1. Correctness review

Scope: `hdwgcna.rs`, `dynamic_tree_cut.rs`, `module_programmes.rs`, `hdwgcna_prep.rs`, `hdwgcna_modules.rs`, tests and generators. Each finding was reproduced by the reviewer through a throwaway crate calling the public API.

| # | Finding | Disposition |
|---|---|---|
| 1 | `hub_genes` returned `Ok([])` for a module when a kME was NaN (`total_cmp` sorts NaN first) | fixed: NaN kME is an error (`check_labels_and_kme`); test `test_invalid_inputs_are_errors_not_panics_or_silent_results` |
| 2 | `reassign_modules` treated a NaN own kME as negative and moved the gene | fixed, same check and test |
| 3 | `order_eigengenes` silently turned a non-finite correlation into distance 1 (R errors) | fixed: non-finite eigengenes are an error; a constant column stays the documented uncorrelated case (`test_constant_eigengene_is_still_ordered`) |
| 4 | `kme_matrix` panicked on a sample-count mismatch | fixed: returns `Result` (signature change, branch unreleased), also refuses non-finite input |
| 5 | `module_gene_sets` panicked on a label beyond `n_programmes` | fixed: returns `Result` |
| 6 | `kme_from_store` accepted duplicate cells although documented as distinct | fixed, `test_kme_rejects_duplicate_cells` |
| 7 | Eigengenes are not bit-identical across thread counts (first value 0.13983733989642055 at 1 thread, 0.1398373398964049 at 8, relative about 1e-14) | documented in the function doc; tests use tolerances |
| 8 | An all-constant module has an eigengene of rounding noise (6.2e-15 at 1 thread, -8.9e-16 at 8) | documented; not changed |
| 9 | `merge_cut_height` accepted up to 2.0; R rejects above 1 (`mergeCloseModules`) and `blockwiseConsensusModules` warns and returns unmerged modules. Rust side at 1.5 not run to completion by the reviewer | fixed 2026-12-17 on the owner's decision: values above 1 are rejected, as in R; test `test_construct_network_merge_cut_height_accepts_one_and_rejects_above` |
| 10 | The agreed memory budget was not in the code | done: `max_memory_bytes: Option<usize>` on `single_cell_module_eigengenes` (error before any cell is read; estimate `8 * sum(m^2)` per rayon thread), `test_memory_budget_refuses_oversized_modules` |

Also fixed before the review, from the known defect: a NaN or infinite eigengene or a non-positive `target_size` or `scale_max` returned NaN output silently (`test_kme_rejects_non_finite_eigengenes`, `test_non_positive_or_non_finite_scales_are_rejected`); `scale_max = +inf` stays valid (it disables clipping). Mutations of the new guards (eigengene finiteness in `kme_from_store`, `target_size`, budget, duplicate cells, kME finiteness) each make a test fail.

Checked by the reviewer and clean: out-of-range or duplicate genes and cells, one cell, all-zero cells, empty gene sets, `u32::MAX` counts, a constant eigengene giving kME 0, a 1e9 offset giving r = 1, empty labels, Spearman ties against R `cor` to 12 digits.

Not reviewed (no claim either way): `dynamic_tree_cut.rs`, `hdwgcna_prep.rs`, the metacell code, bicor against `WGCNA::bicor`, `construct_network` on tied singular values and at extreme scales, automatic power selection against `pickSoftThreshold` on the reviewer's synthetic data (Rust returned "no power meets the cut"; R was not run on it). Parity tests cover these paths on the fixtures, which is a weaker statement.

## 2. WGCNA_rs similarity review

Question: do the token matches of `similarity_audit.py` indicate copied structure? Reviewer read both Rust files, `treeCut.R` `cutreeHybrid` and the head of the WGCNA_rs file. It did not run the tool; token positions were taken from the tsv. It did not read the full bodies of `cutree_hybrid` (about lines 251 to 720) or the structure of `treeCut.R`'s main loop beyond grep hits.

| Pair | Where | Classification | Residual doubt |
|---|---|---|---|
| `dynamic_tree_cut.rs` vs WGCNA_rs `dynamic_tree_cut.rs` (raw 58, abstract 83) | the `TreeCutParams` declaration, derive and `Default` impl | public parameter names and defaults of `cutreeHybrid` (API convention), derive and impl boilerplate | the fields differ in order, types (`u8` vs `u32`), PAM fields are absent here, doc comments are independently worded, and the algorithm bodies are structured differently (WGCNA_rs mirrors R's `Branch` records and `Hclust` merge conventions; this code uses `Branch::{Basic, Composite}` with `absorb` and `finish`, a `classify` closure and `resolve_criteria`). One thing a token tool cannot settle: the core-size rule (`base = n/2 (+1)`, `core = int(base + sqrt(size - base))`) is arithmetically identical to `treeCut.R`, including the `+1` offset and the `<` boundary. Probes `dev/probes/dtc_exp11_core_size.R` and `dtc_exp3_coresize.R` exist and the rule is observable from them, but they were first committed in the same commit as the first implementation (`fbd7c56f`, 2026-12-14), so history cannot show which came first. |
| `dynamic_tree_cut.rs` vs WGCNA_rs `permutation.rs` (abstract 51, raw shorter) | derive plus a `pub name: Type,` field list | syntax-dominated match once identifiers are collapsed; no shared logic, constants, comments or step order | negligible |
| `hdwgcna.rs` vs WGCNA_rs `consensus_modules.rs` (abstract 64) | `HdWgcnaParams` against a 20-field parameter struct | API convention (`deepSplit`, `minModuleSize`, `mergeCutHeight`) and syntax | field sets and defaults not diffed |
| `hdwgcna_prep.rs` vs WGCNA_rs `consensus_modules.rs`, `consensus_tom.rs` (abstract 47) | near the top of the file | not read by the reviewer; likely a struct and derive pattern | unchecked |
| `hdwgcna.rs` vs WGCNA_rs `dynamic_tree_cut.rs` (abstract 50, token 2997) | deep in `hdwgcna.rs` | not read | unchecked |

Evidence supports: the flagged overlaps are in declarations (parameter structs, derives) that follow the R interface and in syntax patterns, and no copied algorithm structure was found in the parts read. It does not show: that the exact core-size and tie rules came from the probes rather than from the R source (a self-attestation in the module header; the spec of published prose is now in `dynamictreecut-spec.md`); nor does it cover the unread bodies. Not a licensing determination, which remains with the maintainer.

The module header of `dynamic_tree_cut.rs` pointed at `docs/provenance/...`, which was never in the repository. It now points at `dev/hdwgcna/`.

## 3. Tree-cut provenance review against WGCNA_rs (side by side)

Date 2026-12-16. Scope: `dynamic_tree_cut.rs` against WGCNA_rs `cutree_hybrid` and everything it calls, plus the three pairs section 2 left unread. Method: one fresh-context subagent (it was given paths and questions, not section 2's classifications, and did not read `dev/hdwgcna/` except the docstring of `similarity_audit.py`, which it ran with `python3 -I`). It read both files side by side and ran a span lister built on the audit tool's own tokenizer. I spot-checked these claims against the source: the span lines of rows 1 and 3, the `round` difference, the early exit in R and WGCNA_rs and its absence here, and the licence facts. The rest is the subagent's reading and is not independently re-verified. No code was changed. Not a licensing determination, which remains with the maintainer.

Abbreviations: OURS `crates/bixverse-methods/src/methods/dynamic_tree_cut.rs` (550 lines); RS `references/hdwgcna/WGCNA_rs/crates/wgcna-stats/src/dynamic_tree_cut.rs` (1471 lines, commit `3cfc2cac8dbe2b4e45c595f6a90c3c2a30d680d0`); R `references/hdwgcna/dynamicTreeCut` 1.63-1 (`R/treeCut.R`, `man/cutreeHybrid.Rd` = Rd-H, `man/cutreeDynamic.Rd` = Rd-D).

Counting: comments stripped; a string, identifier, number or multi-character operator is one token, every other non-space character is one token. The abstract view maps identifiers and keywords to `I` and numbers to `N`, so an abstract span means the same token shape, not renamed identifiers.

### (a) Matching spans of about 18 tokens or more (OURS against RS)

| # | Tokens | OURS | RS | Text |
|---|---|---|---|---|
| 1 | 58 | 24-40 | 31-41 | `: Option<f64>, pub max_core_scatter: Option<f64>, pub min_gap: Option<f64>, pub max_abs_core_scatter: Option<f64>, pub min_abs_gap: Option<f64>, pub min_split_height: Option<f64>, pub min_abs_split_height: Option<f64>, } impl Default for` |
| 2 | 37 | 45-57 | 51-69 | `: None, max_core_scatter: None, min_gap: None, max_abs_core_scatter: None, min_abs_gap: None, min_split_height: None, min_abs_split_height: None, } } } #[derive(Debug, Clone` |
| 3 | 19 | 73 | 275 | `: [f64; 5] = [0.64, 0.73, 0.82, 0.91, 0.95];` (preceded by `const DEEP_SPLIT_CORE_SCATTER` in OURS and `let def_mcs` in RS) |

Rows 1 and 2 cover the same six `Option<f64>` advanced fields in the same order, then the `Default` initialisers. Both sides start after a different preceding field. These six names, their order and `NULL` defaults are also R's usage block (Rd-H lines 13, 16-19; `treeCut.R` 202-208), and the five preset values are in `treeCut.R` 328. The code cannot show which source was used. There is no raw span of 18 tokens or more in any function body. Abstract-only matches (83, 49, 39, 29, 25, 24 and 18-27 tokens) are runs of `pub I: I,` field lines, `I: None,` initialisers and loop boilerplate; all of them are shape only. The 25 and 21 token rows are OURS `TreeCutCriteria` (60-68) against RS `CutreeHybridParams` (16-27).

### (b) Rules that agree with R, and where each is defined

(1) R documentation, (2) R source only, (3) only visible in WGCNA_rs code, (4) not stated anywhere read.

| Rule | OURS | R doc | R source | RS | Defined in |
|---|---|---|---|---|---|
| Names and order of the six advanced parameters; `None` for `NULL` | 24-37, 45-51 | Rd-H 13-19 | `treeCut.R` 205-208 | 31-38, 51-57 | (1), (2). OURS puts `min_cluster_size`, `deep_split`, `cut_height` in another order than R; RS keeps R's. |
| Defaults `min_cluster_size` 20, `deep_split` 1 | 43-44 | Rd-H 13 | 202 | 45-46 | (1), (2) |
| `deep_split` range 0 to 4 | 88-91 (error) | Rd-H 47 | 334-338 | 288-293 (`assert!`) | (1) for the range; the internal 1 to 5 shift is (2) |
| Presets 0.64, 0.73, 0.82, 0.91, 0.95 | 73 | not stated; Rd-H 165 says the function returns `mergeCriteria`, so the values are observable in R output | 328 | 275 | (2). OURS line 71-72 says the values are those the package reports. Whether it used that output cannot be decided from the code. |
| Default min gap `0.75 * (1 - x)` | 74, 108 | not stated | 329 `(1-defMCS)*3/4` | 276-282 | (2). Bit-identical in f64 for all five presets (checked by the subagent). |
| Reference height = 5th percentile | 78-81, 95 | "5th percentile" prose (Rd-H 53, 55, 148), formula not fixed | 251-254 `round(nMerge*0.05)`, floor 1 | 302-305 | prose in (1), exact rank rule (2) |
| Tie rule in that rank | `round_ties_even()` (79) | not stated | R `round()`, half to even (from the subagent's knowledge of R, not from these files) | Rust `round()`, half away from zero (304) | (2). The two Rust sides differ where `nMerge * 0.05` is exactly .5, for example `nMerge` 50 (2.5): R and OURS give 2, RS gives 3. |
| Default cut height `0.99 * (max - ref) + ref` | 97-100 | Rd-D 41-43 | 258 | 316-317 | (1) for the shape, (2) for the exact rank |
| Given cut height capped at the maximum height | 99 | not stated (Rd-D 40 is weaker) | 264 | 307-314 | (2) |
| Absolute thresholds from relative ones; absolute overrides relative | 103-111 | Rd-H 146-148 (scatter, gap formulas), Rd-H 59, Rd-D 71 (override); the `minSplitHeight` formula is prose only (Rd-H 63-66) | 346-356 | 323-333 | (1) for scatter and gap and the override; `minSplitHeight` formula (2) |
| Core size `as.integer(base + sqrt(size - base))`, `base = minClusterSize/2 + 1`, else `size` | inline in the `core_scatter` closure, 191-197 (a different but algebraically equal form, verified for `min_cluster_size` 1..200 and size 2..1999, 0 mismatches); comment at 184 | not stated | 141-148 | `core_size` 169-176 (same expression as R) | (2) for R, (3) for RS. The `treeCut.R` changelog (90-91) describes an older formula that line 143 supersedes. |
| Core = first `core_size` members in absorption order | 198 | not stated | 461, 661, 684 | 623 | (2) |
| Core scatter = mean pairwise distance over the core | 199-209 (pair sum); `+inf` for core size 0 or 1 (200-202) | not stated | 463, 470, 662 (colSums form) | `compute_core_avg_dist` 723-737; `0.0` for size 0 or 1 | (2). Mathematically equal forms. The three sides differ for core size 0 or 1; R's downstream behaviour not checked. |
| Cluster test strict (`scatter < maxAbs`, `gap > minAbsGap`), size `>=` minimum | `classify` 213-221, final pass 274; comment at 212 | not stated | 663-665 | 626-629 | (2) |
| Merge test boundaries | `classify` 219, 248 | not stated | 479-483, 492-496 | 447-453, 468-474 | (2), equivalent boundaries |
| Merges with height `<=` cut are processed | 229 | not stated | 388 | 359 | (2) |
| Size tie when two open branches merge | 245, comment 244 | not stated | 436 `rank(sizes, ties.method="first")` | 418-427 | (2) |
| Final label order | `sort_by_key((Reverse(len), min object index))`, 281-286, doc 162-163 | not stated | 926, 932 `rank(-Sizes, ties.method="first")`, levels in branch creation order (675-686) | `relabel_by_size` 1215, 1226 (size descending, label ascending) | (2). OURS breaks ties by lowest object index, R by creation order; equivalence for all trees is not established. |
| Early exit: fewer than `minClusterSize` merges at or below the cut returns all zeros | no such check found (`min_cluster_size` is used at 20, 43, 191, 214 only) | not stated | 270-276 | 336-339 | (2). **Behavioural difference, not tested by the subagent**: with exactly `min_cluster_size - 1` merges below the cut a branch of `min_cluster_size` objects can form here while R returns all zeros. Whether the fixtures exercise it is unchecked. |

Constants and rules present in the R source and both Rust files but in no `.Rd`: the five presets, the 0.75 gap factor, the exact reference-merge rank, core size, tie handling and the strict and non-strict boundaries. OURS's module header says no dynamicTreeCut source was read, and the subagent did not read `dev/hdwgcna/` to test that.

### (c) Shared structure beyond the parameter struct

- Helpers. R: `.CoreSize` (141), `.CoreScatter` (154, not called; the code inlines it at 463, 470, 662), `.interpolate` (172), the rest inline. RS: `core_size` 169, `interpolate` 179, `compute_core_avg_dist` 723, `relabel_by_size` ~1190, `cutree_dynamic` 1255, `cutree_at_height` 95, the PAM helpers (`pam_medoids`, `pam_average`, `mean_dist_to_clusters`, `single_point_dist_to_clusters`). OURS: `lower_quantile` 78, `resolve_criteria` 84, `TreeCutCriteria` 56-69, a `core_scatter` closure with core size inline, a `classify` closure 213-221, `Branch::{absorb, finish, len}`; relabelling is inline (280-292); no dispatcher, no PAM.
- Branch record. R: parallel `branch.*` vectors. RS: a `Branch` struct of about 14 fields (196-238: `is_basic`, `is_top_basic`, `fail_size`, `attach_height`, `merging_heights`, `singletons`, `basic_clusters`) and 5-element `smaller_scores`/`larger_scores` arrays with `do_merge` and `smaller_fail_size` flags. OURS: `enum Branch { Basic(Vec<usize>), Composite(usize) }` (121-150) plus `enum Node { Leaf, Open(Branch) }` (152-155), no per-branch attach height.
- Shared by all three: the loop over merges in height order, the three cases (leaf with leaf, leaf with branch, branch with branch), a final pass over surviving branches.
- OURS and R share, RS does not: doc comments for the absolute fields echo the Rd "If given, overrides" wording (OURS 29-37, Rd-H 59, 62, 68-69); OURS's `cut_height` doc (line 23) is close to Rd-D 40-43, where RS follows `treeCut.R` 262 ("99% of the (truncated) height range"); the `deep_split` doc echoes Rd-H 47-48.
- OURS and RS share, R does not: snake_case field names, the `Option<f64>`/`None` encoding of `NULL`, an integer type for `deep_split` (`u8` in OURS, `u32` in RS), and span 3.
- Different in all three: dendrogram input (R merge matrix with negative leaves; RS `Hclust{merge, height, order}` in R's convention; OURS SciPy-style `LinkageStep` with leaves `0..n`), distance input (full matrix, row-major `&[f64]`, condensed vector), errors (`stop()`, `panic!`/`assert!`, `Result<_, MethodsErrors>`).
- Naming: "absorb", "classify", "finish" occur 0 times in R and in RS; "attach" occurs 7 times in R, 10 in RS and 2 in OURS. R has the typos "percetile" (Rd-H 145) and "dendorgram" (Rd-D 39); neither Rust file has them, so there are no shared typos. No sentence is shared between OURS's and RS's comments.
- Headers. RS lines 3-5: "This is a Rust port of the R `dynamicTreeCut` package, specifically the `cutreeHybrid` function from `treeCut.R` and the `cutreeDynamic` dispatcher from `cutreeWrapper.R`." OURS lines 1-9 state an independent implementation from published prose and black-box probes, "not a strict clean-room".

### (d) WGCNA_rs licence (commit `3cfc2cac8dbe2b4e45c595f6a90c3c2a30d680d0`, remote `https://github.com/AI4S-YB/WGCNA_rs.git`)

- LICENSE file: none. `find` for `LICEN*`, `COPYING*`, `NOTICE*`, `COPYRIGHT*`, `UNLICENSE*` printed nothing, and `git ls-files | grep -iE 'licen|copying|notice|copyright'` printed nothing.
- Root `Cargo.toml` line 16, in `[workspace.package]`: `license = "GPL-2.0-or-later"`. Each of the seven member crates has `license.workspace = true` at line 6.
- `README.md` lines 214-216: "## License" then "GPL-2.0-or-later, matching the upstream R WGCNA package." Lines 218-226, "## Attribution": "Ports the algorithms from:" with WGCNA (Langfelder & Horvath, 2008), fastcluster (Müllner, 2013) and dynamicTreeCut (Langfelder, Zhang & Horvath), each with its CRAN URL.
- Source headers: none of `dynamic_tree_cut.rs`, `lib.rs`, `hclust.rs`, `consensus_modules.rs`, `consensus_tom.rs` carries a licence, copyright or SPDX line.
- For reference, `references/hdwgcna/dynamicTreeCut/DESCRIPTION` line 11: `License: GPL (>= 2)`.

### (e) The three pairs not read in section 2

1. `HdWgcnaParams` (`hdwgcna.rs` 58-94, 11 fields) against `ConsensusModuleParams` (`consensus_modules.rs` 27-83, 17 fields, not the 20 section 2 assumed) and `BlockwiseParams` (`module_detection.rs` 21-68, 12 fields). Four names are shared as snake_case forms of the R arguments: `min_module_size`, `deep_split`, `detect_cut_height`, `merge_cut_height`. Order differs (OURS `min_module_size`, `deep_split`; RS `deep_split`, `min_module_size`). Defaults differ: OURS 50 / 4 / 0.995 / 0.2 against RS 20 / 2 / 0.995 / 0.15, and types differ (`u8`, `u32`). OURS's defaults equal the hdWGCNA R defaults (`references/hdwgcna/hdWGCNA/R/ConstructNetwork.R` line 50: `deepSplit = 4`, `detectCutHeight = 0.995`, `minModuleSize = 50`, `mergeCutHeight = 0.2`), and the power range and 0.8 fit cut match `SoftPowers.R` 21 and `ConstructNetwork.R` 108. The tool reports abstract matches only (64, 53, 41, 37 and 38 tokens), no raw span of 18 tokens. The 38-token match is the pairwise-distance loop (`hdwgcna.rs` 543-546, RS 217-220), generic boilerplate.
2. `hdwgcna_prep.rs` against `consensus_modules.rs` and `consensus_tom.rs`. The tool's match (abstract, start about line 21) is the `MetacellParams` struct (19-45: `k`, `max_shared`, `min_cells`, `target_metacells`, `max_iter`, `seed`, then `impl Default`) against RS's unrelated parameter structs (`consensus_modules.rs` 51-67, `consensus_tom.rs` 31-47). No identifier, value or comment is shared; no raw span of 18 tokens. Shape match only. `MetacellParams` line 17 says "named as in `MetacellsByGroups`", which points at hdWGCNA R and was not checked further.
3. `hdwgcna.rs` near token 3343 (about line 799) against RS `dynamic_tree_cut.rs`. The one raw 18-token match is the test-module opener: `} } #[cfg(test)] mod tests { use super::*; use` at `hdwgcna.rs` 798-805 and RS 1270-1280. Boilerplate. The union-find helpers (`hdwgcna.rs` 741-766) against RS `cutree_at_height` (95-162) share nothing in names, comments or structure (OURS: free functions, two-pass compression; RS: nested `fn find` with path halving). Section 2's "token 2997" row is a different offset from this match; the subagent resolved the tool's reported position, not that number.

### Not read or only skimmed

`dev/hdwgcna/` (spec, provenance, probes): not read by the subagent, so the claims in OURS's header are untested here. RS PAM helpers (740-1180): skimmed, compared only through the tool; OURS has no PAM stage. RS `hclust.rs` and `consensus_calc.rs`: not read; `module_detection.rs` lines 1-110, `consensus_modules.rs` before line 200, `consensus_tom.rs` the top 60 lines. `treeCut.R`: lines 141-182, 196-213, 249-266, 270-276, 324-360, 386-540, 560-700, 896-955 read; the PAM section 700-915 and external splits were not read in full. `cutreeDynamic.R` and `cutreeWrapper.R`: grepped only. R was not run, so the claims about R's `round()` and `rank(..., ties.method = "first")` rest on the R source and general knowledge of R.

Open questions the review did not settle: whether OURS's tie order is equivalent to R's for all trees, whether the missing early exit changes any fixture result, R's behaviour for core size 0 or 1, and which source (R output, R source or WGCNA_rs) the preset values and exact rank rules came from.
