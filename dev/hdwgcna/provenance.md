# hdWGCNA provenance and licensing

Bixverse is MIT. WGCNA, dynamicTreeCut, hdWGCNA, py-hdWGCNA and WGCNA_rs are GPL. This is a disclosure of what the Rust code was derived from and what its authors read. It does not claim a clean-room process. Licence approval is the maintainer's decision. Companion documents: `similarity-audit.md`, `r-env/versions.tsv`.

## References (read-only checkouts under `references/hdwgcna/`, outside any repository)

| Reference | Revision | Licence | Used as |
|---|---|---|---|
| hdWGCNA | `099a331`, DESCRIPTION 0.4.13 | GPL-3.0 | black-box oracle (installed from this checkout) and read for call arguments |
| WGCNA (CRAN mirror) | `61a2a7d`, 1.74 | GPL-2.0+ | black-box oracle; installed source of some functions read (below) |
| dynamicTreeCut (CRAN mirror) | `de1f3f3`, 1.63-1 | GPL-2.0+ | black-box oracle only |
| fastcluster | 1.3.0 (CRAN) | `FreeBSD \| GPL-2 \| file LICENSE` (DESCRIPTION; permissive terms in the installed `LICENSE`, copyright Daniel Muellner and Google Inc.) | black-box oracle for `hclust`; no code ported (the linkage is Bixverse core `linkage`) |
| py-hdWGCNA (omicverse) | `c7abb62` | GPL-3.0 | similarity audit only |
| WGCNA_rs | `3cfc2ca`, v1.74.3 | GPL-2.0-or-later | similarity audit only |

## Exposure by component

Levels: `black box` (outputs only), `consulted` (parameter names, defaults, call arguments or symbol locations), `read` (function body read by the implementer). Dated 2026-12-16; derived from the session record, not from a log of every file opened.

| Rust | Reference function | Exposure | Pinned by |
|---|---|---|---|
| `hdwgcna.rs`: soft power table, scale-free fit | `pickSoftThreshold`, `scaleFreeFitIndex` | black box, documented definition | `hdwgcna_softpower_fixtures`, `hdwgcna_fixtures` |
| `hdwgcna.rs`: bicor, zero-MAD fallback | `bicor` | black box experiments | `hdwgcna_fixtures` |
| `hdwgcna.rs`: network construction | hdWGCNA `ConstructNetwork.R`, `SoftPowers.R` | consulted (parameter defaults, call arguments) | `hdwgcna_chain_fixtures` |
| `hdwgcna.rs`: module merge and trimming | `mergeCloseModules`, `moduleMergeUsingKME` | black box | `hdwgcna_trimming_fixtures` |
| `dynamic_tree_cut.rs` | `cutreeHybrid` | published prose (Langfelder 2008) plus experiments `dev/probes/dtc_*`; implementer not isolated from earlier WGCNA symbol searches | `dynamictreecut_fixtures`, 90 stage-1 partitions |
| `hdwgcna_prep.rs` | hdWGCNA gene selection, metacells, `SetDatExpr` | black box against the installed package; call arguments consulted | `hdwgcna_prep_fixtures` |
| `module_programmes.rs`: `order_eigengenes` | `orderMEs`, `.clustOrder` | read (installed source) | `module_programmes_fixtures` |
| `module_programmes.rs`: `reassign_modules`, `hub_genes`, `reset_module_names` | `ReassignModules`, `GetHubGenes`, `ResetModuleNames` | read (installed source) | `module_programmes_fixtures` |
| `module_programmes.rs`: `kme_matrix` | `ModuleConnectivity` | read (installed source) | `module_programmes_fixtures`, `hdwgcna_modules_fixtures` |
| `hdwgcna_modules.rs` | `ModuleEigengenes`, `ComputeModuleEigengene`, Seurat `ScaleData` | read (installed source of the first two); the streaming sparse kernel is original | `hdwgcna_modules_fixtures`, real subsets |
| `hdwgcna_meta_cells.rs` | pre-existing upstream code | not ours | n/a |

Phase 2B reading was not recorded in the earlier provenance document; this table is its correction.

## Independence and similarity

Reading a GPL function body before writing a numerically identical function is the exposure that matters. For the rows marked `read`, the implementations are one-line-per-rule label operations whose behaviour is fixed by the fixtures; the streaming eigengene and kME kernels have no counterpart in the references (the references densify). `similarity-audit.md` reports no raw run above 18 tokens against any R, C or Python source, and a 58-token raw run against `WGCNA_rs` that is a parameter declaration.

Not done: a strict clean-room re-implementation. Open for the maintainer: whether the `read` rows are acceptable under MIT, or should be re-derived by an implementer who has not seen the source.

## Datasets and oracles

R 4.6.2 with the pinned set in `r-env/versions.tsv` (`check.R` verifies it, `install.R` builds it). Zhou 2020 control dataset: `~/.cache/bixverse-data/hdwgcna/Zhou_2020_control.rds`, 568,407,993 bytes, sha256 `b270f152b0b7c8a3d0c1788643318c4a5a1233599a70d87e19d9b190edaa6627`. The original download URL was not recorded.

## Published references

Langfelder, Zhang, Horvath 2008, Bioinformatics 24(5):719-720. Langfelder and Horvath 2008, BMC Bioinformatics 9:559. Hao et al. 2021 (Seurat) for the scaling definition; Morabito et al. 2023 (hdWGCNA), Cell Reports Methods.

## Tree-cut sources read after the original implementation

Added 2026-12-16. The review recorded in `review.md` section 3 (commit `5434e3f9`) read `references/hdwgcna/dynamicTreeCut/R/treeCut.R` (and, in part, `cutreeDynamic.R`, `cutreeWrapper.R` and the `.Rd` files) and the whole of WGCNA_rs `crates/wgcna-stats/src/dynamic_tree_cut.rs` (`3cfc2ca`), side by side with `dynamic_tree_cut.rs`. The early-exit fix to `dynamic_tree_cut.rs` and the random-tree parity test that followed were therefore written with knowledge of R's source: the early exit is `treeCut.R` lines 270-276 (`nMergeBelowCut`), which the review found missing. The `dynamic_tree_cut.rs` row of the exposure table above describes the original implementation only.

What this file recorded before that review, quoted unchanged:

- Reference table, dynamicTreeCut row: "black-box oracle only".
- Exposure table, `dynamic_tree_cut.rs` row: "published prose (Langfelder 2008) plus experiments `dev/probes/dtc_*`; implementer not isolated from earlier WGCNA symbol searches".
- Preamble to the exposure table: "Dated 2026-12-16; derived from the session record, not from a log of every file opened."
- After the table: "Phase 2B reading was not recorded in the earlier provenance document; this table is its correction." (The Phase 2B rows are `module_programmes.rs` and `hdwgcna_modules.rs`; the tree-cut row is not among them and this sentence says nothing about `treeCut.R`.)
- Module header of `dynamic_tree_cut.rs`: "This is not a strict clean-room: the implementer was not context-isolated from the repository. No dynamicTreeCut source was read".
- WGCNA_rs row: "similarity audit only".

## Index exposure: gitnexus and codegraph (2026-12-17)

Facts only, from file times, `git log` author dates and the Claude Code session logs in `~/.claude/projects/` for this workspace. No conclusion is drawn here. Times are Europe/Brussels (UTC+1); the logs store UTC and are converted.

### Repositories indexed

| Repository | Commit | gitnexus index (`.gitnexus`, last modified) | codegraph (`.codegraph` created, last modified) |
|---|---|---|---|
| hdWGCNA | `099a331` | 2026-12-15 15:27:12 | 2026-12-14 14:52:53, 2026-12-15 15:27:02 |
| py-hdWGCNA | `c7abb62` | 2026-12-15 15:27:24 | 2026-12-14 14:53:17, 2026-12-15 15:27:13 |
| WGCNA_rs | `3cfc2ca` | 2026-12-15 15:27:33 | 2026-12-14 14:54:15, 2026-12-15 15:27:24 |
| dynamicTreeCut | `de1f3f3` | 2026-12-15 15:27:38 | 2026-12-14 14:54:15, 2026-12-15 15:27:33 |

- R WGCNA (`61a2a7d`, 1.74) is on disk at `references/hdwgcna/WGCNA` and is not in `gitnexus list`. It has a codegraph index (created 2026-12-14 14:54:15, last modified 14:54:41; 76 files, 786 nodes when queried on 2026-12-14).
- The codegraph indexes of all five checkouts were created on 2026-12-14 between 14:52 and 14:55, before the first commit on `feat/hdwgcna` that touches the five hdWGCNA source files (`7838b9a6`, 2026-12-14 15:39:11).
- The times above are directory modification times, not logs of when each index run finished.

### Commits touching the hdWGCNA source files

Files: `dynamic_tree_cut.rs`, `hdwgcna.rs`, `module_programmes.rs` (all `crates/bixverse-methods/src/methods/`), `hdwgcna_modules.rs`, `hdwgcna_prep.rs` (`crates/bixverse-sc/src/mc_generation/`). 30 commits on `feat/hdwgcna`, by author date.

Before 2026-12-15 15:27 (12): `7838b9a6` 12-14 15:39, `16c2ec26` 12-14 15:58, `23b3113b` 12-14 16:11, `fafc3fb6` 12-14 17:30, `2148d169` 12-14 17:34, `fbd7c56f` 12-14 17:47, `3ed1229c` 12-15 11:52, `282244e3` 12-15 12:24, `87a42eaf` 12-15 12:32, `8ac47394` 12-15 14:14, `80b73c63` 12-15 14:56, `0ed8bad8` 12-15 14:58.

After 2026-12-15 15:27 (18): `dd7ec9f0` 12-15 16:00, `929e2332` 12-15 16:07, `fb1d8543` 12-15 16:31, `ad6bb9c1` 12-16 12:11, `d4c4b78d` 12-16 12:30, `d027793c` 12-16 12:45, `085b62df` 12-16 12:57, `9d44a0e0` 12-16 12:58, `5d433559` 12-16 13:02, `dfdc4c5a` 12-16 13:10, `b61aa89e` 12-16 15:11, `ad1f1635` 12-16 15:48, `aec4c70f` 12-16 15:49, `a3306d0c` 12-16 17:20, `2af352b8` 12-16 17:23, `e54ed772` 12-17 09:29, `84a0db21` 12-17 09:30, `ed7eb317` 12-17 09:30.

`module_programmes.rs` has 5 commits, all after the index time (`d4c4b78d`, `d027793c`, `9d44a0e0`, `dfdc4c5a`, `ad1f1635`). `5434e3f9` (tree-cut review, 12-16 17:02) touches only documents and is not in the list.

### What the logs show

- No `tool_use` named `mcp__gitnexus*` or `mcp__codegraph*` appears in any session log of this workspace (searched including subagent logs). There is no `.mcp.json` in the workspace or this worktree, and `~/.claude.json` and `~/.claude/settings.json` do not contain `gitnexus` or `codegraph`. The logs do not record which MCP servers were loaded in a session, so whether a gitnexus MCP server was available is not shown.
- gitnexus was used through its command line (Bash). The only `gitnexus` query commands in the logs from 2026-12-14 onward (excluding this session's own searches of the logs) are two runs of `gitnexus impact calc_tom` on 2026-12-14 16:25:56Z (17:25:56), one with `--repo bixverse-rs` (it returned an ambiguity error naming two registered `bixverse-rs` paths) and one with `--repo` set to the path of `core/bixverse-rs`, plus `gitnexus impact --help`. The rest are `list`, `analyze` and `group sync`. No `gitnexus query`, `context` or `cypher` call, and no call against a reference checkout, is in the logs; after the 2026-12-15 15:27 index the only gitnexus calls are `list` and `analyze` runs.
- codegraph was queried through its command line on 2026-12-14 at 16:25:58Z (17:25:58 local): `codegraph query` for `TOMsimilarity`, `moduleEigengenes` and `mergeCloseModules` in `references/hdwgcna/WGCNA`; the results listed `src/networkFunctions.c:408`, `R/blockwiseModulesC.R:115` and `R/Functions.R:31`. That is before `fafc3fb6` (17:30) and after `16c2ec26`.
- The logs also show direct `Read` and shell calls (`cat`, `grep`, `sed`) on paths under `references/hdwgcna/` for `hdWGCNA`, `WGCNA`, `WGCNA_rs`, `dynamicTreeCut` and `py-hdWGCNA` in sessions from 2026-12-14 to 2026-12-17. The logs list the paths, not what was read; the reading that this file records is in the sections above.
- Not checked: gitnexus MCP or CLI use outside `~/.claude/projects/` for this workspace, terminal history outside Claude Code, and any index served to a session by a hook.

## Access log: every reference access in the Claude Code logs, 2026-12-14 onward (added 2026-12-17)

Facts only. The table lists accesses to `references/hdwgcna/` recorded in the Claude Code session logs of this workspace (`~/.claude/projects/-home-thom-Desktop-VarieThom-projects-bixverse-project/`, main sessions and `subagents/`), from 2026-12-14 00:00 (UTC+1) to the end of the logs on 2026-12-17 09:46. Times are Europe/Brussels. The "Next commit" column is the first commit on `feat/hdwgcna`, by author date at or after the access, that touches `dynamic_tree_cut.rs`, `hdwgcna.rs`, `module_programmes.rs`, `hdwgcna_modules.rs` or `hdwgcna_prep.rs`; `none yet` means no such commit after the access. It marks order only. It does not say the commit used what was accessed.

### How the table was built, and its limits

- Source: every `tool_use` of `Bash`, `Read`, `Grep` and `Glob` in 36 log files (24 of them hold calls after the cut), tool calls de-duplicated by id. Unparseable lines: 0. A call enters the table when its input names `references/hdwgcna`, or when a command first changes into or assigns a variable to such a path and then uses it. Shell commands were resolved with `shlex` and variable and `cd` tracking, not run. This is a heuristic and can mis-split a complicated command.
- One row per distinct path per command statement. A single command can give several rows; 403 rows come from 210 `Bash`, `Read`, `Grep` and `Glob` calls (plus the hand-added ones below).
- The logs record commands and their arguments, not that a file's lines were displayed to the model. A `ls`, `wc` or `git status` row is a listing or metadata access. A `sed`, `cat`, `Read`, `grep` or `awk` row displays file text or matching lines. The tool column keeps the command word and, for `grep`, its first pattern. Line ranges are not tabulated.
- Rows for scripts (a Python or shell script that names reference paths) record the paths the script text names. What the script then read is not in the logs.
- Not in the table: reads of the installed R libraries (`projects/tmp/r-lib`, `site-library`), which are not under `references/hdwgcna/`; accesses made outside Claude Code; text that only mentions the path (11 shell calls that write or search documents, and 3 `Agent`, 2 `Write` and 1 `SubagentHandback` call whose prompt or content names the directory); the content of any tool result.
- Added by hand because the parser could not follow them: the 12-16 13:50, 14:11, 14:13, 16:52 to 16:59 commands (rows in the same time range), and one command on 12-14 17:24:54 that typed `references/hdWGCNA/R` (capital letters, which is not the directory name `references/hdwgcna`; whether it resolved is not in the log).
- Row counts by repository: (root) 15, WGCNA 28, WGCNA_rs 117, dynamicTreeCut 81, hdWGCNA 156, py-hdWGCNA 6. By kind: (root) oth 15; WGCNA oth 15; WGCNA src 13; WGCNA_rs doc 11; WGCNA_rs oth 28; WGCNA_rs src 78; dynamicTreeCut doc 26; dynamicTreeCut oth 23; dynamicTreeCut src 32; hdWGCNA doc 17; hdWGCNA oth 42; hdWGCNA src 97; py-hdWGCNA doc 1; py-hdWGCNA oth 5.

### Logs with no row

Logs with calls after the cut but no access to `references/hdwgcna/` (the others hold rows): `ff81dbb4`, `d3f7b235`, `a90d83e8/a5e78a`, `a562aa3d`, `56605100`, `55646371`, `253a548e`, `886a3024`, `58a94611`, `72bde835`, `36da8a91/a7e3c3`, `30c4d0da`, `7fe8abf4`, `9faad90d`. (Session ids are the first eight characters of the log name; `/` marks a subagent.) Some of these logs ran `codegraph` and `gitnexus` commands against other paths; those are in the earlier section.

### Table

#### hdWGCNA (156 rows)


hdWGCNA, source files (`.R`, `.c`, `.rs`, `.py`): 97 rows

| # | Time | Session | Path or query | Tool | Next commit |
|---|---|---|---|---|---|
| H1 | 12-14 17:24 | a90d83e8 | `R/ConstructNetwork.R` | grep 'blockwise\\\|pickSoft\\\|TOMType\\\|TOMDen | `fafc3fb6` |
| H2 | 12-14 17:25 | a90d83e8 | `R/ConstructNetwork.R` | sed | `fafc3fb6` |
| H3 | 12-14 17:26 | a90d83e8 | `R/ConstructNetwork.R` | sed | `fafc3fb6` |
| H4 | 12-14 17:26 | a90d83e8 | `R/ConstructNetwork.R` | sed | `fafc3fb6` |
| H5 | 12-14 17:26 | a90d83e8 | `R/SoftPowers.R` | grep 'corFnc' | `fafc3fb6` |
| H6 | 12-14 17:27 | a90d83e8 | `R/ConstructNetwork.R` | grep 'SFT.R.sq\\\|fit_cut\\\|min_power\\\|soft_p | `fafc3fb6` |
| H7 | 12-14 17:27 | a90d83e8 | `R/SoftPowers.R` | grep 'SFT.R.sq\\\|fit_cut\\\|min_power\\\|soft_p | `fafc3fb6` |
| H8 | 12-15 14:23 | 52dea890 | `R/ConstructNetwork.R` | sed | `80b73c63` |
| H9 | 12-15 14:24 | 52dea890 | `R/ConstructNetwork.R` | sed | `80b73c63` |
| H10 | 12-15 14:56 | 52dea890/a27cac | `R/ConstructNetwork.R` | grep 'blockwiseConsensusModules' | `0ed8bad8` |
| H11 | 12-15 14:56 | 52dea890/a27cac | `R/ConstructNetwork.R` | grep 'minCoreKME\\\|minKMEtoStay\\\|reassign\\\| | `0ed8bad8` |
| H12 | 12-15 15:39 | f2e431ea | `R/ModuleEigengenes.R` | grep '^[A-Za-z_.]* *<- *function' | `dd7ec9f0` |
| H13 | 12-15 15:39 | f2e431ea | `R/ModuleEigengenes.R` | wc | `dd7ec9f0` |
| H14 | 12-15 15:39 | f2e431ea | `R/ModuleConnectivity.R` | wc | `dd7ec9f0` |
| H15 | 12-15 15:39 | f2e431ea | `R/ModuleEigengenes.R` | Read | `dd7ec9f0` |
| H16 | 12-15 15:39 | f2e431ea | `R/getters_and_setters.R` | grep 'GetHubGenes\\\|ResetModuleNames' | `dd7ec9f0` |
| H17 | 12-15 15:40 | f2e431ea | `R/getters_and_setters.R` | sed | `dd7ec9f0` |
| H18 | 12-15 15:40 | f2e431ea | `R/ModuleConnectivity.R` | Read | `dd7ec9f0` |
| H19 | 12-15 15:40 | f2e431ea | `R/ModuleConnectivity.R` | Read | `dd7ec9f0` |
| H20 | 12-15 15:40 | f2e431ea | `R/getters_and_setters.R` | Read | `dd7ec9f0` |
| H21 | 12-15 15:40 | f2e431ea | `R/ReassignModules.R` | Read | `dd7ec9f0` |
| H22 | 12-15 15:40 | f2e431ea | `R/ReassignModules.R` | sed | `dd7ec9f0` |
| H23 | 12-15 15:40 | f2e431ea | `R/ReassignModules.R` | Read | `dd7ec9f0` |
| H24 | 12-15 15:40 | f2e431ea | `R/helpers.R` | Read | `dd7ec9f0` |
| H25 | 12-15 15:40 | f2e431ea | `R/ConstructNetwork.R` | grep 'levels\\\|factor\\\|labels2colors\\\|merge | `dd7ec9f0` |
| H26 | 12-15 15:40 | f2e431ea | `R/ConstructNetwork.R` | Read | `dd7ec9f0` |
| H27 | 12-15 15:41 | f2e431ea | `R/ModuleEigengenes.R` | sed | `dd7ec9f0` |
| H28 | 12-15 15:41 | f2e431ea | `R/ModuleEigengenes.R` | sed | `dd7ec9f0` |
| H29 | 12-15 15:41 | f2e431ea | `R/ModuleEigengenes.R` | sed | `dd7ec9f0` |
| H30 | 12-15 15:41 | f2e431ea | `R/getters_and_setters.R` | sed | `dd7ec9f0` |
| H31 | 12-15 15:41 | f2e431ea | `R/ModuleEigengenes.R` | Read | `dd7ec9f0` |
| H32 | 12-15 15:41 | f2e431ea | `R/ModuleConnectivity.R` | Read | `dd7ec9f0` |
| H33 | 12-15 15:42 | f2e431ea | `R/ModuleConnectivity.R` | sed | `dd7ec9f0` |
| H34 | 12-15 15:42 | f2e431ea | `R/ReassignModules.R` | sed | `dd7ec9f0` |
| H35 | 12-15 15:42 | f2e431ea | `R/ConstructNetwork.R` | sed | `dd7ec9f0` |
| H36 | 12-15 15:42 | f2e431ea | `R/ReassignModules.R` | Read | `dd7ec9f0` |
| H37 | 12-15 15:42 | f2e431ea | `R/metacells.R` | grep 'ConstructMetacells <- function' | `dd7ec9f0` |
| H38 | 12-15 15:42 | f2e431ea | `R/metacells.R` | awk | `dd7ec9f0` |
| H39 | 12-15 15:56 | f2e431ea | `R/SoftPowers.R` | grep "^ *#'" | `dd7ec9f0` |
| H40 | 12-15 15:56 | f2e431ea | `R/ConstructNetwork.R` | sed | `dd7ec9f0` |
| H41 | 12-15 16:00 | f2e431ea | `R/metacells.R` | grep "^ *#'" | `929e2332` |
| H42 | 12-15 16:00 | f2e431ea | `R/metacells.R` | sed | `929e2332` |
| H43 | 12-15 16:00 | f2e431ea | `R/metacells.R` | awk | `929e2332` |
| H44 | 12-15 16:00 | f2e431ea | `R/SelectNetworkGenes.R` | grep "^ *#'" | `929e2332` |
| H45 | 12-15 16:00 | f2e431ea | `R/getters_and_setters.R` | sed | `929e2332` |
| H46 | 12-15 16:00 | f2e431ea | `R/SoftPowers.R` | sed | `929e2332` |
| H47 | 12-15 16:00 | f2e431ea | `R/ConstructNetwork.R` | sed | `929e2332` |
| H48 | 12-15 16:00 | f2e431ea | `R/getters_and_setters.R` | grep 'GetPowerTable <-' | `929e2332` |
| H49 | 12-15 16:06 | f2e431ea | `R/metacells.R` | sed | `929e2332` |
| H50 | 12-15 16:06 | f2e431ea | `R/metacells.R` | sed | `929e2332` |
| H51 | 12-15 16:08 | f2e431ea | `R/ConstructNetwork.R` | sed | `fb1d8543` |
| H52 | 12-15 16:08 | f2e431ea | `R/ModuleConnectivity.R` | grep 'ReassignModules\\\|auto_reassign' | `fb1d8543` |
| H53 | 12-15 16:21 | 302f7ad0 | `R/ConstructNetwork.R` | grep 'maxBlockSize\\\|blocks\\\|max_block\\\|blo | `fb1d8543` |
| H54 | 12-15 16:24 | 302f7ad0 | `R/Metacells.R` | grep 'min_cells\\\|target_metacells\\\|^Metacell | `fb1d8543` |
| H55 | 12-15 16:24 | 302f7ad0 | `R/SetupForWGCNA.R` | grep 'gene_select\\\|fraction\\\|group.by\\\|cus | `fb1d8543` |
| H56 | 12-15 16:24 | 302f7ad0 | `R/metacells.R` | grep '^MetacellsByGroups <- ' | `fb1d8543` |
| H57 | 12-15 16:24 | 302f7ad0 | `R/metacells.R` | grep 'min_cells\\\|reduction\\b.*cells.use\\\|id | `fb1d8543` |
| H58 | 12-15 16:24 | 302f7ad0 | `R/metacells.R` | sed | `fb1d8543` |
| H59 | 12-15 16:25 | 302f7ad0 | `R/metacells.R` | grep 'GetWGCNAGenes\\\|wgcna_genes\\\|features' | `fb1d8543` |
| H60 | 12-15 16:36 | 302f7ad0 | `R/ModuleEigengenes.R` | wc | `ad6bb9c1` |
| H61 | 12-15 16:36 | 302f7ad0 | `R/ModuleConnectivity.R` | wc | `ad6bb9c1` |
| H62 | 12-15 16:36 | 302f7ad0 | `R/ReassignModules.R` | wc | `ad6bb9c1` |
| H63 | 12-15 16:36 | 302f7ad0 | `R/ModuleEigengenes.R` | grep '^[A-Za-z_.]* <- function' | `ad6bb9c1` |
| H64 | 12-15 16:36 | 302f7ad0 | `R/ModuleConnectivity.R` | grep '^[A-Za-z_.]* <- function' | `ad6bb9c1` |
| H65 | 12-15 16:36 | 302f7ad0 | `R/ReassignModules.R` | grep '^[A-Za-z_.]* <- function' | `ad6bb9c1` |
| H66 | 12-15 16:36 | 302f7ad0 | `R/getters_and_setters.R` | grep '^[A-Za-z_.]* <- function' | `ad6bb9c1` |
| H67 | 12-15 16:36 | 302f7ad0 | `R/ModuleEigengenes.R` | sed | `ad6bb9c1` |
| H68 | 12-15 16:36 | 302f7ad0 | `R/ModuleEigengenes.R` | sed | `ad6bb9c1` |
| H69 | 12-15 16:36 | 302f7ad0 | `R/ModuleConnectivity.R` | sed | `ad6bb9c1` |
| H70 | 12-15 16:36 | 302f7ad0 | `R/getters_and_setters.R` | sed | `ad6bb9c1` |
| H71 | 12-15 16:37 | 302f7ad0 | `R/ReassignModules.R` | sed | `ad6bb9c1` |
| H72 | 12-15 16:37 | 302f7ad0 | `R/ConstructNetwork.R` | sed | `ad6bb9c1` |
| H73 | 12-15 16:37 | 302f7ad0 | `R/ConstructNetwork.R` | sed | `ad6bb9c1` |
| H74 | 12-15 16:37 | 302f7ad0 | `R/ModuleEigengenes.R` | Read | `ad6bb9c1` |
| H75 | 12-15 16:37 | 302f7ad0 | `R/ModuleConnectivity.R` | Read | `ad6bb9c1` |
| H76 | 12-15 16:37 | 302f7ad0 | `R/getters_and_setters.R` | Read | `ad6bb9c1` |
| H77 | 12-15 16:37 | 302f7ad0 | `R/ModuleEigengenes.R` | Read | `ad6bb9c1` |
| H78 | 12-15 16:37 | 302f7ad0 | `R/ReassignModules.R` | Read | `ad6bb9c1` |
| H79 | 12-15 16:37 | 302f7ad0 | `R/ReassignModules.R` | Read | `ad6bb9c1` |
| H80 | 12-15 16:54 | 302f7ad0 | `R/metacells.R` | grep 'seed' | `ad6bb9c1` |
| H81 | 12-15 16:54 | 302f7ad0 | `R/metacells.R` | grep 'set.seed\\\|seed\\\|sample(\\\|RNG\\\|runi | `ad6bb9c1` |
| H82 | 12-15 16:54 | 302f7ad0 | `R/SetupForWGCNA.R` | grep 'set.seed\\\|seed\\\|sample(\\\|RNG\\\|runi | `ad6bb9c1` |
| H83 | 12-15 16:54 | 302f7ad0 | `R/SelectNetworkGenes.R` | grep 'set.seed\\\|seed\\\|sample(\\\|RNG\\\|runi | `ad6bb9c1` |
| H84 | 12-15 16:55 | 302f7ad0 | `R/metacells.R` | Read | `ad6bb9c1` |
| H85 | 12-15 16:55 | 302f7ad0 | `R/metacells.R` | sed | `ad6bb9c1` |
| H86 | 12-15 16:55 | 302f7ad0 | `R/metacells.R` | sed | `ad6bb9c1` |
| H87 | 12-15 16:55 | 302f7ad0 | `R/metacells.R` | grep 'Reduce\\\|do.call\\\|mapply\\\|future\\\|f | `ad6bb9c1` |
| H88 | 12-15 16:57 | 302f7ad0 | `R/metacells.R` | sed | `ad6bb9c1` |
| H89 | 12-16 16:57 | 4eb99095/ab1717 | `R/ConstructNetwork.R` | sed | `a3306d0c` |
| H90 | 12-16 17:27 | 4eb99095 | `R/ConstructNetwork.R` | grep 'blockwiseModules\|TOMType\|pamStage\|pamRe | `e54ed772` |
| H91 | 12-16 17:27 | 4eb99095 | `R/ConstructNetwork.R` | sed | `e54ed772` |
| H92 | 12-16 17:29 | 4eb99095 | `R/ConstructNetwork.R` | grep 'blockwise\|pamRespects\|pamStage\|TOMDenom | `e54ed772` |
| H93 | 12-16 17:29 | 4eb99095 | `R/ConstructNetwork.R` | sed | `e54ed772` |
| H94 | 12-16 17:48 | 4eb99095 | `R/ConstructNetwork.R` | grep 'pamStage\|pamRespectsDendro\|TOMType\|TOMD | `e54ed772` |
| H95 | 12-17 09:29 | 178008ba | `R/ModuleEigengenes.R` | grep 'ModuleEigengenes <- function' | `e54ed772` |
| H96 | 12-17 09:29 | 178008ba | `R/ModuleEigengenes.R` | grep 'harmony\\\|scale_dims\\\|group.by.vars' | `e54ed772` |
| H97 | 12-17 09:29 | 178008ba | `R/ModuleEigengenes.R` | Read | `e54ed772` |

hdWGCNA, docs, licence and metadata files: 17 rows

| # | Time | Session | Path or query | Tool | Next commit |
|---|---|---|---|---|---|
| H98 | 12-15 15:13 | f2e431ea | `DESCRIPTION` | grep '^(Version\|Imports\|Depends\|Suggests)' | `dd7ec9f0` |
| H99 | 12-15 15:14 | f2e431ea | `README.md` | grep 'https?://[^ )"\']*(rds\|Zhou\|zhou)[^ )"\' | `dd7ec9f0` |
| H100 | 12-15 15:14 | f2e431ea | `vignettes/basic_tutorial.Rmd` | grep 'readRDS\\\|download' | `dd7ec9f0` |
| H101 | 12-15 15:21 | f2e431ea | `DESCRIPTION` | grep '^(Imports\|Depends)' | `dd7ec9f0` |
| H102 | 12-15 15:24 | f2e431ea | `vignettes/basic_tutorial.Rmd` | awk | `dd7ec9f0` |
| H103 | 12-15 15:27 | f2e431ea | `vignettes/basic_tutorial.Rmd` | awk | `dd7ec9f0` |
| H104 | 12-15 15:40 | f2e431ea | `vignettes/basic_tutorial.Rmd` | grep 'r\\b.*{r\\\|^seurat_obj\\\|^  \\(group\\\| | `dd7ec9f0` |
| H105 | 12-15 15:40 | f2e431ea | `vignettes/basic_tutorial.Rmd` | Read | `dd7ec9f0` |
| H106 | 12-15 15:41 | f2e431ea | `vignettes/basic_tutorial.Rmd` | sed | `dd7ec9f0` |
| H107 | 12-15 15:42 | f2e431ea | `vignettes/basic_tutorial.Rmd` | sed | `dd7ec9f0` |
| H108 | 12-15 16:37 | 302f7ad0 | `DESCRIPTION` | grep '^License\\\|^Version' | `ad6bb9c1` |
| H109 | 12-16 13:50 | 36da8a91 | `LICENSE.md` | head | `b61aa89e` |
| H110 | 12-16 14:11 | 36da8a91 | `DESCRIPTION` | grep '^(Version\|Imports\|Depends)' | `b61aa89e` |
| H111 | 12-16 14:11 | 36da8a91 | `README.md` | grep 'zhou\\\|download\\\|url\\\|http' | `b61aa89e` |
| H112 | 12-16 14:13 | 36da8a91 | `DESCRIPTION` | grep 'WriteXLS' | `b61aa89e` |
| H113 | 12-16 14:13 | 36da8a91 | `NAMESPACE` | grep 'WriteXLS' | `b61aa89e` |
| H114 | 12-17 09:29 | 178008ba | `DESCRIPTION` | grep '^Version' | `e54ed772` |

hdWGCNA, directory listings, globs and other paths: 42 rows

| # | Time | Session | Path or query | Tool | Next commit |
|---|---|---|---|---|---|
| H115 | 12-14 17:24 | a90d83e8 | `R (typed as references/hdWGCNA/R, not references/hdwgcna)` | cd + grep (path as typed) | `fafc3fb6` |
| H116 | 12-14 17:24 | a90d83e8 | `.` | ls | `fafc3fb6` |
| H117 | 12-14 17:24 | a90d83e8 | `.` | grep 'blockwiseConsensusModules\\\|blockwiseModu | `fafc3fb6` |
| H118 | 12-14 17:25 | a90d83e8 | `R/*.R` | grep 'pickSoftThreshold' | `fafc3fb6` |
| H119 | 12-14 17:25 | a90d83e8 | `R/*.R` | grep 'pickSoftThreshold(' | `fafc3fb6` |
| H120 | 12-14 17:25 | a90d83e8 | `.` | ls | `fafc3fb6` |
| H121 | 12-15 14:23 | 52dea890 | `R` | grep 'blockwiseConsensusModules' | `80b73c63` |
| H122 | 12-15 15:13 | f2e431ea | `R` | ls | `dd7ec9f0` |
| H123 | 12-15 15:13 | f2e431ea | `data` | ls | `dd7ec9f0` |
| H124 | 12-15 15:13 | f2e431ea | `inst` | ls | `dd7ec9f0` |
| H125 | 12-15 15:14 | f2e431ea | `vignettes` | ls | `dd7ec9f0` |
| H126 | 12-15 15:14 | f2e431ea | `vignettes` | grep 'https?://[^ )"\']*(rds\|Zhou\|zhou)[^ )"\' | `dd7ec9f0` |
| H127 | 12-15 15:14 | f2e431ea | `docs` | grep 'https?://[^ )"\']*(rds\|Zhou\|zhou)[^ )"\' | `dd7ec9f0` |
| H128 | 12-15 15:21 | f2e431ea | `.` | cp | `dd7ec9f0` |
| H129 | 12-15 15:24 | f2e431ea | `man` | ls | `dd7ec9f0` |
| H130 | 12-15 15:26 | f2e431ea | `.` | for | `dd7ec9f0` |
| H131 | 12-15 15:26 | f2e431ea | `.` | for | `dd7ec9f0` |
| H132 | 12-15 15:26 | f2e431ea | `.` | for | `dd7ec9f0` |
| H133 | 12-15 15:27 | f2e431ea | `.` | timeout | `dd7ec9f0` |
| H134 | 12-15 15:28 | f2e431ea | `R/*.R` | grep '^ModuleEigengenes <- ' | `dd7ec9f0` |
| H135 | 12-15 15:39 | f2e431ea | `R/*.R` | grep 'GetHubGenes\\\|ResetModuleNames' | `dd7ec9f0` |
| H136 | 12-15 15:40 | f2e431ea | `R` | grep 'ResetModuleNames' | `dd7ec9f0` |
| H137 | 12-15 15:40 | f2e431ea | `R` | grep 'corSparse' | `dd7ec9f0` |
| H138 | 12-15 16:00 | f2e431ea | `R/*.R` | grep '^SetDatExpr\\\|^NormalizeMetacells\\\|^Sel | `929e2332` |
| H139 | 12-15 16:24 | 302f7ad0 | `R/*.R` | grep 'NormalizeMetacells <-' | `fb1d8543` |
| H140 | 12-15 16:24 | 302f7ad0 | `R` | grep 'future::\\\|plan(\\\|mclapply\\\|parallel: | `fb1d8543` |
| H141 | 12-15 16:24 | 302f7ad0 | `R/*.R` | grep 'fraction' | `fb1d8543` |
| H142 | 12-15 16:32 | 302f7ad0 | `R` | grep 'future::\|plan\\(\|mclapply\|parLapply\|ma | `ad6bb9c1` |
| H143 | 12-15 16:36 | 302f7ad0 | `R` | ls | `ad6bb9c1` |
| H144 | 12-15 16:55 | 302f7ad0 | `R` | grep 'set.seed\\\|RNGkind\\\|withr::with_seed' | `ad6bb9c1` |
| H145 | 12-15 16:57 | 302f7ad0 | `R` | grep 'set.seed' | `ad6bb9c1` |
| H146 | 12-16 13:59 | 36da8a91 | `vignettes/*.Rmd` | grep 'Zhou' | `b61aa89e` |
| H147 | 12-16 14:11 | 36da8a91 | `.` | git | `b61aa89e` |
| H148 | 12-16 14:11 | 36da8a91 | `.` | grep 'Zhou_2020\\\|swaruplab.*rds\\\|public_data | `b61aa89e` |
| H149 | 12-16 14:13 | 36da8a91 | `.` | R CMD INSTALL / git status | `b61aa89e` |
| H150 | 12-16 16:58 | 4eb99095/ab1717 | `R/*.R` | grep 'SFT.R.sq\\\|R.sq' | `a3306d0c` |
| H151 | 12-16 16:58 | 4eb99095/ab1717 | `R` | ls | `a3306d0c` |
| H152 | 12-16 16:58 | 4eb99095/ab1717 | `R/*.R` | grep 'powers *=' | `a3306d0c` |
| H153 | 12-17 09:29 | 178008ba | `.` | git | `e54ed772` |
| H154 | 12-17 09:29 | 178008ba | `R` | ls | `e54ed772` |
| H155 | 12-17 09:29 | 178008ba | `R/*.R` | grep 'group.by.vars' | `e54ed772` |
| H156 | 12-17 09:33 | 178008ba | `.` | for | `none yet` |

#### py-hdWGCNA (6 rows)


py-hdWGCNA, docs, licence and metadata files: 1 rows

| # | Time | Session | Path or query | Tool | Next commit |
|---|---|---|---|---|---|
| Y1 | 12-16 13:50 | 36da8a91 | `LICENSE` | head | `b61aa89e` |

py-hdWGCNA, directory listings, globs and other paths: 5 rows

| # | Time | Session | Path or query | Tool | Next commit |
|---|---|---|---|---|---|
| Y2 | 12-15 15:26 | f2e431ea | `.` | for | `dd7ec9f0` |
| Y3 | 12-15 15:26 | f2e431ea | `.` | for | `dd7ec9f0` |
| Y4 | 12-15 15:26 | f2e431ea | `.` | for | `dd7ec9f0` |
| Y5 | 12-16 16:57 | 4eb99095/ab1717 | `.` | grep 'deep_split\\\|min_module_size\\\|detect_cu | `a3306d0c` |
| Y6 | 12-17 09:33 | 178008ba | `.` | for | `none yet` |

#### WGCNA (28 rows)


WGCNA, source files (`.R`, `.c`, `.rs`, `.py`): 13 rows

| # | Time | Session | Path or query | Tool | Next commit |
|---|---|---|---|---|---|
| W1 | 12-15 14:23 | 52dea890 | `R/blockwiseModulesC.R` | Read | `80b73c63` |
| W2 | 12-15 14:23 | 52dea890 | `R/blockwiseModulesC.R` | Read | `80b73c63` |
| W3 | 12-15 14:23 | 52dea890 | `R/blockwiseModulesC.R` | Read | `80b73c63` |
| W4 | 12-15 14:25 | 52dea890 | `R/Functions.R` | sed | `80b73c63` |
| W5 | 12-15 14:47 | 52dea890 | `R/blockwiseModulesC.R` | sed | `80b73c63` |
| W6 | 12-15 14:47 | 52dea890 | `R/Functions.R` | sed | `80b73c63` |
| W7 | 12-15 14:56 | 52dea890/a27cac | `R/blockwiseModulesC.R` | Read | `0ed8bad8` |
| W8 | 12-15 14:56 | 52dea890/a27cac | `R/Functions.R` | sed | `0ed8bad8` |
| W9 | 12-15 14:56 | 52dea890/a27cac | `R/internalConstants.R` | grep 'minNSamples\\\|minNGenes\\\|tolerance\\\|1 | `0ed8bad8` |
| W10 | 12-15 14:56 | 52dea890/a27cac | `R/Functions.R` | sed | `0ed8bad8` |
| W11 | 12-15 14:57 | 52dea890/a27cac | `R/Functions.R` | sed | `0ed8bad8` |
| W12 | 12-15 14:57 | 52dea890/a27cac | `R/Functions.R` | sed | `0ed8bad8` |
| W13 | 12-15 14:57 | 52dea890/a27cac | `R/blockwiseModulesC.R` | grep 'numericLabels\\\|trimmingConsensusQuantile | `0ed8bad8` |

WGCNA, directory listings, globs and other paths: 15 rows

| # | Time | Session | Path or query | Tool | Next commit |
|---|---|---|---|---|---|
| W14 | 12-14 17:25 | a90d83e8 | `.` | ls | `fafc3fb6` |
| W15 | 12-14 17:25 | a90d83e8 | `.` | codegraph status WGCNA | `fafc3fb6` |
| W16 | 12-14 17:25 | a90d83e8 | `.` | codegraph query TOMsimilarity | `fafc3fb6` |
| W17 | 12-14 17:25 | a90d83e8 | `.` | head | `fafc3fb6` |
| W18 | 12-14 17:25 | a90d83e8 | `.` | codegraph query moduleEigengenes | `fafc3fb6` |
| W19 | 12-14 17:25 | a90d83e8 | `.` | codegraph query mergeCloseModules | `fafc3fb6` |
| W20 | 12-15 14:23 | 52dea890 | `R` | wc | `80b73c63` |
| W21 | 12-15 14:23 | 52dea890 | `R` | grep 'reassign\\\|minKMEtoStay\\\|minCoreKME\\\| | `80b73c63` |
| W22 | 12-15 14:23 | 52dea890 | `R` | cut | `80b73c63` |
| W23 | 12-15 14:25 | 52dea890 | `R/*.R` | grep 'minNSamples\\s*=\\\|minNGenes\\s*=\\\|\\.\ | `80b73c63` |
| W24 | 12-15 14:26 | 52dea890 | `R/*.R` | grep '^corPvalueFisher' | `80b73c63` |
| W25 | 12-15 14:56 | 52dea890/a27cac | `R/*.R` | grep '^mergeCloseModules' | `0ed8bad8` |
| W26 | 12-16 13:50 | 36da8a91 | `.` | git | `b61aa89e` |
| W27 | 12-16 16:58 | 4eb99095/ab1717 | `R` | grep 'detectCutHeight *= *0.995' | `a3306d0c` |
| W28 | 12-17 09:33 | 178008ba | `.` | for | `none yet` |

#### WGCNA_rs (117 rows)


WGCNA_rs, source files (`.R`, `.c`, `.rs`, `.py`): 78 rows

| # | Time | Session | Path or query | Tool | Next commit |
|---|---|---|---|---|---|
| S1 | 12-16 14:59 | 36da8a91/a58604 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | wc | `b61aa89e` |
| S2 | 12-16 14:59 | 36da8a91/a58604 | `crates/wgcna-preservation/src/permutation.rs` | wc | `b61aa89e` |
| S3 | 12-16 14:59 | 36da8a91/a58604 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | Read | `b61aa89e` |
| S4 | 12-16 14:59 | 36da8a91/a58604 | `crates/wgcna-preservation/src/permutation.rs` | sed | `b61aa89e` |
| S5 | 12-16 14:59 | 36da8a91/a58604 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | grep '0.64\\\|0.73\\\|0.75\\\|0.99\\\|0.05\\\|0. | `b61aa89e` |
| S6 | 12-16 14:59 | 36da8a91/a58604 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | grep '^fn\\\|^pub fn\\\|^struct\\\|^enum' | `b61aa89e` |
| S7 | 12-16 14:59 | 36da8a91/a58604 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | grep 'ties\\\|round_ties\\\|to_even' | `b61aa89e` |
| S8 | 12-16 14:59 | 36da8a91/a58604 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | sed | `b61aa89e` |
| S9 | 12-16 14:59 | 36da8a91/a58604 | `crates/wgcna-consensus/src/consensus_modules.rs` | grep 'pub struct\\\|impl Default' | `b61aa89e` |
| S10 | 12-16 15:00 | 36da8a91/a58604 | `crates/wgcna-consensus/src/consensus_modules.rs` | sed | `b61aa89e` |
| S11 | 12-16 16:48 | 4eb99095 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | wc | `a3306d0c` |
| S12 | 12-16 16:49 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | wc | `a3306d0c` |
| S13 | 12-16 16:49 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | Read | `a3306d0c` |
| S14 | 12-16 16:49 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | Read | `a3306d0c` |
| S15 | 12-16 16:49 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | Read | `a3306d0c` |
| S16 | 12-16 16:50 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | python3 spans.py | `a3306d0c` |
| S17 | 12-16 16:52 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | sed | `a3306d0c` |
| S18 | 12-16 16:52 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | grep '^use\\\|^    use\\\|::' | `a3306d0c` |
| S19 | 12-16 16:52 | 4eb99095/ab1717 | `crates/wgcna-stats/src/lib.rs` | cat | `a3306d0c` |
| S20 | 12-16 16:52 | 4eb99095/ab1717 | `crates/wgcna-stats/src/hclust.rs` | wc | `a3306d0c` |
| S21 | 12-16 16:52 | 4eb99095/ab1717 | `crates/wgcna-stats/src/hclust.rs` | grep 'pub fn\\\|pub struct\\\|^///\\\|^//!' | `a3306d0c` |
| S22 | 12-16 16:52 | 4eb99095/ab1717 | `crates/wgcna-stats/src/module_detection.rs` | grep 'dynamic_tree_cut\\\|cutree_hybrid\\\|Cutre | `a3306d0c` |
| S23 | 12-16 16:52 | 4eb99095/ab1717 | `crates/wgcna-consensus/src/consensus_modules.rs` | grep 'dynamic_tree_cut\\\|cutree_hybrid\\\|Cutre | `a3306d0c` |
| S24 | 12-16 16:52 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | python3 spans.py | `a3306d0c` |
| S25 | 12-16 16:53 | 4eb99095/ab1717 | `crates/wgcna-consensus/src/consensus_modules.rs` | cat | `a3306d0c` |
| S26 | 12-16 16:53 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | python3 spans.py | `a3306d0c` |
| S27 | 12-16 16:53 | 4eb99095/ab1717 | `crates/wgcna-consensus/src/consensus_modules.rs` | python3 spans.py | `a3306d0c` |
| S28 | 12-16 16:53 | 4eb99095/ab1717 | `crates/wgcna-consensus/src/consensus_tom.rs` | python3 spans.py | `a3306d0c` |
| S29 | 12-16 16:53 | 4eb99095/ab1717 | `crates/wgcna-consensus/src/consensus_tom.rs` | python (span/field comparison) | `a3306d0c` |
| S30 | 12-16 16:53 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | python (span/field comparison) | `a3306d0c` |
| S31 | 12-16 16:53 | 4eb99095/ab1717 | `crates/wgcna-consensus/src/consensus_modules.rs` | python (span/field comparison) | `a3306d0c` |
| S32 | 12-16 16:54 | 4eb99095/ab1717 | `crates/wgcna-stats/src/module_detection.rs` | sed | `a3306d0c` |
| S33 | 12-16 16:54 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | sed | `a3306d0c` |
| S34 | 12-16 16:54 | 4eb99095/ab1717 | `crates/wgcna-consensus/src/consensus_tom.rs` | sed | `a3306d0c` |
| S35 | 12-16 16:54 | 4eb99095/ab1717 | `crates/wgcna-consensus/src/consensus_tom.rs` | grep '^pub fn\\\|^fn \\\|^impl\\\|^pub struct\\\ | `a3306d0c` |
| S36 | 12-16 16:54 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | cat | `a3306d0c` |
| S37 | 12-16 16:54 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | cat | `a3306d0c` |
| S38 | 12-16 16:55 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | cat | `a3306d0c` |
| S39 | 12-16 16:55 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | sed | `a3306d0c` |
| S40 | 12-16 16:55 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | python3 top.py | `a3306d0c` |
| S41 | 12-16 16:55 | 4eb99095/ab1717 | `crates/wgcna-consensus/src/consensus_modules.rs` | sed | `a3306d0c` |
| S42 | 12-16 16:56 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | python3 top.py | `a3306d0c` |
| S43 | 12-16 16:56 | 4eb99095/ab1717 | `crates/wgcna-consensus/src/consensus_tom.rs` | sed | `a3306d0c` |
| S44 | 12-16 16:56 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | sed | `a3306d0c` |
| S45 | 12-16 16:56 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | cat | `a3306d0c` |
| S46 | 12-16 16:56 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | sed | `a3306d0c` |
| S47 | 12-16 16:57 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | grep '^fn \\\|^pub fn \\\|^struct \\\|^pub struc | `a3306d0c` |
| S48 | 12-16 16:57 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | sed | `a3306d0c` |
| S49 | 12-16 16:57 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | grep 'percetile\\\|dendorgram' | `a3306d0c` |
| S50 | 12-16 16:57 | 4eb99095/ab1717 | `crates/wgcna-consensus/src/consensus_tom.rs` | python (span/field comparison) | `a3306d0c` |
| S51 | 12-16 16:57 | 4eb99095/ab1717 | `crates/wgcna-stats/src/scale_free.rs` | python (span/field comparison) | `a3306d0c` |
| S52 | 12-16 16:57 | 4eb99095/ab1717 | `crates/wgcna-consensus/src/consensus_modules.rs` | python (span/field comparison) | `a3306d0c` |
| S53 | 12-16 16:57 | 4eb99095/ab1717 | `crates/wgcna-consensus/src/consensus_tom.rs` | python (span/field comparison) | `a3306d0c` |
| S54 | 12-16 16:57 | 4eb99095/ab1717 | `crates/wgcna-consensus/src/consensus_modules.rs` | python (span/field comparison) | `a3306d0c` |
| S55 | 12-16 16:57 | 4eb99095/ab1717 | `crates/wgcna-consensus/src/consensus_tom.rs` | python (span/field comparison) | `a3306d0c` |
| S56 | 12-16 16:57 | 4eb99095/ab1717 | `crates/wgcna-consensus/src/consensus_modules.rs` | python (span/field comparison) | `a3306d0c` |
| S57 | 12-16 16:57 | 4eb99095/ab1717 | `crates/wgcna-stats/src/module_detection.rs` | sed | `a3306d0c` |
| S58 | 12-16 16:58 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | for | `a3306d0c` |
| S59 | 12-16 16:58 | 4eb99095/ab1717 | `crates/wgcna-stats/src/lib.rs` | for | `a3306d0c` |
| S60 | 12-16 16:58 | 4eb99095/ab1717 | `crates/wgcna-consensus/src/consensus_modules.rs` | for | `a3306d0c` |
| S61 | 12-16 16:58 | 4eb99095/ab1717 | `crates/wgcna-consensus/src/consensus_tom.rs` | for | `a3306d0c` |
| S62 | 12-16 16:58 | 4eb99095/ab1717 | `crates/wgcna-stats/src/hclust.rs` | for | `a3306d0c` |
| S63 | 12-16 16:58 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | grep 'licen\\\|copyright\\\|SPDX' | `a3306d0c` |
| S64 | 12-16 16:58 | 4eb99095/ab1717 | `crates/wgcna-stats/src/lib.rs` | grep 'licen\\\|copyright\\\|SPDX' | `a3306d0c` |
| S65 | 12-16 16:58 | 4eb99095/ab1717 | `crates/wgcna-stats/src/hclust.rs` | grep 'licen\\\|copyright\\\|SPDX' | `a3306d0c` |
| S66 | 12-16 16:58 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | cat | `a3306d0c` |
| S67 | 12-16 16:58 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | cat | `a3306d0c` |
| S68 | 12-16 16:58 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | cat | `a3306d0c` |
| S69 | 12-16 16:58 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | sed | `a3306d0c` |
| S70 | 12-16 16:59 | 4eb99095/ab1717 | `crates/wgcna-stats/src/module_detection.rs` | python (span/field comparison) | `a3306d0c` |
| S71 | 12-16 16:59 | 4eb99095/ab1717 | `crates/wgcna-consensus/src/consensus_modules.rs` | python (span/field comparison) | `a3306d0c` |
| S72 | 12-16 16:59 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | sed | `a3306d0c` |
| S73 | 12-16 16:59 | 4eb99095/ab1717 | `crates/wgcna-consensus/src/consensus_modules.rs` | sed | `a3306d0c` |
| S74 | 12-16 16:59 | 4eb99095/ab1717 | `crates/wgcna-consensus/src/consensus_tom.rs` | sed | `a3306d0c` |
| S75 | 12-16 16:59 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | python3 spans.py | `a3306d0c` |
| S76 | 12-16 16:59 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | sed | `a3306d0c` |
| S77 | 12-16 17:00 | 4eb99095/ab1717 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | sed | `a3306d0c` |
| S78 | 12-16 17:02 | 4eb99095 | `crates/wgcna-stats/src/dynamic_tree_cut.rs` | sed | `a3306d0c` |

WGCNA_rs, docs, licence and metadata files: 11 rows

| # | Time | Session | Path or query | Tool | Next commit |
|---|---|---|---|---|---|
| S79 | 12-15 15:58 | f2e431ea | `README.md` | grep 'scaleFreeFitIndex <-' | `dd7ec9f0` |
| S80 | 12-16 16:48 | 4eb99095 | `Cargo.toml` | grep 'license' | `a3306d0c` |
| S81 | 12-16 16:52 | 4eb99095/ab1717 | `README.md` | grep 'licen\\\|copyright\\\|attribution\\\|GPL\\ | `a3306d0c` |
| S82 | 12-16 16:52 | 4eb99095/ab1717 | `README.md` | sed | `a3306d0c` |
| S83 | 12-16 16:52 | 4eb99095/ab1717 | `Cargo.toml` | cat | `a3306d0c` |
| S84 | 12-16 16:52 | 4eb99095/ab1717 | `crates/wgcna-stats/Cargo.toml` | cat | `a3306d0c` |
| S85 | 12-16 16:55 | 4eb99095/ab1717 | `README.md` | grep 'min_cluster_size\\\|detectCutHeight' | `a3306d0c` |
| S86 | 12-16 16:58 | 4eb99095/ab1717 | `Cargo.toml` | cat | `a3306d0c` |
| S87 | 12-16 16:58 | 4eb99095/ab1717 | `README.md` | grep 'licen\\\|copyright\\\|GPL\\\|attribution\\ | `a3306d0c` |
| S88 | 12-16 16:58 | 4eb99095/ab1717 | `README.md` | sed | `a3306d0c` |
| S89 | 12-16 17:02 | 4eb99095 | `Cargo.toml` | sed | `a3306d0c` |

WGCNA_rs, directory listings, globs and other paths: 28 rows

| # | Time | Session | Path or query | Tool | Next commit |
|---|---|---|---|---|---|
| S90 | 12-15 15:26 | f2e431ea | `.` | for | `dd7ec9f0` |
| S91 | 12-15 15:26 | f2e431ea | `.` | for | `dd7ec9f0` |
| S92 | 12-15 15:26 | f2e431ea | `.` | for | `dd7ec9f0` |
| S93 | 12-16 16:48 | 4eb99095 | `.` | ls | `a3306d0c` |
| S94 | 12-16 16:48 | 4eb99095 | `.` | git | `a3306d0c` |
| S95 | 12-16 16:48 | 4eb99095 | `crates` | ls | `a3306d0c` |
| S96 | 12-16 16:48 | 4eb99095 | `crates/wgcna-stats/src` | ls | `a3306d0c` |
| S97 | 12-16 16:48 | 4eb99095 | `crates/*/Cargo.toml` | grep 'license' | `a3306d0c` |
| S98 | 12-16 16:49 | 4eb99095/ab1717 | `.` | ls | `a3306d0c` |
| S99 | 12-16 16:49 | 4eb99095/ab1717 | `crates` | ls | `a3306d0c` |
| S100 | 12-16 16:49 | 4eb99095/ab1717 | `crates/wgcna-stats/src` | ls | `a3306d0c` |
| S101 | 12-16 16:49 | 4eb99095/ab1717 | `.` | git | `a3306d0c` |
| S102 | 12-16 16:50 | 4eb99095/ab1717 | `.` | python3 similarity_audit.py | `a3306d0c` |
| S103 | 12-16 16:52 | 4eb99095/ab1717 | `crates` | grep 'dynamic_tree_cut\\\|cutree_hybrid\\\|Cutre | `a3306d0c` |
| S104 | 12-16 16:52 | 4eb99095/ab1717 | `.` | grep -rln | `a3306d0c` |
| S105 | 12-16 16:52 | 4eb99095/ab1717 | `.` | find | `a3306d0c` |
| S106 | 12-16 16:52 | 4eb99095/ab1717 | `.` | grep 'license' | `a3306d0c` |
| S107 | 12-16 16:52 | 4eb99095/ab1717 | `docs` | ls | `a3306d0c` |
| S108 | 12-16 16:53 | 4eb99095/ab1717 | `crates/wgcna-consensus` | git | `a3306d0c` |
| S109 | 12-16 16:53 | 4eb99095/ab1717 | `crates/wgcna-consensus/src/*.rs` | wc | `a3306d0c` |
| S110 | 12-16 16:54 | 4eb99095/ab1717 | `crates` | grep 'detect_cut_height\\\|merge_cut_height\\\|m | `a3306d0c` |
| S111 | 12-16 16:57 | 4eb99095/ab1717 | `.` | python3 similarity_audit.py | `a3306d0c` |
| S112 | 12-16 16:58 | 4eb99095/ab1717 | `.` | find | `a3306d0c` |
| S113 | 12-16 16:58 | 4eb99095/ab1717 | `.` | grep 'licen' | `a3306d0c` |
| S114 | 12-16 16:58 | 4eb99095/ab1717 | `crates/wgcna-consensus/src/*.rs` | grep 'licen\\\|copyright\\\|SPDX' | `a3306d0c` |
| S115 | 12-16 17:00 | 4eb99095/ab1717 | `.` | git | `a3306d0c` |
| S116 | 12-16 17:02 | 4eb99095 | `.` | git | `a3306d0c` |
| S117 | 12-17 09:33 | 178008ba | `.` | for | `none yet` |

#### dynamicTreeCut (81 rows)


dynamicTreeCut, source files (`.R`, `.c`, `.rs`, `.py`): 32 rows

| # | Time | Session | Path or query | Tool | Next commit |
|---|---|---|---|---|---|
| D1 | 12-16 14:59 | 36da8a91/a58604 | `R/treeCut.R` | grep '^cutreeHybrid' | `b61aa89e` |
| D2 | 12-16 14:59 | 36da8a91/a58604 | `R/treeCut.R` | grep 'coreSize\\\|BaseCoreSize' | `b61aa89e` |
| D3 | 12-16 14:59 | 36da8a91/a58604 | `R/treeCut.R` | grep '0.64\\\|0.73\\\|0.75\\\|0.99\\\|0.05' | `b61aa89e` |
| D4 | 12-16 14:59 | 36da8a91/a58604 | `R/treeCut.R` | grep 'larger\\\|smaller\\\|tie\\\|equal' | `b61aa89e` |
| D5 | 12-16 16:49 | 4eb99095/ab1717 | `R/treeCut.R` | grep '' | `a3306d0c` |
| D6 | 12-16 16:49 | 4eb99095/ab1717 | `R/treeCut.R` | grep '' | `a3306d0c` |
| D7 | 12-16 16:49 | 4eb99095/ab1717 | `R/treeCut.R` | grep '' | `a3306d0c` |
| D8 | 12-16 16:50 | 4eb99095/ab1717 | `R/cutreeDynamic.R` | grep 'tie\\\|0\\.64\\\|sqrt\\\|CoreSize' | `a3306d0c` |
| D9 | 12-16 16:50 | 4eb99095/ab1717 | `R/cutreeWrapper.R` | grep 'tie\\\|0\\.64\\\|sqrt\\\|CoreSize' | `a3306d0c` |
| D10 | 12-16 16:50 | 4eb99095/ab1717 | `R/cutreeWrapper.R` | cat | `a3306d0c` |
| D11 | 12-16 16:52 | 4eb99095/ab1717 | `R/treeCut.R` | grep | `a3306d0c` |
| D12 | 12-16 16:54 | 4eb99095/ab1717 | `R/treeCut.R` | cat | `a3306d0c` |
| D13 | 12-16 16:54 | 4eb99095/ab1717 | `R/treeCut.R` | cat | `a3306d0c` |
| D14 | 12-16 16:54 | 4eb99095/ab1717 | `R/cutreeDynamic.R` | grep 'tie\\\|core size\\\|coresize\\\|sqrt\\\|fi | `a3306d0c` |
| D15 | 12-16 16:54 | 4eb99095/ab1717 | `R/cutreeWrapper.R` | grep 'tie\\\|core size\\\|coresize\\\|sqrt\\\|fi | `a3306d0c` |
| D16 | 12-16 16:55 | 4eb99095/ab1717 | `R/treeCut.R` | cat | `a3306d0c` |
| D17 | 12-16 16:55 | 4eb99095/ab1717 | `R/treeCut.R` | cat | `a3306d0c` |
| D18 | 12-16 16:56 | 4eb99095/ab1717 | `R/treeCut.R` | cat | `a3306d0c` |
| D19 | 12-16 16:56 | 4eb99095/ab1717 | `R/treeCut.R` | cat | `a3306d0c` |
| D20 | 12-16 16:56 | 4eb99095/ab1717 | `R/treeCut.R` | sed | `a3306d0c` |
| D21 | 12-16 16:57 | 4eb99095/ab1717 | `R/treeCut.R` | sed | `a3306d0c` |
| D22 | 12-16 16:58 | 4eb99095/ab1717 | `R/treeCut.R` | cat | `a3306d0c` |
| D23 | 12-16 16:58 | 4eb99095/ab1717 | `R/treeCut.R` | cat | `a3306d0c` |
| D24 | 12-16 16:58 | 4eb99095/ab1717 | `R/treeCut.R` | grep 'interpolate' | `a3306d0c` |
| D25 | 12-16 16:58 | 4eb99095/ab1717 | `R/treeCut.R` | cat | `a3306d0c` |
| D26 | 12-16 16:59 | 4eb99095/ab1717 | `R/treeCut.R` | sed | `a3306d0c` |
| D27 | 12-16 17:00 | 4eb99095/ab1717 | `R/treeCut.R` | sed | `a3306d0c` |
| D28 | 12-16 17:00 | 4eb99095/ab1717 | `R/cutreeDynamic.R` | grep 'coreSize\\\|core size\\\|CoreSize' | `a3306d0c` |
| D29 | 12-16 17:00 | 4eb99095/ab1717 | `R/cutreeWrapper.R` | grep 'coreSize\\\|core size\\\|CoreSize' | `a3306d0c` |
| D30 | 12-16 17:02 | 4eb99095 | `R/treeCut.R` | sed | `a3306d0c` |
| D31 | 12-16 17:18 | 4eb99095 | `R/treeCut.R` | sed | `a3306d0c` |
| D32 | 12-16 17:18 | 4eb99095 | `R/treeCut.R` | grep 'minClusterSize' | `a3306d0c` |

dynamicTreeCut, docs, licence and metadata files: 26 rows

| # | Time | Session | Path or query | Tool | Next commit |
|---|---|---|---|---|---|
| D33 | 12-16 16:50 | 4eb99095/ab1717 | `man/cutreeHybrid.Rd` | cat | `a3306d0c` |
| D34 | 12-16 16:50 | 4eb99095/ab1717 | `man/cutreeDynamic.Rd` | cat | `a3306d0c` |
| D35 | 12-16 16:52 | 4eb99095/ab1717 | `man/cutreeHybrid.Rd` | grep | `a3306d0c` |
| D36 | 12-16 16:52 | 4eb99095/ab1717 | `DESCRIPTION` | head | `a3306d0c` |
| D37 | 12-16 16:52 | 4eb99095/ab1717 | `DESCRIPTION` | grep 'licen' | `a3306d0c` |
| D38 | 12-16 16:54 | 4eb99095/ab1717 | `man/cutreeHybrid.Rd` | grep 'core' | `a3306d0c` |
| D39 | 12-16 16:54 | 4eb99095/ab1717 | `man/cutreeDynamic.Rd` | grep 'core' | `a3306d0c` |
| D40 | 12-16 16:54 | 4eb99095/ab1717 | `man/cutreeHybrid.Rd` | sed | `a3306d0c` |
| D41 | 12-16 16:54 | 4eb99095/ab1717 | `man/cutreeDynamic.Rd` | sed | `a3306d0c` |
| D42 | 12-16 16:56 | 4eb99095/ab1717 | `man/cutreeDynamic.Rd` | sed | `a3306d0c` |
| D43 | 12-16 16:56 | 4eb99095/ab1717 | `man/cutreeHybrid.Rd` | sed | `a3306d0c` |
| D44 | 12-16 16:56 | 4eb99095/ab1717 | `man/cutreeHybrid.Rd` | grep 'deepSplit' | `a3306d0c` |
| D45 | 12-16 16:56 | 4eb99095/ab1717 | `man/cutreeHybrid.Rd` | grep 'minClusterSize' | `a3306d0c` |
| D46 | 12-16 16:56 | 4eb99095/ab1717 | `man/cutreeHybrid.Rd` | grep 'item{minClusterSize' | `a3306d0c` |
| D47 | 12-16 16:56 | 4eb99095/ab1717 | `man/cutreeHybrid.Rd` | grep 'item{cutHeight' | `a3306d0c` |
| D48 | 12-16 16:56 | 4eb99095/ab1717 | `man/cutreeHybrid.Rd` | grep 'item{minSplitHeight' | `a3306d0c` |
| D49 | 12-16 16:56 | 4eb99095/ab1717 | `man/cutreeHybrid.Rd` | grep 'item{minGap' | `a3306d0c` |
| D50 | 12-16 16:58 | 4eb99095/ab1717 | `DESCRIPTION` | grep 'licen' | `a3306d0c` |
| D51 | 12-16 16:58 | 4eb99095/ab1717 | `man/cutreeDynamic.Rd` | sed | `a3306d0c` |
| D52 | 12-16 16:58 | 4eb99095/ab1717 | `man/cutreeHybrid.Rd` | sed | `a3306d0c` |
| D53 | 12-16 16:58 | 4eb99095/ab1717 | `man/cutreeHybrid.Rd` | grep 'item{deepSplit' | `a3306d0c` |
| D54 | 12-16 16:59 | 4eb99095/ab1717 | `man/cutreeDynamic.Rd` | sed | `a3306d0c` |
| D55 | 12-16 16:59 | 4eb99095/ab1717 | `man/cutreeHybrid.Rd` | sed | `a3306d0c` |
| D56 | 12-16 16:59 | 4eb99095/ab1717 | `man/cutreeHybrid.Rd` | sed | `a3306d0c` |
| D57 | 12-16 17:00 | 4eb99095/ab1717 | `man/cutreeHybrid.Rd` | grep 'mergeCriteria\\\|refHeight\\\|cores\\b\\\| | `a3306d0c` |
| D58 | 12-16 17:00 | 4eb99095/ab1717 | `DESCRIPTION` | grep '^Version\\\|^License\\\|^Authors\\\|^Packa | `a3306d0c` |

dynamicTreeCut, directory listings, globs and other paths: 23 rows

| # | Time | Session | Path or query | Tool | Next commit |
|---|---|---|---|---|---|
| D59 | 12-15 15:26 | f2e431ea | `.` | for | `dd7ec9f0` |
| D60 | 12-15 15:26 | f2e431ea | `.` | for | `dd7ec9f0` |
| D61 | 12-15 15:26 | f2e431ea | `.` | for | `dd7ec9f0` |
| D62 | 12-16 16:48 | 4eb99095 | `.` | ls | `a3306d0c` |
| D63 | 12-16 16:48 | 4eb99095 | `R` | ls | `a3306d0c` |
| D64 | 12-16 16:49 | 4eb99095/ab1717 | `R` | ls | `a3306d0c` |
| D65 | 12-16 16:49 | 4eb99095/ab1717 | `man` | ls | `a3306d0c` |
| D66 | 12-16 16:49 | 4eb99095/ab1717 | `R/*.R` | wc | `a3306d0c` |
| D67 | 12-16 16:49 | 4eb99095/ab1717 | `man/*.Rd` | wc | `a3306d0c` |
| D68 | 12-16 16:50 | 4eb99095/ab1717 | `man/*.Rd` | grep 'core\\b\\\|core size\\\|tie\\\|0\\.64\\\|0 | `a3306d0c` |
| D69 | 12-16 16:52 | 4eb99095/ab1717 | `.` | grep '0\\.64\\\|0\\.73\\\|0\\.95' | `a3306d0c` |
| D70 | 12-16 16:52 | 4eb99095/ab1717 | `R/*.R` | grep 'CoreScatter(' | `a3306d0c` |
| D71 | 12-16 16:52 | 4eb99095/ab1717 | `.` | grep -rn constants | `a3306d0c` |
| D72 | 12-16 16:52 | 4eb99095/ab1717 | `R/*.R` | grep | `a3306d0c` |
| D73 | 12-16 16:52 | 4eb99095/ab1717 | `.` | ls | `a3306d0c` |
| D74 | 12-16 16:53 | 4eb99095/ab1717 | `.` | python3 similarity_audit.py | `a3306d0c` |
| D75 | 12-16 16:54 | 4eb99095/ab1717 | `man/*.Rd` | grep 'tie\\\|core size\\\|coresize\\\|sqrt\\\|fi | `a3306d0c` |
| D76 | 12-16 16:58 | 4eb99095/ab1717 | `.` | git | `a3306d0c` |
| D77 | 12-16 17:00 | 4eb99095/ab1717 | `man/*.Rd` | grep 'coreSize\\\|core size\\\|CoreSize' | `a3306d0c` |
| D78 | 12-16 17:00 | 4eb99095/ab1717 | `R/*.R` | grep 'tie' | `a3306d0c` |
| D79 | 12-16 17:00 | 4eb99095/ab1717 | `man/*.Rd` | grep 'tie' | `a3306d0c` |
| D80 | 12-16 17:00 | 4eb99095/ab1717 | `.` | ls | `a3306d0c` |
| D81 | 12-17 09:33 | 178008ba | `.` | for | `none yet` |

#### (root) (15 rows)


(root), directory listings, globs and other paths: 15 rows

| # | Time | Session | Path or query | Tool | Next commit |
|---|---|---|---|---|---|
| R1 | 12-14 17:22 | a90d83e8 | `.` | ls | `fafc3fb6` |
| R2 | 12-15 14:23 | 52dea890 | `.` | ls | `80b73c63` |
| R3 | 12-15 15:26 | f2e431ea | `.` | ls | `dd7ec9f0` |
| R4 | 12-15 15:26 | f2e431ea | `$d/.git` | do | `dd7ec9f0` |
| R5 | 12-15 15:26 | f2e431ea | `$d/.gitnexus` | do | `dd7ec9f0` |
| R6 | 12-16 13:50 | 36da8a91 | `.` | ls | `b61aa89e` |
| R7 | 12-16 13:50 | 36da8a91 | `*` | for | `b61aa89e` |
| R8 | 12-16 14:11 | 36da8a91 | `.` | ls | `b61aa89e` |
| R9 | 12-16 14:36 | 36da8a91 | `*` | for | `b61aa89e` |
| R10 | 12-16 14:37 | 36da8a91 | `$d` | do | `b61aa89e` |
| R11 | 12-16 14:59 | 36da8a91/a58604 | `.` | ls | `b61aa89e` |
| R12 | 12-16 14:59 | 36da8a91/a58604 | `.` | find | `b61aa89e` |
| R13 | 12-16 16:48 | 4eb99095 | `.` | ls | `a3306d0c` |
| R14 | 12-16 16:55 | 4eb99095/ab1717 | `.` | . | `a3306d0c` |
| R15 | 12-17 09:34 | 178008ba | `references/hdwgcna/$r log -1 --format=%cI)` | do | `none yet` |

### Existing statements the table contradicts or cannot support

Existing text is left as it is. "Row" refers to the `#` column. A row shows access by command, not use in the code.

1. Reference table, dynamicTreeCut: "black-box oracle only".
   - Rows: 32 source rows on `R/treeCut.R`, `R/cutreeDynamic.R` and `R/cutreeWrapper.R`, D1 to D32 (by time 12-16 14:59 to 12-16 17:18), tools `grep`, `sed`, `cat`; 26 doc rows on `man/cutreeHybrid.Rd`, `man/cutreeDynamic.Rd` and `DESCRIPTION`.
   - The first dynamicTreeCut source row is D1 (12-16 14:59, subagent `a58604`); no source or doc row is earlier. Directory-level rows exist from 12-15 15:26:24 (`for` loops over all five checkouts, the index and sync step). The first commit that creates `dynamic_tree_cut.rs`, `fbd7c56f`, is dated 12-14 17:47.
2. Module header of `dynamic_tree_cut.rs`: "No dynamicTreeCut source was read".
   - Same rows as 1. They all come after `fbd7c56f` and before the later commits `a3306d0c` (12-16 17:20), `2af352b8`, `e54ed772`.
   - For the first version of the file, the logs show no dynamicTreeCut source or doc row. For the file as it now stands (after `a3306d0c`), the logs show treeCut.R access before the commit, so the unqualified sentence has no support in them. The added header line (`e54ed772`) and `5434e3f9` already say this in part.
3. Reference table, WGCNA_rs: "similarity audit only". Exposure table, `dynamic_tree_cut.rs` row: "published prose (Langfelder 2008) plus experiments `dev/probes/dtc_*`".
   - Rows: 78 source rows in WGCNA_rs, S1 to S78 (by time 12-16 14:59 to 12-16 17:02): `crates/wgcna-consensus/src/consensus_modules.rs, crates/wgcna-consensus/src/consensus_tom.rs, crates/wgcna-preservation/src/permutation.rs, crates/wgcna-stats/src/dynamic_tree_cut.rs, crates/wgcna-stats/src/hclust.rs, crates/wgcna-stats/src/lib.rs, crates/wgcna-stats/src/module_detection.rs, crates/wgcna-stats/src/scale_free.rs`. 41 are on `wgcna-stats/src/dynamic_tree_cut.rs`. They come from 3 sessions: `36da8a91/a58604`, `4eb99095/ab1717`, `4eb99095`, tools `Read`, `sed`, `grep`, `wc`, `python` span scripts.
   - The logs cannot say whether these direct reads were part of the similarity audit or the later review (`5434e3f9`); they show access by `sed` and `Read`, not only the audit script.
4. Reference table, py-hdWGCNA: "similarity audit only".
   - Rows: 6 rows (Y2, Y3, Y4, Y1, Y5, Y6), listings and `LICENSE`; no source row. The logs do not show what the audit script read inside py-hdWGCNA. Nothing in the table contradicts the sentence.
5. Reference table, hdWGCNA: "black-box oracle (installed from this checkout) and read for call arguments"; exposure table, `hdwgcna.rs` network construction: "consulted (parameter defaults, call arguments)".
   - Rows: 97 source rows, H1 to H97 (by time 12-14 17:24 to 12-17 09:29), on `R/ConstructNetwork.R, R/Metacells.R, R/ModuleConnectivity.R, R/ModuleEigengenes.R, R/ReassignModules.R, R/SelectNetworkGenes.R, R/SetupForWGCNA.R, R/SoftPowers.R, R/getters_and_setters.R, R/helpers.R, R/metacells.R`.
   - `ConstructNetwork.R` and `SoftPowers.R`: 28 rows, from 12-14 17:24, before `fafc3fb6`.
   - `ModuleEigengenes.R` (the exposure table marks `ModuleEigengenes` as read, installed source, for `hdwgcna_modules.rs`; the rows are in the checkout): 16 rows, from 12-15 15:39, with `sed`, `grep` and `Read`.
6. Exposure table, `hdwgcna_prep.rs`: "black box against the installed package; call arguments consulted".
   - Rows on `metacells.R`, `Metacells.R`, `SetupForWGCNA.R`, `SelectNetworkGenes.R`: 23 rows, H37 to H88 (by time 12-15 15:42 to 12-15 16:57), tools include `sed`, `awk`, `Read` and `grep` on `seed`. The rows show body-level access (displayed lines), which the log does not let me reduce to call arguments.
7. Exposure table, `module_programmes.rs` rows (`reassign_modules`, `hub_genes`, `reset_module_names`, `kme_matrix`): "read (installed source)".
   - Rows: 29 rows on `ReassignModules.R`, `ModuleConnectivity.R` and `getters_and_setters.R` in the reference checkout, H14 to H79 (by time 12-15 15:39 to 12-15 16:37). The table covers the checkout only; reads of the installed library are not in it. The logs do not say whether the "installed source" and the checkout were both read, or only one.
8. Reference table, WGCNA: "black-box oracle; installed source of some functions read".
   - Rows: 13 source rows in the checkout, W1 to W13 (by time 12-15 14:23 to 12-15 14:57): `R/Functions.R, R/blockwiseModulesC.R, R/internalConstants.R`; 12-15 14:23 to 14:57, before `0ed8bad8` and `80b73c63`. The rows show line ranges and `grep` patterns, not function names; which functions they cover is not determined here.
9. Exposure table, `hdwgcna.rs` rows "bicor: black box experiments" and "module merge and trimming: black box".
   - No row in the table names `bicor`, `mergeCloseModules` or `moduleMergeUsingKME`. The WGCNA rows in 8 show access to `Functions.R` and `blockwiseModulesC.R` without function names. The table can neither support nor contradict these two rows.
10. Preamble to the exposure table: "derived from the session record, not from a log of every file opened". The access log above is a log-derived list; the preamble is not contradicted. The 12-14 17:24:54 row and the six hand-added rows show the parser could not follow every command.

## Reference reading for the Harmony design (2026-12-17)

Facts only. Reading done to write `docs/superpowers/specs/2026-12-17-hdwgcna-harmony-design.md`. Line ranges are those displayed by the command or `Read`; the Claude Code logs for this session are the source of record.

### Files under `references/hdwgcna/hdWGCNA/` (commit `099a331`, GPL-3, displayed)

| File | Lines displayed | Tool | Looked for |
|---|---|---|---|
| `R/ModuleEigengenes.R` | 1 to 178 (comment lines filtered out), 180 to 262, and filtered extracts of 262 to 431 | `sed`, `grep` | signature of `ModuleEigengenes` and `ComputeModuleEigengene`, the `group.by.vars` branch, `RunHarmony` call, sign rule, `SetMEs`/`orderMEs` |
| `R/getters_and_setters.R` | 860 to 889 (`GetHubGenes`), 906 to 953 (`SetMEs`, `GetMEs`), 954 to 990 (`SetMELoadings`, `GetMELoadings`) | `sed`, `grep` | which MEs are returned, hub ranking |
| `R/ModuleConnectivity.R` | 13, 48, 60 to 72, 125 to 140 | `sed`, `grep` | default of `harmonized`, which MEs feed kME |
| `R/ReassignModules.R` | 8, 20 to 60 (comment lines filtered out), 110 to 121, 215 to 245 | `sed`, `grep` | which MEs feed reassignment |

### Installed packages (not under `references/`; the pinned library `projects/tmp/r-lib`)

| Package | What was run | Result recorded |
|---|---|---|
| harmony 2.0.5 | `Rscript`: `names(formals(...))` of `RunHarmony.Seurat` and `RunHarmony.default`; `deparse(body(RunHarmony.default))` filtered by `grep` for `nclust`, `theta`, `lambda`, `sigma`, `tau`, `do_pca`, `cos`, `scale` | argument names; defaults `sigma = 0.1`, `max_iter = 10`, `theta`, `lambda`, `nclust` rules in the body. The function body was displayed only where the pattern matched |
| Seurat 6.0.1 | `formals(getS3method("RunPCA", "Seurat"))`; a `RunPCA` run on a random 30-gene by 200-cell count matrix | `npcs = 50`, `weight.by.var = TRUE`; 29 PCs returned for 30 features |
| Zhou 2020 control object | `readRDS` of `~/.cache/bixverse-data/hdwgcna/Zhou_2020_control.rds`, `table(o$Sample)`, `table(o$cell_type)[1:6]` | sample and cell-type counts |

### Files of this repository read (for the API and call paths, not references)

`crates/bixverse-sc/src/sc_batch_correction/{harmony_v2,harmony,harmony_core,mod}.rs`, `crates/bixverse-sc/src/mc_generation/hdwgcna_modules.rs`, `crates/bixverse-methods/src/methods/{hdwgcna,module_programmes,dynamic_tree_cut}.rs`, `crates/bixverse-sc/examples/hdwgcna_zhou_modules.rs`, `dev/hdwgcna_phase2_reference.R`, `dev/export_hdwgcna_zhou.R`, `dev/gen_hdwgcna_fixtures.R`, `dev/hdwgcna/regen_*.sh`, `dev/hdwgcna/r-env/versions.tsv`.

Not read in this session: py-hdWGCNA, WGCNA, WGCNA_rs, dynamicTreeCut, and the source of harmony and Seurat beyond what is listed.

### Addendum: reads while building Harmony-corrected eigengenes (2026-12-17)

`references/hdwgcna/hdWGCNA/R/ModuleEigengenes.R`, lines 17 to 40, 76 to 128 and 196 to 262 re-displayed (`sed`) to implement the per-module PCA, the `RunHarmony` call and the sign rule. No other reference file was read. The R dumps were produced by running the pinned library (`projects/tmp/r-lib`) on the small and medium subsets with `dev/hdwgcna_phase2_reference.R`; the pre-existing outputs (`mes.f64`, `hmes.f64`, module and kME tables, hubs, UCell, `datexpr.f64`) were byte-identical to the earlier run.

## Reference reading for the soft-power fallback (2026-12-17)

Question: what happens when no candidate power reaches the scale-free cut. Reads, all by `grep -n` or `sed -n` on the checkouts under `references/hdwgcna/` (displayed, not copied):

| File | Lines | Why |
|---|---|---|
| `hdWGCNA/R/ConstructNetwork.R` (hdWGCNA `099a331`, GPL-3) | grep hits for `SFT.R.sq`, `soft_power`, `min_power`, `stop(`, `warning(`; lines 100 to 125 | the selection and what follows it |
| `hdWGCNA/R/getters_and_setters.R` | 725 to 737 | `GetPowerTable` returns the stored table |
| `WGCNA/R/consensusTOM.R` (WGCNA `61a2a7d`, `Version: 1.74` in `DESCRIPTION`, GPL-2.0-or-later) | grep hits for `power` and `checkPower`; lines 55 to 63 | the power check |
| `WGCNA/R/blockwiseModulesC.R` | grep hits for `checkPower`; lines 1457 to 1460; function headers between 1300 and 1500 | where the check sits in `blockwiseIndividualTOMs`, which `blockwiseConsensusModules` calls |
| `WGCNA/DESCRIPTION` | line 2 | version |

What the R code does (facts):
- `ConstructNetwork.R:107-108`: `if(is.null(soft_power) & !consensus){ soft_power <- GetPowerTable(seurat_obj) %>% subset(SFT.R.sq >= 0.8 & Power > min_power) %>% .$Power %>% min`, then `cat(... "Using soft_power = ", soft_power, "\n")`. The cut is the literal 0.8 there. Nothing tests for an empty subset.
- `min()` of an empty numeric vector is `Inf` with the warning "no non-missing arguments to min; returning Inf" (run in the pinned R 4.6.2).
- `ConstructNetwork.R:120-121` passes `power = soft_power` to `WGCNA::blockwiseConsensusModules`.
- `blockwiseModulesC.R:1459` (in `blockwiseIndividualTOMs`): `if ( checkPower & ((sum(power<1)>0) | (sum(power>50)>0) ) ) stop("power must be between 1 and 50.");` and `consensusTOM.R:60-61` (`.checkPower`): `if (any(!is.finite(power)) | (sum(power<1)>0) | (sum(power>50)>0) ) stop("power must be between 1 and 50.");`
- Run in the pinned WGCNA 1.74 (`R_LIBS` = the restored library): `blockwiseConsensusModules(list(list(data = d)), power = Inf, minModuleSize = 2)` on a 6 by 4 matrix stops with "power must be between 1 and 50.".

So R ends in an error, after one warning and one message that names `Inf`, and without the best fit or its power. The Rust `select_power` errors at the selection and names the best R2 reached above `min_power` and its power. `SoftPower::Fixed(p)` has only a `p > 0` check; R also rejects `p > 50`, which is not ported.
