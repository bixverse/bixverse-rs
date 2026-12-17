# hdWGCNA reuse audit (Phase 2B detail, updated against 0.15.0), divergences from R, validation

Scope: single cell module characterisation after network construction (eigengenes, `orderMEs`, kME,
`ReassignModules`, `ResetModuleNames`, `GetHubGenes`). Branch `feat/hdwgcna`, local commits only.
References: hdWGCNA 0.4.13, WGCNA 1.74, Seurat 6.0.1, R 4.6.2.

## Layout

| File | Contents | Knows about |
|---|---|---|
| `bixverse-methods/src/methods/module_programmes.rs` | `kme_matrix`, `order_eigengenes`, `reassign_modules`, `hub_genes`, `reset_module_names`, `module_gene_sets` | label vectors, kME matrices, plain slices. No hdWGCNA, Seurat, store or `HdWgcnaParams` |
| `bixverse-sc/src/mc_generation/hdwgcna_modules.rs` | `single_cell_module_eigengenes`, `kme_from_store` | `SingleCellReading` only |

A function is in `module_programmes.rs` if it takes labels, a kME matrix and plain slices, and in
`bixverse-sc` if it reads cells. Programme labels use `0` = grey and kME column 0 = grey; the caller
maps a method's own level order onto that (the tests and the example do, with grey in every position).

## What is reused, and what is not

| Existing | Used in 2B | Why |
|---|---|---|
| `core::base::cors_similarity::column_pairwise_cor` | `order_eigengenes` | Pearson of the eigengene columns |
| `ml::clustering::hierarchical::linkage` | `order_eigengenes` | average linkage, SciPy-compatible merge pairs; 2A's module merge already uses it |
| `kme_matrix` (2A, private) | moved to `module_programmes`, now `pub` | unchanged body; the dense reference and the right tool for metacell-sized inputs. Still serial |
| `SingleCellReading::read_cell_raw` | both single cell functions | one raw read per cell and pass; no new reader |
| `scale_matrix_col`, `dense_covariance_svd` | tests only, as the dense reference | contract mismatch: both need a dense cells x genes block per module, `scale_matrix_col` has an sd floor and no upper clip. The streaming code keeps the zeros implicit instead (see below) |
| `hdwgcna_prep::normalised_metacell_expression` | not used | averages groups of cells; 2B needs the per-cell `data` layer |
| `store::chunk::norm_value` | not used | public but `f32`; R's `data` layer is `f64` and the parity target is 1e-13 |
| `calculate_aucell` (0.15.0: `calculate_aucell_metacells` and the other `*_mc` drivers are removed by #167), `calculate_ucell`, `calculate_module_scores_main` | not called by the library; `module_gene_sets` returns their gene-set type (`Vec<Vec<usize>>`) | modules score with no conversion layer. Shown by `hdwgcna_aucell_interop.rs` on `feat/hdwgcna-on-0.15`, see Classification |
| `fast_ranking` rank-sum, `dge_pathway_scores` | not used | module-level differential tests (DMEs) are not 2B |
| UCell, `InMemoryStore` developments | not on this branch | 2B depends on `SingleCellReading` only, so it should rebase cleanly; re-check when they land |

`ln_1p` is the platform one in `f64`, not `libm::log1p` as in `norm_value`: the platform value can
differ by one ulp between operating systems, far below every tolerance here, and these are transient
analysis results rather than a derived stored layer.

## New code and why it is necessary

- `order_eigengenes`, `reassign_modules`, `hub_genes`, `reset_module_names`: small, pure, nothing
  equivalent exists in the workspace (no `orderMEs`, no kME-driven membership change, no `slice_max`
  with ties).
- `module_gene_sets`: one pass, exact-capacity lists; the bridge from a label vector to the scorers.
- `single_cell_module_eigengenes`: Seurat `ScaleData` + PC1 without a cells x genes matrix. For a gene
  with mean m and sd s every zero entry has z0 = -m/s, which the upper clip cannot reach, so z = z0 +
  shift and only the non-zero entries have a shift. Z'Z is then a sparse accumulation plus rank-one
  corrections, the leading eigenvector of the genes x genes matrix gives `u1 d1 = Z v1` in a third
  pass. Cells are streamed three times (moments, cross-product, projections); memory is one
  genes x genes block per module and thread plus the cells x programmes output.
- `kme_from_store`: one sparse pass, `sum x e` with centred eigengenes; no cells x genes matrix.
  Takes the cell selection of `ModuleConnectivity(group.by, group_name)`.

## Candidates for a future `bixverse-enrich`

Nothing is created now.

- All of `module_programmes.rs`: it names no single cell type. `kme_matrix`, `reassign_modules`,
  `hub_genes`, `module_gene_sets` suit any method that yields a partition and a kME (hdWGCNA, CoReMo,
  Hotspot modules, cNMF programmes) and sit next to the gene-set scorers.
- `kme_from_store` and the eigengene kernel are generic over `SingleCellReading`; the eigengene part is
  hdWGCNA's scaling (upper clip 10) around a generic "first PC of a gene set". If UCell/AUCell are
  extended to take discovered programmes, `module_gene_sets` is the hand-off.
- Stays with hdWGCNA: the Seurat scaling constants and the level-name convention (`ResetModuleNames`).

## Deliberate divergences from R

1. **Tie for the highest kME in reassignment** goes to the lowest module index. R's `ReassignModules`
   fails there (`sapply` returns a ragged list, `strsplit` errors). Pinned by a test.
2. **No `length(levels) > 2` guard** in `reassign_modules`: it belongs to `ModuleConnectivity`, so the caller.
3. **`order_eigengenes` ignores `greyLast`**: hdWGCNA's columns carry module names, never `MEgrey`, so
   WGCNA's grey handling never triggers and every column takes part. A constant eigengene (no
   correlation; R's `orderMEs` stops with "NaN dissimilarity value") counts as uncorrelated with all others.
4. **Eigengene PC1 is the exact leading eigenvector** of Z'Z, not irlba. Measured against both (below).
5. **A constant gene** gets no scale (z = 0), as `ScaleData` does for an all-zero gene; a cell without
   counts counts as all zeros. An empty gene set yields a zero column. Overlapping or out-of-range
   gene sets are rejected.
6. **kME is 0** where the gene or the eigengene is constant (R's `corSparse` returns NaN there).
7. **Not ported: intramodular degree.** R zeroes the lower triangle of the adjacency before the row
   sums, so the result depends on gene order. Neither reproducing nor silently fixing it belongs in a
   port; hubs use kME, so nothing else needs it.
8. **Not ported: Harmony eigengenes (`group.by.vars`), `vars.to.regress`, UCell, colour names.**
9. **Single precision** is not used: R's `data` layer and every reference are `f64`.

Behaviour kept exactly: the clip is upper-only (`z > 10` set to 10, nothing below); sd uses `n - 1`;
reassignment uses a strict `< 0` test, never moves grey genes and recomputes nothing, so a gene moves
at most once; hubs keep ties at the cut (`slice_max`), exclude grey and read the post-reassignment
membership with the pre-reassignment kME.

## Leaf ordering and tie-breaking

`order_eigengenes` = columns in dendrogram leaf order of average linkage on `1 - cor`. At every
merge the child that is a single column comes first (two single columns: the lower index first),
otherwise the child formed by the earlier merge; this is the `hclust` / `fastcluster` convention and
the merge pairs from `linkage` (SciPy) are identical when no distances tie. Tied distances are
resolved as SciPy does, which is not guaranteed to match `fastcluster`; tied dendrograms are therefore
not covered by the R fixtures (3, 7 and 12 columns, no ties). Other deterministic rules: `hub_genes`
uses a stable sort, so equal kME stay in gene order; `reassign_modules` takes the first maximum.

## Validation

Toy (`dev/gen_hdwgcna_modules_fixtures.R`, `dev/gen_module_programmes_fixtures.R`, hdWGCNA 0.4.13):
five forced cases (a gene scaled above 10, a negative own kME that moves, an all-negative one that
goes to grey, a gene at z = -20 that Seurat leaves unclipped, grey in the middle) and crafted tables
for ties, boundaries and grey in every position. Every behaviour above has a mutation that fails at
least one test; the one exception, the explicit cell-range check, is an equivalent mutant because
the reader errors on an out-of-range cell too.

Dense reference (core's `scale_matrix_col`, `dense_covariance_svd`, `kme_matrix`) on degenerate input:
implicit zeros, an all-zero gene, a gene detected in one cell, an empty cell, an empty gene set,
genes outside every set, a target size other than 1e4, eigengenes on offsets of 1e4 and 1e8, a cell
subset in shuffled order, and the eigengene sign under gene shuffles.

Real subsets (`crates/bixverse-sc/examples/hdwgcna_zhou_modules.rs`, `dev/hdwgcna_phase2b_exact.R`),
nine distinct module sets (small and medium, the package's own run plus the reseeded runs; the
other `seed` directories reproduce seed 1 byte for byte and are not counted):

| Stage | Worst relative or absolute gap over all nine |
|---|---|
| Eigengenes against R's irlba (`mes.f64`) | 2.6e-14 |
| Eigengenes against an exact `svd()` (`mes_exact.f64`) | 6.2e-13 |
| kME (R's Harmony eigengenes in, group cells only) | 9.2e-14 |
| Hub genes: same genes, same order within modules; kME | 8.1e-15 |
| `ResetModuleNames` | all nine identical |
| `ReassignModules` | identical in all nine; genes moved: 0 in six, 1 in three |

The two R references differ from each other by the same 1e-13, so the Rust eigengene is as close to
either as they are to each other; the spectral gap of these modules is large, and a module with a
near-degenerate leading pair would separate irlba from the exact vector. Real data exercises
reassignment only weakly (at most one gene); the toy forces it.

Cost on the medium subset (5006 cells, 1000 network genes, 8 programmes): eigengenes 0.52 s, kME 13 ms,
peak resident set 0.63 GiB for the whole process, which includes the loaded count table.

## Not done or not checked

- Full-size data (the 5006-cell subset is the largest run); no scaling measurement beyond it.
- Harmony is out of scope, so kME is validated with R's Harmony eigengenes as input.
- Near-degenerate leading singular values, and dendrograms with tied distances, have no fixture.
- Workspace-wide clippy and the CI test sets are run separately (see the hand-back note).

## Status against 0.15.0 (review-0.15.0 = #168, merge `0e24feb4` on `feat/hdwgcna-on-0.15`)

Rechecked against the merged tree, not against the diff:

- #167 removed `calculate_aucell_metacells` and the per-metacell drivers; `calculate_aucell(reader, &[Vec<usize>], cells, params, verbose)` is the single entry. The earlier audit cited the removed names; fixed above.
- The in-memory store is `InMemoryCounts` (`bixverse-sc-data/src/store/in_memory.rs`; the name `InMemoryStore` is not a type). Both 2B functions take `SingleCellReading`, so they run unchanged on it (the whole 2B test set uses it) and on the file store.
- Metacell generation on 0.15.0: `bootstrapped_metacells_on_store`, `seacells_on_store`, `supercells_on_store`, `metacells2_on_store` (`mc_generation/generate.rs`), `aggregate_meta_cells` and the pseudo-bulk helpers (`cell_aggregation_utils.rs`). hdWGCNA's own kNN-window grouping (`identify_meta_cells`, `build_metacells`) is a different algorithm and stays.
- Scoring: `calculate_ucell(reader, &[UcellSignature], cells, params, streaming, verbose)`, `calculate_aucell_signed`, `smooth_scores_knn` (`sc_analysis/ucell.rs`).
- Harmony: `harmony_v2(pca: MatRef<f32>, batch_labels: &[Vec<usize>], &HarmonyParamsV2, seed, verbose) -> Mat<f32>`.
- All 2A and 2B tests pass on the merge (`compat-0.15.md`).

## Classification

Gap types: `exists` (call it), `adapter` (a few lines of glue), `orchestration` (sequence existing calls), `missing algorithm`.

| Capability | Existing function | Gap | Justification |
|---|---|---|---|
| Unsigned module score (AUCell) | `calculate_aucell` | exists | `&module_gene_sets(..)[1..]` is its argument; scores follow the own eigengene best for all three toy modules (`hdwgcna_aucell_interop.rs`) |
| Module score (UCell) | `calculate_ucell` | adapter | `UcellSignature { positive: set, ..Default::default() }`; same test, UCell correlation with the eigengene 0.95 to 0.97 on the toy |
| Signed scores | `calculate_aucell_signed`, `SignatureGenes` | exists | hdWGCNA modules are unsigned; not needed |
| kNN smoothing of scores | `smooth_scores_knn` | exists | not exercised here |
| Harmony on module eigengenes | `harmony_v2` | adapter, untested | takes `MatRef<f32>`; our eigengenes are `f64` cells x modules, so a cast, then batch labels. Parity with hdWGCNA's Harmony MEs is not measured |
| Single-cell module eigengene | `core::math::pca_svd`, `sc_processing::pca` | missing algorithm (kept) | contract mismatch: they need a dense cells x genes block; the streaming kernel keeps zeros implicit |
| kME | `kme_matrix` (dense), `kme_from_store` (streaming) | exists, two forms | see Duplication verdicts |
| Module ordering, reassignment, hubs, naming | none | missing algorithm | five small pure functions in `module_programmes.rs` |
| Scale-free fit, bicor, dynamic tree cut, merge and trim | `calc_tom`, `column_pairwise_cor`, `linkage` reused; the rest new | missing algorithm | Phase 1 |
| Cell grouping into metacells | `identify_meta_cells`; 0.15.0 metacell methods | exists | different algorithms; no overlap |
| Differential module eigengenes (DMEs) | Wilcoxon code exists in `core::math::stats`, `sc_analysis/dge_lr.rs`, `dge_pathway_scores.rs` | adapter, not verified | module eigengenes are a cells x modules matrix; whether a store-streaming Wilcoxon takes a dense matrix was not checked |
| Trait correlation | `cor_two_matrices` | exists | out of scope for this phase |
| `SetDatExpr`, group selection, the `levels > 2` guard of `ModuleConnectivity` | none | orchestration | the caller sequences the existing functions; `group_knn_windows`, `kme_from_store(cells)` cover the pieces |
| PAM stage, consensus networks, preservation, regulon scoring, intramodular degree | none | missing algorithm | degree deferred by decision |

## Duplication verdicts

| Pair | Verdict |
|---|---|
| `kme_matrix` (methods, dense, serial triple loop) and `kme_from_store` (sc, streaming) | Keep both: different inputs (a normalised dense matrix vs cells in a store). They share the constancy rule (`column_statistics`, same tolerance). |
| `kme_matrix` and core `cor_two_matrices` (O2) | Not replaced. Read, not measured: `cor_two_matrices` copies both inputs, scales with `scale_matrix_col` (own sd floor, no constancy tolerance) and does not clamp to [-1, 1], so constant columns and rounding differ from R's rule that the tests pin. A GEMM form could be faster; adopt only with a parity test and a benchmark. |
| `fold_cells` (private streaming fold in `hdwgcna_modules.rs`) and the streaming loops of Hotspot and the Wilcoxon code | Not compared: no shared helper was found and none was read closely enough to claim the same shape. Left alone. |
| `single_cell_module_eigengenes` and `sc_processing::pca` | Keep: dense vs implicit-zero. Documented divergence from the dense route, measured against it on degenerate input. |
| `order_eigengenes` linkage | Reuses core `linkage`; no duplicate. |
| hdWGCNA module labels, Hotspot `Vec<Option<usize>>` (`renumber_modules`), CoReMo `split_cor_mat_by_sign -> Vec<i32>` | Three label conventions exist. They are not duplicates of each other; they differ in how unassigned is encoded. Not read: cNMF `ConsensusClusters` beyond its type name. |

## Programme contract

What the shared functions in `module_programmes.rs` assume, and nothing more: labels are `Vec<usize>` with `0` = unassigned (grey); a kME matrix has one row per gene and column 0 for grey; gene sets are `Vec<Vec<usize>>`, grey first, indices into the store's gene axis. Hotspot's `Option<usize>` maps with `l.map_or(0, |m| m + 1)`; no trait or conversion type is added, because one adapter line per method is cheaper than an abstraction with one implementer.

## Enrichment extraction map

Nothing is created. One-way dependency checked by grep: `module_programmes.rs` imports only `bixverse_core` (`column_pairwise_cor`, `linkage`, `CoreErrors`), `faer` and `MethodsErrors`; `hdwgcna.rs` imports `column_statistics` and `kme_matrix` from it, never the reverse. If a `bixverse-enrich` crate is wanted, the boundary is `module_programmes.rs` (no single cell, store or hdWGCNA types) plus the scorer adapters. `kme_from_store` depends on `SingleCellReading` and would stay in `bixverse-sc`. Stays with hdWGCNA: `hdwgcna.rs`, `hdwgcna_prep.rs`, the Seurat scaling constants, `reset_module_names`' level convention. `dynamic_tree_cut.rs` names no hdWGCNA type and could sit in `bixverse-core::ml::clustering` if a second consumer appears.
