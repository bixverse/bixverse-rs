# Dynamic Hybrid Tree Cut (stage 1 only): clean-room specification

Prepared from published prose only. No source code of dynamicTreeCut, WGCNA or
any port was read. Where the prose is silent the item is listed as UNSPECIFIED
(section 4) and must be decided by the implementer and documented as an
independent design choice.

## 1. Sources consulted (access date 2026-12-14)

1. Langfelder P, Zhang B, Horvath S (2008) Defining clusters from a hierarchical
   cluster tree: the Dynamic Tree Cut package for R. Bioinformatics 24(5):719-720.
   https://doi.org/10.1093/bioinformatics/btm563 (redirects to
   https://academic.oup.com/bioinformatics/article/24/5/719/200751). Only brief
   prose was retrievable by the fetch tool; the detail is in the supplement.
2. Langfelder, Zhang, Horvath, "Dynamic Tree Cut: in-depth description, tests and
   applications" (supplementary PDF, as mirrored at)
   https://gds-yazarlab.bilkent.edu.tr/wp-content/uploads/Supplement.pdf
   Sections used: 2.2.1 (Step 1), 2.2.2 (Step 2), 3 (parameter choice),
   Appendix A (meaning of deepSplit). Referred to below as [SUPP].
3. CRAN reference manual (Rd help text), dynamicTreeCut, pages for cutreeDynamic
   and cutreeHybrid: https://cran.r-project.org/web/packages/dynamicTreeCut/dynamicTreeCut.pdf
   (also https://search.r-project.org/CRAN/refmans/dynamicTreeCut/html/cutreeHybrid.html
   and .../cutreeDynamic.html, read only as search summaries). Referred to as [MAN].
4. Search-result listing pages only (no code): https://cran.r-project.org/web/packages/dynamicTreeCut/index.html

Not accessed: any source tarball, GitHub repository, port or code dump. A
sources.debian.org link to an Rd file surfaced in search results and was NOT opened.

## 2. Algorithm

### 2.1 Input
- Average-linkage `hclust`-style tree on N objects: merge matrix (N-1 merges, each
  of singleton+singleton, singleton+branch or branch+branch), joining heights, and
  leaf order. [SUPP 2.2.1] describes the three merge types; [MAN] requires the
  dendrogram and, for the hybrid method, the distance matrix used to build it
  (`distM`). Without `distM`, cutreeDynamic warns and falls back to the "tree"
  method (out of scope here).
- Dissimilarities d(i,j) from `distM` are used for core scatter and (stage 2) the
  object/cluster assignment.

### 2.2 Parameters and defaults ([MAN] cutreeHybrid usage)
| name | default | meaning |
|---|---|---|
| minClusterSize (N0) | 20 | minimum number of singletons on a branch to be a cluster |
| deepSplit | 1 | integer 0-4 in [MAN] (0-3 in [SUPP]); higher = more, smaller clusters |
| cutHeight (h_max in SUPP) | NULL -> 99% of the range between the 5th percentile and the maximum joining height | maximum joining height considered |
| maxCoreScatter | NULL | relative threshold, see 2.3 |
| minGap | NULL | relative threshold, see 2.3 |
| maxAbsCoreScatter | NULL | absolute core scatter; if given overrides maxCoreScatter |
| minAbsGap | NULL | absolute gap; if given overrides minGap |
| minSplitHeight | NULL (documented: defaults to zero), fraction of (cutHeight - refHeight); used only if minAbsSplitHeight is NULL | branches merging below this height are automatically merged |
| minAbsSplitHeight | NULL | absolute version of the above |
| externalBranchSplitFnc, minExternalSplit, ... | NULL | optional user-supplied branch dissimilarity; out of scope |
| pamStage etc. | TRUE / ... | stage 2; out of scope for this spec (described in 2.6 for context only) |

refHeight = 5th percentile of the joining heights (used instead of the minimum "for
reasons of stability", [MAN]; [SUPP] fn.1: "in practice the difference is minimal").

### 2.3 Relative vs absolute thresholds and deepSplit mapping
[MAN] Details:
- absolute max core scatter d_max = maxCoreScatter * (cutHeight - refHeight) + refHeight
- absolute min gap g_min = minGap * (cutHeight - refHeight)
- maxAbsCoreScatter / minAbsGap, if supplied, override these.
- minSplitHeight is likewise a fraction of (cutHeight - refHeight) (absolute value
  = relative value * that difference; the additive refHeight is not stated for it, see UNSPECIFIED).

[SUPP] Appendix A: deepSplit only provides a shortcut for setting g_min and d_max.
With h_min = 5th percentile of joining heights and h_max the maximum joining height:
- d_max = h_min + x (h_max - h_min), x = 0.64, 0.73, 0.82, 0.91 for deepSplit = 0, 1, 2, 3
- g_min = (1 - x)(h_max - h_min)
So x is the value taken by maxCoreScatter, and (1 - x) the value taken by minGap
(inference from [MAN]'s "mergeCriteria ... determined by deepSplit" together with
the formulas above). Higher deepSplit therefore allows larger core scatter and
smaller gaps. Qualitatively ([SUPP] sec. 3): 0 gives few, large, well-defined
clusters; 1-3 progressively more clusters; decrease minClusterSize when using higher
deepSplit. Default overall setting: hybrid, N0 = 20, deepSplit = 1.
If the user supplies the relative or absolute thresholds explicitly they are used
instead of the deepSplit-derived ones ([SUPP]: "the shape parameters can be set directly").

### 2.4 Cluster criteria for a branch ([SUPP] 2.2.1)
A branch is a cluster iff ALL hold:
1. it has at least N0 singletons;
2. all its joining heights are <= h_max (cutHeight);
3. its gap g > g_min;
4. its core scatter dbar <= d_max.

Definitions:
- core: the lowest-merged objects of the branch. Core size
  n_c = min( int( N0/2 + sqrt(N - N0/2) ), N ), N = number of objects in the branch.
  (The superscript/root layout is garbled in the PDF text extraction; the square
  root form is reconstructed and verified against the paper's worked examples:
  N0 = 8, N = 8 gives 6; N0 = 8, N = 400 gives 23.)
- core scatter dbar: mean of all pairwise dissimilarities among core objects.
- gap g: dbar minus the joining height at which the branch attaches to the rest of
  the dendrogram (as stated: "the difference between dbar and the joining height where the cluster
  attaches to the rest of the dendrogram"; sign/direction of the difference is as
  printed, see UNSPECIFIED).

### 2.5 Bottom-up traversal ([SUPP] 2.2.1)
Visit merges from first (lowest) to last (top):
1. singleton + singleton: start a new branch containing both.
2. singleton + branch: add the singleton to the branch (unless the branch is closed, see 4).
3. branch + branch: test both against 2.4.
   - if at most one satisfies the criteria: merge them into one branch;
   - if both satisfy: declare both closed (final basic clusters); no more objects
     are added to them in this step.
4. Objects joining the dendrogram directly above a merge of two clusters are left
   unlabeled (the dendrogram does not say which cluster they are nearest). This is
   how label 0 arises in stage 1.
5. Branches that fail only the size criterion are "tiny clusters" ([SUPP] 2.2.2,
   [MAN] `smallLabels`: "failed ... only because of insufficient number of objects").
   They are flagged, not split, and are either all assigned together in stage 2 or
   all left unassigned.
6. minSplitHeight: branches merging below this height are automatically merged
   (i.e. no cluster test splits them).
Note [SUPP]: in the Hybrid variant N0 is the minimum size of the basic clusters of
step 1, not of final clusters.

### 2.6 Stage 2 (PAM-like; EXCLUDED from this spec, for context)
Optional; assigns unlabeled objects/tiny branches to the nearest basic cluster by
average dissimilarity (or medoid), if the dissimilarity is below maxPamDist
(default cutHeight) or below the cluster "radius" (max over members of mean
dissimilarity to the rest of the cluster); with pamRespectsDendro (default TRUE)
only clusters on the same branch are candidates. Implementing "no PAM stage" means
pamStage = FALSE: the output is the stage-1 labelling with label 0 for everything
unassigned, including tiny-branch members.

### 2.7 Output ([MAN])
- labels: integer vector; 0 = unassigned; label 1 = largest cluster, 2 = next largest, etc.
  (relabelling by decreasing size).
- cores: labels marking core objects of each cluster.
- smallLabels: labels for branches that failed only on size.
- mergeDiagnostics: one row per merge with the values of merge criteria; missing for merges involving a singleton.
- mergeCriteria: thresholds used (supplied or deepSplit-derived).
- branches: description of detected branch structure.

## 3. Discrepancies between published sources
- deepSplit range: [SUPP] says 0-3 for hybrid; [MAN] says 0-4 (or logical).
- Default cut height: [MAN] 99% of the range between the 5th percentile and the
  maximum joining height; [SUPP] "above the highest merge".
- [SUPP] states the default stage-2 maximum dissimilarity as "the maximum joining
  height h_min" (printed so; likely a typo) while [MAN] says maxPamDist = cutHeight.
- [SUPP] writes h_max for the cut height in the formulas of 2.3, [MAN] uses cutHeight
  and the formulas could differ when cutHeight != max joining height.

## 4. UNSPECIFIED (not pinned down by the published prose)
1. The x value (core scatter fraction) for deepSplit = 4 (and for logical TRUE/FALSE in hybrid mode). Only 0-3 are given. Extrapolating the 0.09 step gives 1.00 but this is NOT stated.
2. Whether the deepSplit-derived h_max in 2.3 is the maximum joining height or cutHeight.
3. Exactly how the "joining height where the branch attaches" is computed for a branch that has not yet merged (the height of the merge currently being tested?), and the sign convention of the gap, for both branches in a branch+branch merge.
4. Whether the gap/scatter conditions are tested on the branch as it stood before the merge, or on a hypothetical merged branch; and the order/tie-breaking when both branches pass.
5. The core: which objects count as "lowest-merged" (ordering by merge height? by order of joining? ties), and how the core is defined for branches that grew by singleton additions.
6. Whether the minimum-size criterion counts all objects on the branch including those added after closing; the handling of N < n_c, and rounding of int() (truncation assumed from the worked examples).
7. Exact semantics of "all joining heights are at most h_max" for branches and what happens to branches/objects above cutHeight (presumed unassigned, not stated).
8. How closed branches interact with singletons joining later directly above them, beyond "left unlabeled" (e.g. singleton + closed cluster, singleton + singleton above two clusters, repeated unlabeled joins).
9. What "branches merging below minSplitHeight are automatically merged" does when one branch is already a cluster, and whether minAbsSplitHeight uses the refHeight offset.
10. Default handling of "detectCutHeight": no argument of this name appears in the cutreeDynamic/cutreeHybrid manual pages consulted; the only documented cut-related argument is cutHeight (with the default above). Treat detectCutHeight as UNSPECIFIED.
11. Dimensionality/validity conditions: behavior for ties in heights, non-monotone (centroid) trees, N < N0, missing distM entries.
12. Percentile definition (interpolation method) for the 5th percentile of joining heights.
13. Tie-breaking in the final relabelling by cluster size (equal sizes) and the labels order of equal-size clusters.
14. Whether non-core members influence d_max or g (only the core is used for scatter per the prose); and how the core is recomputed as a branch grows.
15. The behaviour of externalBranchSplitFnc/minExternalSplit (the combined criterion with core scatter and gap) is only described as a user-supplied branch dissimilarity compared with minExternalSplit.
16. The 2008 Application Note body itself could not be retrieved in full; the Supplement is the primary description of the algorithm.
