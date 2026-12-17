# hdWGCNA coverage

Every export of hdWGCNA 0.4.13 (`Rscript dev/hdwgcna/coverage_exports.R`, 144 symbols) with its status in the Rust port at this branch. Statuses: `validated` (a parity test against the R function), `implemented` (equivalent, not separately validated), `partial` (a documented subset), `deferred` (a decision not to port), `missing`, `not applicable` (a Seurat accessor, plot or helper, or a Seurat-object wrapper whose computation is listed elsewhere).

Check that this list equals the export list (no symbol missing or duplicated):

```
diff <(R_LIBS=<lib> Rscript dev/hdwgcna/coverage_exports.R | sort -u) <(grep -oP '^\| `\K[^`]+' dev/hdwgcna/coverage.md | sort -u) && echo equal
```

Counts: validated 4, implemented 10, partial 9, deferred 2, missing 75, not applicable 44 (total 144).

`validated` here means validated on the fixtures and subsets listed in `validation.md`; Harmony-corrected eigengenes, the medium and reseeded R references, and platforms other than Linux x86_64 are pending (see there).

| Export | Status | Where, and limits |
|---|---|---|
| `AggregatePseudobulk` | missing | pseudobulk helpers exist in `cell_aggregation_utils.rs`; not wired |
| `AssignTFRegulons` | missing | enrichment, motif or TF-network feature; not ported |
| `AvgModuleExpr` | missing | average module expression; `calculate_aucell` or a mean over `module_gene_sets` would serve |
| `BinPseudotime` | missing | not ported |
| `CheckSeurat5` | not applicable | Seurat object check |
| `CheckWGCNAName` | not applicable | Seurat slot name check |
| `ConstructMetacells` | partial | kNN-window grouping (`group_knn_windows`, `build_metacells`) validated against R; no group-wise reduction choice (Harmony vs PCA) beyond the supplied embedding |
| `ConstructMetaspots` | missing | spatial metacells not ported |
| `ConstructNetwork` | partial | TOM, dynamic tree cut stage 1, merge, trim validated (`hdwgcna_chain`); no PAM stage; no consensus or multi-block run |
| `ConstructPseudobulk` | missing | same |
| `ConstructTFNetwork` | missing | enrichment, motif or TF-network feature; not ported |
| `corSparse` | validated | `kme_matrix` and `kme_from_store` tested against it (`test_kme_matches_corsparse`) |
| `DimPlotMetacells` | not applicable | plot |
| `DoHubGeneHeatmap` | not applicable | plot |
| `EnrichrBarPlot` | not applicable | plot |
| `EnrichrDotPlot` | not applicable | plot |
| `FindAllDMEs` | missing | same |
| `FindDifferentialRegulons` | missing | enrichment, motif or TF-network feature; not ported |
| `FindDMEs` | missing | Wilcoxon code exists elsewhere; not wired |
| `FindMajorIsoforms` | missing | not ported |
| `GetActiveWGCNA` | not applicable | Seurat accessor |
| `GetActiveWGCNAName` | not applicable | Seurat accessor |
| `GetAvgModuleExpr` | missing | see `AvgModuleExpr` |
| `GetDatExpr` | partial | datExpr is a plain matrix returned by 2A |
| `GetDegrees` | deferred | intramodular degree deliberately not ported (R zeroes a triangle; result depends on gene order) |
| `GetEnrichrRegulonTable` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `GetEnrichrTable` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `GetHubGenes` | validated | `hub_genes` validated, ties kept at the cut |
| `GetMELoadings` | missing | eigengene loadings are not returned |
| `GetMEs` | implemented | eigengene matrix returned by `single_cell_module_eigengenes` |
| `GetMetacellObject` | not applicable | Seurat accessor |
| `GetMetacellParams` | not applicable | Seurat accessor |
| `GetModulePreservation` | missing | not ported |
| `GetModules` | implemented | labels are a plain `Vec<usize>` |
| `GetModuleScores` | missing | stored scores of `ModuleExprScore` |
| `GetModuleTraitCorrelation` | missing | see `ModuleTraitCorrelation` |
| `GetModuleUMAP` | missing | see `RunModuleUMAP` |
| `GetMotifMatrix` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `GetMotifOverlap` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `GetMotifs` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `GetMotifScores` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `GetMotifTargets` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `GetMultiExpr` | missing | multi-group expression for consensus; not ported |
| `GetNetworkData` | not applicable | Seurat accessor |
| `GetPFMList` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `GetPowerTable` | implemented | `HdWgcnaResult` power table; no Seurat storage |
| `GetRegulonScores` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `GetTFEval` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `GetTFNetwork` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `GetTFRegulons` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `GetTFTargetGenes` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `GetTOM` | missing | `HdWgcnaResult` holds the power fits, labels, eigengenes and kME; the TOM is not returned |
| `GetWGCNAGenes` | implemented | gene selection result |
| `GetWGCNAParams` | implemented | `HdWgcnaParams` |
| `HubGeneNetworkPlot` | not applicable | plot |
| `MetacellsByGroups` | missing | not ported |
| `MetaspotsByGroups` | missing | not ported |
| `ModuleConnectivity` | partial | `kme_from_store` and `kme_matrix` validated, cell selection like `group.by`; `harmonized = TRUE` is `ModuleEigengenes::for_kme()` (Harmony eigengenes when given, kME gap to R 2.4e-2 to 2.9e-2 from Harmony noise); the `levels > 2` reassignment guard is the caller |
| `ModuleCorrelogram` | not applicable | plot |
| `ModuleCorrNetwork` | missing | enrichment, motif or TF-network feature; not ported |
| `ModuleEigengenes` | partial | `single_cell_module_eigengenes` validated against hdWGCNA (exact SVD and irlba); optional Harmony correction (`BatchCorrection`, `ModuleEigengenes::corrected`) validated on the Zhou small and medium references. Missing: `vars.to.regress` (TODO) |
| `ModuleExprScore` | missing | scores come from `calculate_ucell` or `calculate_aucell` (adapter shown in `hdwgcna_aucell_interop.rs` on the 0.15.0 branch); the hdWGCNA wrapper is not ported |
| `ModuleFeaturePlot` | not applicable | plot |
| `ModuleNetworkPlot` | not applicable | plot |
| `ModulePreservation` | missing | not ported |
| `ModulePreservationNetRep` | missing | not ported |
| `ModuleRadarPlot` | not applicable | plot |
| `ModuleRegulatoryHeatmap` | not applicable | plot |
| `ModuleRegulatoryNetwork` | missing | enrichment, motif or TF-network feature; not ported |
| `ModuleRegulatoryNetworkPlot` | not applicable | plot |
| `ModuleTopologyBarplot` | not applicable | plot |
| `ModuleTopologyHeatmap` | not applicable | plot |
| `ModuleTraitCorrelation` | missing | `cor_two_matrices` exists; the covariate handling is not ported |
| `ModuleUMAPPlot` | not applicable | plot |
| `MotifOverlapBarPlot` | not applicable | plot |
| `MotifScan` | missing | enrichment, motif or TF-network feature; not ported |
| `NormalizeCounts` | missing | enrichment, motif or TF-network feature; not ported |
| `NormalizeMetacells` | partial | `normalised_metacell_expression` covers the datExpr normalisation |
| `OverlapBarPlot` | not applicable | plot |
| `OverlapDotPlot` | not applicable | plot |
| `OverlapModulesDEGs` | missing | enrichment, motif or TF-network feature; not ported |
| `OverlapModulesMotifs` | missing | enrichment, motif or TF-network feature; not ported |
| `PlotDendrogram` | not applicable | plot |
| `PlotDifferentialRegulons` | not applicable | plot |
| `PlotDMEsLollipop` | not applicable | plot |
| `PlotDMEsVolcano` | not applicable | plot |
| `PlotKMEs` | not applicable | plot |
| `PlotModulePreservation` | not applicable | plot |
| `PlotModulePreservationLollipop` | not applicable | plot |
| `PlotModuleTraitCorrelation` | not applicable | plot |
| `PlotModuleTrajectory` | not applicable | plot |
| `PlotSoftPowers` | not applicable | plot |
| `ProjectModules` | missing | not ported |
| `ReassignModules` | partial | `reassign_modules` auto mode validated; manual modes missing; ties go to the lowest module (R errors) |
| `RegulonBarPlot` | not applicable | plot |
| `RegulonScores` | missing | enrichment, motif or TF-network feature; not ported |
| `ResetModuleColors` | missing | colour handling not ported |
| `ResetModuleNames` | validated | `reset_module_names` validated |
| `RunEnrichr` | missing | enrichment, motif or TF-network feature; not ported |
| `RunEnrichrRegulons` | missing | enrichment, motif or TF-network feature; not ported |
| `RunHarmonyMetacells` | missing | `harmony_v2` exists; adapter not written |
| `RunModuleUMAP` | missing | not ported |
| `RunPCAMetacells` | missing | PCA exists in core and sc; not wired |
| `RunUMAPMetacells` | missing | manifolds-rs exists; not wired |
| `scale01` | not applicable | internal helper |
| `ScaleMetacells` | missing | not ported |
| `SelectNetworkGenes` | partial | fraction rule (`select_genes_by_fraction`) validated; `variable` and `custom` gene selection missing |
| `SetActiveWGCNA` | not applicable | Seurat accessor |
| `SetAvgModuleExpr` | missing | same |
| `SetDatExpr` | partial | 2A prepares datExpr for the selected cells; no `group.by` for multiple groups beyond the caller |
| `SetDegrees` | deferred | same |
| `SetEnrichrRegulonTable` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `SetEnrichrTable` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `SetMELoadings` | missing | same |
| `SetMEs` | implemented | same |
| `SetMetacellObject` | not applicable | Seurat accessor |
| `SetMetacellParams` | not applicable | Seurat accessor |
| `SetModulePreservation` | missing | not ported |
| `SetModules` | implemented | same |
| `SetModuleScores` | missing | same |
| `SetModuleTraitCorrelation` | missing | same |
| `SetModuleUMAP` | missing | same |
| `SetMotifMatrix` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `SetMotifOverlap` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `SetMotifs` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `SetMotifScores` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `SetMotifTargets` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `SetMultiExpr` | missing | same |
| `SetNetworkData` | not applicable | Seurat accessor |
| `SetPFMList` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `SetPowerTable` | implemented | same |
| `SetRegulonScores` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `SetTFEval` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `SetTFNetwork` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `SetTFRegulons` | missing | accessor or store for a feature that is not ported (enrichment, motifs, TF networks, regulons) |
| `SetupForWGCNA` | not applicable | Seurat object set-up |
| `SetWGCNAGenes` | implemented | same |
| `SetWGCNAParams` | implemented | same |
| `shuffle_points` | not applicable | plotting helper |
| `TestSoftPowers` | validated | `test_soft_powers`, `select_power`; fixtures `hdwgcna_softpower_fixtures`, R `pickSoftThreshold`; `SoftPower::Auto` (bicor, R's range and minimum) picks R's power on the five Zhou references |
| `TestSoftPowersConsensus` | missing | consensus networks not ported |
| `TFNetworkPlot` | not applicable | plot |
| `TransferModuleGenome` | missing | not ported |
| `umap_theme` | not applicable | plotting helper |
