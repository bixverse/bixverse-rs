# Methods

What bixverse implements, with the vignette that shows each method in use.

| Topic | Methods | Vignette |
|---|---|---|
| Doublets and ambient RNA | Scrublet, boosted doublet detection, scDblFinder, CellSweep | [Doublets](vignettes/doublet_detection.ipynb), [CellSweep](vignettes/cell_sweep.ipynb) |
| Pearson residuals | Analytic residuals, scTransform | [Residuals](vignettes/single_cell_residuals.ipynb) |
| Nearest neighbours | Exhaustive, Annoy, HNSW, IVF, KmKnn, NN-Descent, PiPNN | [kNN searches](vignettes/knn_searches.ipynb) |
| Clustering | Leiden, Louvain, fast clustering | [Annotation](vignettes/cell_type_annotation.ipynb) |
| Embeddings | UMAP, ibUMAP, tSNE, densMAP, densNE, ForceAtlas2, [PHATE](api/embed.md) | [Visualisation](vignettes/single_cell_visualisation.ipynb) |
| Batch correction | fastMNN, Harmony v1 and v2, Seurat CCA and rPCA, BBKNN, [scVI](scvi.md) | [Batch correction](vignettes/single_cell_batch_corrections.ipynb) |
| Annotation and mapping | scType, Symphony, Seurat label transfer | [Annotation](vignettes/cell_type_annotation.ipynb), [ATAC](vignettes/atac_only.ipynb) |
| Differential expression | Wilcoxon, logistic regression, pseudobulk edgeR, NEBULA | [Expression](vignettes/differential_expression.ipynb) |
| Differential abundance | Milo, MELD | [Abundance](vignettes/differential_abundance.ipynb) |
| Metacells | hdWGCNA-style, SEACells, SuperCell, MetaCells2 | [Meta cells](vignettes/meta_cells.ipynb) |
| Gene sets and regulons | Module scores, AUCell, UCell, VISION, Hotspot, SCENIC, cisTarget, ULM and MLM, consensus NMF | [Gene sets and GRNs](vignettes/bag_of_genes_single_cells.ipynb) |
| Trajectories | MAGIC, PAGA, Palantir, scSLIDE | [Trajectories](vignettes/trajectory_inference.ipynb), [sample level](vignettes/sample_trajectories.ipynb) |
| Cell trees | Bonsai | [Bonsai](vignettes/bonsai.ipynb) |
| Cell communication | CellPhoneDB, NicheNet | [Ligand-receptor](vignettes/ligand_receptor.ipynb) |
| Multicellular programmes | DIALOGUE | [DIALOGUE](vignettes/dialogue.ipynb) |
| Multi-modal | WNN, DSB | [Multi-modal](vignettes/multi_modal_single_cells.ipynb), [ATAC with RNA](vignettes/atac_multiome.ipynb) |
| ATAC | MACS3 peak calling, AMULET, TF-IDF and LSI, [rLSI](api/atac.md), gene activity, peak to gene links | [ATAC](vignettes/atac_only.ipynb), [ATAC with RNA](vignettes/atac_multiome.ipynb) |
| Copy number | [Inference from expression](api/cnv.md) | |

Many of these also run on the GPU with `bixverse-gpu`; see the
[GPU API reference](api/gpu/index.md).
