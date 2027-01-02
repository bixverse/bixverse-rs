# Changelog

Versions here track the Python package, not the `bixverse-rs` crate. A wheel
reports the crate it vendored as `bixverse.__core_version__`.

## 0.8.0

Builds against the `bixverse-rs` workspace at 0.16.1. scVI moves onto the
experiment object. Results do not change at the same seed, unless the training
counts exceed `memory_gb`.

**Breaking**

- `bv.nn.train_scvi` and `bv.nn.scvi_latent` are gone. `bv.nn.scvi(sc, "sample_id")`
  trains on the HVGs of a `SingleCells` or subset and writes the embedding to
  `sc.cache.embeddings["scvi"]`. `bv.nn.scvi_embed` embeds with a trained model.
- `bv.nn.scvi_elbo` takes the experiment first, then the fit, and reads the batches
  from the obs column used in training.
- `ScviFit.genes` (store indices) is now `ScviFit.gene_ids`. `ScviFit` also has
  `batch_column`.

**Features**

- `bv.nn.save_scvi` and `bv.nn.load_scvi` keep a model in one `.npz`, which opens on
  any of the three backends.
- scVI holds the training counts in memory up to `memory_gb` (8 by default). Past
  that it reads the store in shuffled blocks of neighbouring cells.
- `hvg_file=` in `bv.nn.scvi` writes the counts of the modelled genes to a small file
  and trains off that in a full shuffle. Later runs on the same cells and genes use
  it again.
- `bv.nn.scanvi` trains scANVI on partly labelled cells, optionally from a trained
  scVI, and writes the predicted labels to obs. `bv.nn.scanvi_predict` labels another
  experiment, `bv.nn.save_scanvi` and `bv.nn.load_scanvi` keep the model.
- `bv.pipeline.step_scvi` and `bv.pipeline.step_scanvi`.
- `bv.CellLoader` takes `shuffle_block=` to shuffle blocks of neighbouring cells, for
  stores larger than memory.

**Changed**

- `bv.CellLoader` is faster. Batches do not change.
- `bv.nn` is imported with `bixverse`. The frameworks are still only imported when
  used.

## 0.7.0

Builds against the `bixverse-rs` workspace at 0.16.0 (ann-search-rs 0.15.1,
edge-rs 0.6.1).
SCENIC results differ at the same seed for all three learners, and cisTarget
results differ. `load_h5ad` from `raw.X` returns all raw genes.

**Features**

- `bixverse.standard`, also `bv.st`: the usual workflow with one call per step,
  from `load` to `markers`, plus `pseudobulk_de` and `nebula` to compare
  conditions.
- `bv.io.add_to_anndata` puts the results of an experiment on an existing
  `AnnData`. Nothing already on it is replaced.
- `bv.io.to_anndata` takes `cells=`, a `SingleCellsSubset`, and `lazy=True` for
  dask-backed counts. The `anndata` extra now pulls in dask.
- `bv.io.read_mtx_csr` reads a plain or gzipped mtx into an in-memory cells x
  genes `CsrMatrix`, without QC or a store.
- `bv.io.get_array_dtype` returns the on-disk dtype of an array in an h5ad file
  or anndata Zarr store.
- The loaders take `overwrite=False` to refuse a directory that already holds an
  experiment.
- `bv.de.nebula` (and the GPU wheel's) takes cell indices in `cells_to_use`, next to
  ids.
- `bv.io.verify` checks every chunk of a store against its checksum.
- `bv.pathways.lm_activity_matrix`: ULM and MLM scores of a matrix or a named
  statistic, such as a DE result.
- `bv.nmf.spectra_score`: cNMF's gene scores and TPM spectra over every gene,
  and its usage refit, read with `get_scores`, `get_top_genes` and `get_data`.
- `bv.nmf.usage_test`: programme usage between two groups of samples, unpaired
  or paired, with a rank and a permutation test.
- `bv.nmf.match_programmes` pairs the programmes of two fits by their gene scores,
  and `bv.nmf.meta_programmes` finds the programmes that recur across samples,
  after Gavish et al. It ranks genes by `spectra_score` and has not been compared
  with another implementation.

**Changed**

- `load_multi_h5ad`, `load_multi_tenx_h5` and `load_multi_mtx` keep the gene
  columns of the files in `var`, which held `gene_id` only. Genes are still
  matched on `gene_id`. Where files disagree, text keeps the first value,
  numbers and flags are dropped, and a warning names the columns.
- The AnnData exports write every column `find_clusters` wrote as categories,
  whatever its name. They went by the names `leiden*` and `louvain*`.
- An experiment object raises once another load has replaced the files in its
  directory. It mixed the old counts with the new `obs`.
- A failed load leaves the experiment that was in the directory untouched.
- Looking up a gene or cell id that occurs more than once raises. It returned
  the last copy.
- `cells_to_use` of `bv.de.nebula` raises on an id that occurs more than once. It
  fitted every copy.
- Integer columns of `obs` and `var` beyond 32 bits are kept as 64-bit integers.
  They were null before. A column with values beyond 64 bits is skipped.
- The `bv.nmf` fits are faster. Results do not change.
- `bv.pathways.lm_activity` is faster and needs less memory. Results do not
  change. It warns when no gene id matches or a `mor` column is ignored, and MLM
  names the collinear sources.
- `bv.pathways.scenic_grn` is faster for all three learners, and so is the GPU
  wheel's for random forests and ExtraTrees.
- `ScenicGradientBoostingDefaults` with `n_features_split=0` tries a tenth of
  the TFs per split, as arboreto does, not all of them. Results differ.

**Fixes**

- `load_h5ad` from `raw.X` or a layer uses that slot's genes and layout. The
  counts were labelled with the genes of `X`. Reload affected experiments.
- `load_h5ad_norm` raises when the values do not rebuild into whole counts, or
  all rebuild into multiples of one number.
- Loads raise on fractional or negative counts, truncated files and damaged
  chunks.
- `cell_id_col` takes numeric columns. The ids are stored as strings, and a
  missing id raises.
- Replacing an experiment also removes its `counts.bxa` archive, which could be
  restored under the new cells.
- `obs` and `var` written by newer anndata versions load with their index.
- `bv.nmf` fits on a `SingleCellsSubset` no longer raise `IndexError`.
- A TF no longer predicts itself in `bv.pathways.scenic_grn`. Results differ for
  targets that are TFs.
- cisTarget counts the best-ranked gene of a motif in the recovery curve and the
  leading edge. Results differ.
- `bv.pathways.scenic_grn` raises when there are too few cells for
  `min_samples_leaf`.
- The GPU wheel's `scenic_grn` no longer drops nodes that could still split, and
  draws each TF at most once per node. Results differ.
- NaN labels count as missing, as nulls do, in the cell QC, the per-group
  pipelines and the DE designs.
- The DE functions raise on non-finite covariates and contrasts, empty groups and
  design columns that share a name.
- A failed rewrite of a gene activity store leaves the old one untouched, and an
  interrupted `bv.io.save` no longer leaves files that load as valid.
- The `bv.pl` extracts and plots keep one row per cell when cell ids repeat. Cells
  were drawn more than once, some with the values of another.
- `bv.io.save` raises `FileExistsError` instead of replacing saved results the
  object never loaded, as on one opened with `bv.SingleCells(dir)`. Reopen a
  saved experiment with `bv.io.load_existing`.
- `bv.de.nebula` (and the GPU wheel's), `bv.de.test_proportions` and the Milo
  tests raise when the last design term has one level and neither `coef` nor
  `contrast` is given. They tested another column.
- `bv.de.nebula` (and the GPU wheel's) shrinks the dispersions of all converged
  genes. Robust edgeR and limma fits, `bv.de.de_nhoods` and
  `bv.de.test_proportions` included, judge outliers as limma 4.0.1 does. Results
  can differ.

**Docs**

- The docs site is built with Zensical, and has a vignette for `bixverse.standard`.

## 0.6.1

Builds against the `bixverse-rs` workspace at 0.15.1. Results do not change.

**Features**

- `bv.de.find_markers` and `find_all_markers` return `mean1` and `mean2`, the
  mean normalised value of each group with zeros included. In
  `find_specific_markers` the summary gains `mean_ref` and `per_comparison`
  gains `mean_ref` and `mean_rival`.

## 0.6.0

Builds against the `bixverse-rs` workspace at 0.15.0 (ann-search-rs 0.15.0,
bonsai-rs 0.5.1, cnv-sc-rs 0.3.0, edge-rs 0.6.0) and needs the `manifolds-rs`
wheel 0.10.0 (crate 0.13.0). Results can differ at the same
seed for k-means and IVF with up to 200 centroids, Leiden, the sparse PCA,
for kNN searches by ulps, and for every embedding with the spectral init (`bv.embed.umap`, `densmap`,
`forceatlas2` by default), whose init now converges on large data.

**Features**

- `bv.de.de_nhoods` (MiloDE): edgeR QL within each Milo neighbourhood, with a
  BH and a spatial FDR per gene, returned as a `MiloDe`.
  `bv.de.get_milor_abundances(order="second")` builds MiloDE's
  neighbourhoods and `bv.de.filter_nhoods` thins them to a cover.
- `bv.de.group_nhoods`, `find_nhood_group_markers` and `test_nhood_group_dge`:
  miloR's neighbourhood groups and the expression tests on them.
- `bv.de.test_proportions`: edgeR's quasi-binomial test on cell population
  proportions per sample.
- `bv.de.find_markers`, `find_all_markers` and `find_specific_markers` take
  `tie_correct` for the Wilcoxon test. The default `True` leaves results
  unchanged, `False` gives scanpy's default.
- `bv.io.to_anndata` builds an `anndata.AnnData` in memory (new `anndata`
  extra), and `bv.io.convert` writes a saved experiment directory to h5ad or
  Zarr. `save_h5ad` and `save_zarr` take `layers=`.
- `bv.pathways.ucell` with `UcellParams`: UCell signature scores.
- `bv.pathways.aucell` and `ucell` take signed sets, `{"pos": [...], "neg":
  [...]}`, and return UCell v2's delta score; `AucellParams.w_neg` weighs the
  negative half.
- `bv.pathways.smooth_scores`: UCell v2's kNN smoothing for any score matrix.
- `EdgerQlParams` and `bv.de.test_nhoods` take `lfc` and `upshot`, a
  fold-change threshold on the QL test. The default `lfc=0.0` leaves results
  unchanged.
- `optimiser="ibumap"` and `"ibumap_moments"` in `bv.embed.umap`, and
  `"ibumap_gpu"` in the GPU wheel's UMAP. `"ibumap_mlx"` in both, with a
  `manifolds-rs` built with its `mlx` feature.
- `bv.io.upgrade_sc_store` takes `target_size` for a store whose header lacks
  it, so its norms drop instead of widening to f32. A norm one f16 step off
  its recompute drops too, so such entries move by that step.

**Changed**

- Meta cell methods run the single-cell implementations over the in-memory
  counts. Meta cell norms can move by an ulp, and meta cell `scenic_grn` with
  `correlated` batching keeps each batch within a gene cluster, so its
  importances differ at the same seed. Meta cell raw counts must be
  non-negative integers; fractional ones now raise.
- The internal `_bixverse.mc_*` functions take the raw and normalised layers
  (`raw, norm, indices, indptr, shape`); `mc_hvg`, `mc_pca` and
  `mc_scenic_grn` take cell or gene indices instead of a subset matrix.
- The p-values and FDRs of the Wilcoxon markers (`find_markers`,
  `find_all_markers`, `find_specific_markers`) and Hotspot are accurate in the
  far tail, so they differ slightly. Z-scores are unchanged.
- The cxds scores of `bv.doublets.scdblfinder` use the correct normal tail, so
  they and the doublet calls can differ at the same seed.
- `bv.integrate.calculate_kbet` with two batches no longer rejects because of
  a very rare batch. Scores and p-values differ.
- The Wilcoxon markers (`find_markers`, `find_all_markers`) use less memory
  on large stores. This does not change results.
- The GPU wheel's sparse PCA runs past the per-array device limit instead of
  refusing. Results are unchanged.
- `bv.io.upgrade_sc_store` writes a gene file it rebuilds from a v5 cell file
  with the requested codec instead of always lz4. Reads are unchanged.
- The `embed` extra and `bixverse-gpu` need `manifolds-rs` 0.10.0. UMAP,
  densMAP and ForceAtlas2 embeddings differ at the same seed. UMAP and densMAP
  run 200 epochs instead of 500 above 10,000 cells; `n_epochs=500` restores
  that.
- Leiden (`bv.graph.find_clusters`, and fast clusters with
  `algorithm="leiden"`) defaults to `local_moving="coloured"`. Partitions
  differ at the same seed; `local_moving="queue"` gives the previous ones.
  Louvain partitions on large graphs can differ too.
- The sparse PCA differs by ulps at the same seed, and now repeats bit for bit
  across runs, which it did not.
- `bv.qc.gene_set_proportions` reads only the set's genes from the gene file
  when the store has one. Results are unchanged. The internal
  `_bixverse.gene_set_perc` takes `f_path_gene` after `f_path_cell`.
- Loading a CSR h5ad reads the counts one time fewer, and h5 chunks inflate
  through libdeflate. Stores are unchanged.
- Loading data, Scrublet and scDblFinder are faster on stores that do not stay
  in the page cache (Docker, little memory). Not on Windows. Stores and results
  are unchanged.
- `bv.nmf.nmf_k_sweep` (CPU, GPU, MLX) seeds each rank from the rank, not its
  position in `k_range`. Sweep results differ at the same seed.
- `bv.nmf.stabilised_nmf` and the CPU consensus and sweep run their restarts
  on every thread of the pool, not half of them, so more fits can be in memory
  at once. Results are unchanged.
- Breaking: `bv.io.save_h5ad` and `save_zarr` default to `assay="norm"`, with
  the raw counts in `layers["counts"]`. `assay="raw"` gives the previous
  output.
- `bv.io.save_h5ad` and `save_zarr` keep the previous output when an export
  fails, and refuse to replace a directory that is not a Zarr store.
- `bv.doublets.scdblfinder` no longer hangs on cells without counts in the
  selected genes. Other results are unchanged at the same seed.
- Hotspot no longer fails when every cell has the same library size. Other
  results are unchanged.
- Hotspot with `model="bernoulli"` bins the library sizes as hotspotsc does, so
  its results differ. `"danb"` (the default) and `"normal"` do not change.

## 0.5.1

Builds against the `bixverse-rs` workspace at 0.14.0.

**Performance**

- Grouping and label handling no longer loop over cells in Python, so large
  objects are faster in `bv.qc.run_cell_qc` with `groups`, grouped Scrublet
  and scDblFinder, CellSweep, copy number references, DIALOGUE, Palantir gene
  trends, label transfer, Harmony and DE factor coding, and the QC, embedding
  and graph plots. Results are unchanged.

**Fixes**

- `bv.qc.run_cell_qc` no longer fails on a float32 metric with more than one
  group.

## 0.5.0

Builds against the `bixverse-rs` workspace at 0.14.0 (ann-search-rs 0.14.0,
bonsai-rs 0.5.0). Results can differ at the same seed for NN-Descent
cross-queries (BBKNN, Symphony, fastMNN, Seurat anchors), `"cagra"` in
`bixverse_gpu` and the Bonsai start tree above 4,096 cells. The
`"nndescent"` self-kNN is unchanged.

**Breaking**

- CSR row pointers (`indptr`) cross the Rust boundary as `int64` instead of
  `uint32`, so matrices past `2^32` values work. `CsrMatrix` still takes
  `uint32` and `uint64`, stores `int64` and refuses an `indptr` that does not
  start at 0 or decreases.
- `ef_budget` on every kNN parameter class is now `epsilon`, the NN-Descent
  query's search bound relaxation.
- The `embed` extra and `bixverse-gpu` need `manifolds-rs` 0.8.0.

**Features**

- `bv.traj.run_scslide` and `bv.traj.sample_diffusion_map` (`ScSlideParams`,
  `SampleDmParams`, also in `bv.params`): scSLIDE sample-level trajectories.
  `bv.traj.scslide_landmark_counts` counts over two embeddings you supply.
- `bv.io.download_ahern_covid` and the sample trajectories vignette.
- `knn_method="pipnn"` (CPU and `bixverse_gpu`), with `pipnn_r` and
  `pipnn_ef_search`; `bv.embed` and `bvg.embed` take `ann="pipnn"` /
  `"pipnn_gpu"`.
- `bv.cnv.infer_cnv` and `CnvParams`: copy number inference against labelled
  normal reference cells, out of core, loci from a GTF or a frame.

## 0.4.2

Builds against the `bixverse-rs` workspace at 0.13.0.

**Features**

- SEACells meta cells carry `other_data["converged"]`.

**Fixes**

- SEACells raises on a malformed kNN graph, a zero or non-finite bandwidth or
  an out of range `n_sea_cells` instead of panicking, and no longer panics
  when `n_sea_cells` is close to the number of cells. Results are unchanged at
  the same seed unless the initialisation used to come back short.

## 0.4.1

Builds against the `bixverse-rs` workspace at 0.12.0.

**Fixes**

- `doublets.scdblfinder` and the in-memory paths (subsets, metacells) allocate
  less. Results are unchanged at the same seed.

## 0.4.0

Builds against the `bixverse-rs` workspace at 0.11.0.

**Breaking**

- Loaders write store format v5, which 0.3.x and R builds on crates 0.10.x
  cannot read. A v4 store opens with a warning; a v3 store no longer opens.
  `bv.io.upgrade_sc_store` converts either and takes a directory for v3.
- `FastClusterDefault` and `KmeansDefaults` are gone from `bv.params`, and so
  is `NmfConsensusParams.kmeans_iters`.
- The parameter bundles are written in Python now, no longer generated from
  the R specs. `bixverse.params._generated` is `bixverse.params._specs`.
- `bv.io.load_tenx_h5(feature_type="Peaks")` raises; peaks load through
  `bv.atac.add_atac_tenx` or `bv.io.load_atac_tenx`.
- Opening an experiment checks that its cell and gene files belong together,
  and raises when they do not.

**Features**

- `bv.atac`, single cell ATAC on `SingleCellsMultiModal`: 10x multiome peaks
  or fragment files counted into peaks or tiles, fragment QC, AMULET
  multiplets, peak calling per group (a MACS3 `callpeak` port), TF-IDF, top
  features, LSI, LSI projection, rLSI integration and gene activity; TSS
  profiles and fragment length histograms, blacklist removal, closest-gene
  annotation, fragment file merging, `barcode_map` for barcodes that differ
  from the cell ids, and peak to gene links (`peak_to_gene`). Fragment
  passes raise when no cell id is a barcode of the file or the fragments
  share no chromosome name with the features, and warn on partial mismatches.
- `bv.SingleCellsAtac`, ATAC without RNA: `bv.io.load_atac_fragments` (cells
  from a barcode list, Cell Ranger's calls or a fragment count cut-off) and
  `bv.io.load_atac_tenx`. Every `bv.atac` function, the graph, embedding,
  marker and plot functions take it; `bv.io.load_existing` opens it.
- The ATAC state is rebuilt from the store on open; `bv.io.save` keeps only
  the LSI. `bv.atac.get_gene_activity` reopens the gene activity with the
  experiment's cell filter, which `set_cells_to_keep` now carries over.
- Plots: `bv.pl.tss_profile_plot`, `fragment_length_plot`,
  `lsi_depth_plot`; peaks on a plot with `expr_modality="atac"`;
  `feature_plot(expr_sc=...)` colours one object's embedding with another's
  expression; `joint_plot` takes axis labels.
- `transfer_labels_seurat(weight_owner=...)` checks the weight embedding keeps
  the query's cells.
- Methods that assume RNA counts refuse a gene activity store (residuals,
  doublets, Bonsai, gene set proportions) or warn on it, in both wheels.
- `modality="atac"` on `bv.graph`, `bv.embed`, `bv.integrate.harmony`, the
  WNN (`modality_2="atac"`, `embd_to_use_2="lsi"`), the marker functions and
  pseudobulk DE. Same for the GPU wheel's graph, embeddings and Harmony.
- The marker functions take `method="lr"`, Seurat's logistic regression test
  with the library size as covariate. `None`, the new default, picks `"lr"` on
  ATAC and `"wilcox"` on RNA.
- Harmony (v1, v2, the GPU twin and the pipeline steps) takes `embd_to_use`,
  so it corrects the ATAC LSI as well as a PCA.
- `bv.annotate.transfer_labels_seurat`: Seurat's CCA anchors and
  `TransferData`, RNA to RNA or RNA to gene activity.
- The h5ad loaders and readers take anndata Zarr stores (v2 and v3, Blosc
  included); `bv.io.save_zarr` writes one, `genes=` included.
- `bv.io.save_h5ad` takes `genes=` (indices or ids, in column order) and
  streams only those genes out of the store (#129).
- `bv.io.download_pbmc_multiome` (now with the ENCODE hg38 blacklist), a
  joint RNA and ATAC vignette and an ATAC-only vignette on it.
- `node_order` on `find_clusters` and the fast clustering bundles; the
  Harmony bundles take `k_means_algorithm` and `e_means_epochs`, fast
  clustering `km_type="emeans"` and `e_means_epochs`.

**Changed results**

- e-means is the k-means default of Harmony v1 and v2, fast clustering (also
  inside Boost and scDblFinder), SCENIC, DSB and NMF consensus, on CPU and
  GPU. Results differ at the same seed; `km_type="standard"` or
  `k_means_algorithm="lloyd"` gives Lloyd's back.
- Leiden runs 2 iterations by default (was 5) and Louvain coloured local
  moving, fast clustering included. Results differ at the same seed.
- Harmony v2 follows harmony2: `HarmonyV2Params.block_size` is 0.05 (was
  0.2), and the GPU twin estimates lambda per cluster and runs a fixed
  iteration count under Lloyd's. Results differ at the same seed.
- Harmony draws its block order once per run. Results differ at the same
  seed.
- rPCA and CCA integration search within-batch neighbours at `k + 1` and cap
  each cell at `k_weight` anchor pairs, as Seurat does. Results differ at the
  same seed.
- The normalised layer is read at f32, also from v4 stores, which gave f16
  before. Values differ slightly.
- `edge-rs` was updated to `0.4.0`. Results move slightly at the same seed.

**Fixes**

- `csc_mem_gb` also bounds the transpose of a streamed CSC h5ad, which held it
  whole before.
- `scrublet`, `boost`, `scdblfinder` and the GPU `scrublet` read a small cell
  selection, such as one `group_by` group, from the cell-based store instead
  of sweeping the gene-based one (#134). Same results at the same seed.

**Notes**

- The parity tests against R are gone; `tests/test_r_interop.py` only checks
  that a store written on one side opens on the other.

## 0.3.3

Builds against `bixverse-rs` workspace at 0.10.3.

**Features**

- Agent skill: `bixverse/_skill/` teaches coding agents the package API. It
  ships in the wheel. `bixverse skill install [--agent codex] [--project]`
  (or `bv.install_agent_skill()`) installs it; `bixverse skill status` lists
  installs.
- Installs are version-stamped; `import bixverse` warns when one is outdated.
  A test fails when the generated API index is stale.
- `bixverse-gpu`: an experimental MLX backend (mlx-c) on Apple Silicon. PCA,
  the kNN, fast clustering, Harmony and SEACells take `backend="mlx"`. Source
  build only (`--features mlx`, see the README); published wheels are
  unchanged. `bixverse_gpu.mlx_available()` probes it. Results on the default
  `backend="wgpu"` are unchanged.

## 0.3.2

Builds against `bixverse-rs` workspace at 0.10.3.

**Fixes**

- Takes the NEBULA-LN stage fix forward from the meta crate.

## 0.3.1

Builds against the `bixverse-rs` workspace at 0.10.1. R parity is tested against
bixverse 0.9.0 with the matching BBKNN changes.

**Fixes**

- `integrate.bbknn`: the default `trim` is `10 * neighbours_within_batch *
  n_batches`, as in the reference, and the stored kNN keeps the nearest
  `ceil(k / n_batches)` neighbours per batch instead of the `k` nearest overall.
  Both the kNN and the connectivities change on the defaults. Same for the GPU
  wheel.
- Batch correction vignette: the BBKNN section is rewritten. kBET and iLISI no
  longer count for BBKNN, and it is judged on graph weights and cluster mixing.

## 0.3.0

Builds against the `bixverse-rs` workspace at 0.10.0: `bixverse-core`,
`bixverse-methods`, `bixverse-sc` and `bixverse-sc-data`, plus `bixverse-gpu` and
`bixverse-sc-gpu` for the GPU wheel. R parity is tested against bixverse 0.9.0.

**Features**

- The single cell suite of the bixverse R package, ported, from loading and QC
  through integration, DE, meta cells, trajectories and pathways. `SingleCells`
  opens the same experiment directories as R, and parity is tested function by
  function. The README lists what each module holds.
- `bixverse-gpu`, a separate wheel (`gpu` extra) with GPU twins under the same
  module names.
- `bixverse.nn` on JAX (`bixverse[jax]`, `backend="jax"`): the same scVI as the
  torch and MLX backends. On 5963 PBMC cells x 2000 HVGs, 400 epochs on an M1
  Max: JAX on CPU 106 s against 202 s for torch on CPU, with the same held-out
  ELBO.
- `train_scvi` takes `verbose`: a tqdm bar over the epochs with the current loss,
  and at `2` one logged line per epoch.
- Log messages show without any logging setup, unless the root logger has
  handlers. `logging.getLogger("bixverse").setLevel(logging.WARNING)` silences
  them.
- 22 vignettes as executed notebooks, API reference pages and a rewritten README.

**Notes**

- `duckdb`, `polars` and `tqdm` are now required dependencies.
- The 2D embeddings need `manifolds-rs` 0.6.0. UMAP and densMAP take its
  `optimiser="sgd_parallel"` (lock-free SGD, not reproducible run to run), and
  `n_epochs` defaults to `None`: 500, or 200 for the SGD optimisers above
  10,000 cells. A cached kNN wider than `n_neighbors` is cut to it. PHATE runs
  its own `6k + 5` wide search by default (`use_knn=False`), so it no longer
  matches R's PHATE, which reuses the cached kNN.
- `bixverse_gpu.embed` has `umap`, `densmap`, `tsne` and `phate`.
- Harmony v2 is the default: `bv.integrate.harmony`, `step_harmony` and
  `build_symphony_ref` without `harmony_params` run it, and it lands under
  `"harmony"`. The original is `harmony_v1` (`step_harmony_v1`, under
  `"harmony_v1"`). The GPU twin is `bixverse_gpu.integrate.harmony`. In
  bixverse 0.9.0 `harmony_sc` is still v1, so R's `"harmony"` is Python's
  `"harmony_v1"`. Both v2s estimate lambda per cluster by default
  (`use_dynamic_lambda=True`); bixverse.gpu's R spec still says `FALSE`.
- Every binding takes NumPy input in C order only and raises `ValueError` on a
  Fortran-ordered array, which was read silently transposed. `KnnGraph` copies
  its arrays to C order, so a hand-built graph needs no care.
- `save_h5ad` writes `varm/PCs` on the genes the PCA ran on (the cache keeps
  them as `pca_genes`), and only with a fresh `X_pca`; it used to place the
  loadings on the current HVGs.
- `add_obs` / `add_var` warn when replacing a column would set values of rows
  the new frame does not cover to NULL, e.g. writing QC metrics of the kept
  cells back over a column every cell had.
- `io.save` drops the residual model (it is not persisted yet) but keeps what
  was built from it valid on load: a residual PCA and its kNN no longer come
  back stale.

## 0.2.1

Requires `bixverse-sc-data` 0.9.1.

**Features**

- Smaller wheel: depends on `bixverse-sc-data` without its `analysis` feature,
  which drops `faer`, `ann-search-rs`, `statrs` and `wide` from the build.

## 0.2.0

Requires `bixverse-sc-data` 0.9.0.

**Features**

- Reads stores of file version 4, the new format of the crate: delta
  bit-packed chunks that are about five times smaller on disk. Stores of
  version 3 keep opening, so no existing file needs converting.
- Cold reads prefetch their byte range into the page cache with large
  parallel reads (unix), which roughly doubled cold read throughput on the
  stores measured.

**Notes**

- Version 4 files are not readable by wheels built against `bixverse-sc-data`
  0.8.x.

## 0.1.1

Requires `bixverse-sc-data` 0.8.0.

**Features**

- Leverages the redesign of the crate into smaller subcrates.

## 0.1.0

First release.

- `CellReader` opens a bixverse binary sparse store and reports its shape,
  layout and normalisation target size.
- `CellLoader` iterates a cell-major store in minibatches. One feeder thread
  decompresses ahead of the consumer into a bounded queue, with the GIL
  released while it works. Each pass reshuffles and spawns its own feeder, so
  concurrent passes do not share state.
- Batches are sparse CSR by default. On a 20k x 20k store at 10% density the
  dense layout measured 53% slower per epoch, which is what settled the
  default.
- `Batch.scipy_csr()` rebuilds a batch as a `scipy.sparse.csr_matrix` over the
  same buffers.
- Errors from the crate surface as `BixverseError` and `SparseFileError`, with
  missing and unreadable files mapping to the built-in `OSError` hierarchy.
- `CellLoader(genes=...)` loads a gene subset in the order given, on both the
  sparse and the dense path, and every `Batch` carries `cell_ids`, the store
  index of each row, so per-cell covariates can be joined back on.
- `bixverse.nn`: a barebone scVI trained straight off a store, on torch
  (`bixverse[torch]`) or MLX (`bixverse[mlx]`, Apple Silicon). `train_scvi`,
  `scvi_latent` and `scvi_elbo`, with scvi-tools 1.5.1's defaults (ZINB or NB,
  observed library size, gene-wise dispersion). A trained scvi-tools module
  loads into it and reproduces its loss to `rtol = 1e-5`. On 5257 PBMC cells
  x 2000 HVGs, 400 epochs on an M1 Max: scvi-tools on MPS 170 s, ours on MPS
  74 s, ours on MLX 31 s, with held-out ELBO and integration metrics inside
  scvi-tools' seed-to-seed spread.
