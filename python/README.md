[![PyPI](https://img.shields.io/pypi/v/bixverse.svg)](https://pypi.org/project/bixverse/)
[![Docs](https://img.shields.io/badge/docs-latest-blue.svg)](https://bixverse.github.io/bixverse-rs/)
[![CI](https://github.com/bixverse/bixverse-rs/actions/workflows/python-test.yml/badge.svg)](https://github.com/bixverse/bixverse-rs/actions/workflows/python-test.yml)

# bixverse

A single cell suite for Python, with the numerics in Rust
([`bixverse-rs`](https://github.com/bixverse/bixverse-rs)).

It works on the store, not in memory, so it scales past what fits in RAM. On top
sit a minibatch loader and barebone scVI and scANVI that train straight off that store,
and a separate wheel with GPU twins of the expensive methods.

Docs, API reference and 27 vignettes: <https://bixverse.github.io/bixverse-rs/>

## Install

```bash
uv pip install bixverse                         # the suite
uv pip install "bixverse[embed,plots]"          # plus UMAP & co and matplotlib plots
uv pip install "bixverse[gpu]"                  # plus the GPU twins
uv pip install "bixverse[torch]"                # scVI and scANVI on torch; also [mlx], [jax]
uv pip install "bixverse[sparse]"               # scipy, for the scipy_csr exports
```

## Use

```python
from pathlib import Path

import bixverse as bv
import bixverse.embed

sc = bv.io.load_mtx(
    Path("experiments/pbmc3k"),
    bv.io.get_cell_ranger_params(bv.io.download_pbmc3k()),
)

bv.pp.find_hvg(sc, hvg_no=2000)
bv.pp.calculate_pca(sc, no_pcs=30)
bv.graph.find_neighbours(sc)
bv.graph.find_clusters(sc, res=1.0, name="leiden_clusters")
bv.embed.umap(sc)

bv.pl.embedding_plot(sc, "umap", "leiden_clusters", discrete=True)
markers = bv.de.find_all_markers(sc, "leiden_clusters")

bv.io.save(sc)
sc = bv.io.load_existing("experiments/pbmc3k")
```

An experiment is a directory and `SingleCells` a handle on it. Counts sit in two
compressed binary files, cell-major and gene-major, memory-mapped on read, so
each method pulls what it needs from the right one. obs and var live in a DuckDB
next to them and come back as polars frames. QC doesn't delete anything:
`sc.set_cells_to_keep()` decides which cells every later step sees. Functions take
the experiment first and write into it, and the cache tracks what has gone stale.

Need it in ScanPy? `bv.io.save_h5ad(sc, "out.h5ad")` (or `save_zarr`) streams
the kept cells out of the store in batches, so the matrix never sits in memory
whole. `genes=` takes indices or ids and writes only those, in that order.
`bv.io.to_anndata(sc)` builds the object in memory, and
`bv.io.add_to_anndata(sc, adata)` puts the results on one you already have
(`anndata` extra).

Everything reports progress by default. `verbose` takes `0` (`False`) for silent,
`1` (`True`) for progress and `2` for extra detail where the method has it.
`logging.getLogger("bixverse").setLevel(logging.WARNING)` silences the Python log
lines but not what Rust prints.

## What's in it

| Module | Contents |
| --- | --- |
| `bv.st` | the usual workflow, one call per step, from loading to comparing conditions |
| `bv.io` | h5ad, anndata Zarr, 10x h5, MTX and in-memory loaders, saving, h5ad, Zarr and Cell Ranger writers, store upgrades, archives, example data |
| `bv.qc` | gene set proportions, MAD outlier calls, fixed thresholds |
| `bv.pp` | HVGs, PCA, Pearson residuals and scTransform, MAGIC |
| `bv.graph` | kNN (the `ann-search-rs` indices, PiPNN included), neighbour graphs, Leiden and Louvain, fast clustering |
| `bv.embed` | UMAP, t-SNE, PHATE, densMAP, den-SNE, ForceAtlas2 (`embed` extra) |
| `bv.integrate` | fastMNN, Harmony v1 and v2, Seurat CCA and RPCA, BBKNN, kBET and friends |
| `bv.doublets` | Scrublet, boosted doublet detection, scDblFinder, empty droplets, CellSweep |
| `bv.de` | markers (Wilcoxon or logistic regression), pseudobulk with edgeR QL, NEBULA, Milo with neighbourhood groups, MiloDE, quasi-binomial proportions, MELD |
| `bv.annotate` | scType, Symphony reference mapping, Seurat label transfer |
| `bv.metacells` | SEACells, SuperCells, hdWGCNA-style and MetaCells2 meta cells |
| `bv.traj`, `bv.trees` | Palantir, PAGA, gene trends, scSLIDE sample trajectories; Bonsai cell trees |
| `bv.cnv` | copy number inference from expression (numbat's expression path) |
| `bv.pathways`, `bv.nmf` | module scores, AUCell, UCell, kNN score smoothing, VISION, Hotspot, SCENIC, decoupler-style activities; consensus NMF with gene scores, usage tests and meta-programmes |
| `bv.mm` | ADT counts, DSB and CLR, WNN |
| `bv.atac` | ATAC peaks or tiles from 10x h5 or fragments, fragment QC, AMULET, peak calling, TF-IDF, LSI, rLSI, gene activity |
| `bv.lr`, `bv.dialogue` | CellPhoneDB, NicheNet-style ligand-receptor; DIALOGUE |
| `bv.nn` | scVI and scANVI on torch, MLX or JAX (`torch`, `mlx`, `jax` extras) |
| `bv.pl` | matplotlib plots (`plots` extra) and the `extract_*` frames behind them |
| `bv.pipeline` | chained steps with `>>`, per-group pipelines |
| `bv.params` | every parameter set as a frozen dataclass |

`SingleCellsSubset` handles sub-clustering, `MetaCells` and `SingleCellsMultiModal`
go through the same functions.

## GPU

`bixverse-gpu` is its own wheel, on wgpu. Each module mirrors its CPU namesake,
takes the same objects and writes the same cache slots (bar Harmony and
fastMNN, which write `harmony_gpu` and `mnn_gpu`), so a pipeline swaps one
import for the other:

```python
import bixverse_gpu as bvg

bvg.pp.calculate_pca(sc, 30)
bvg.graph.find_neighbours(sc)
```

`bvg.gpu_available()` probes for an adapter. Without one the twins raise
`bixverse.BixverseError`.

### MLX on Apple Silicon (experimental)

PCA, the kNN, fast clustering, Harmony and SEACells can also run on MLX via
mlx-c instead of wgpu. The PyPI wheel does not carry it, so build both wheels
from a checkout with mlx-c installed:

```bash
brew install mlx-c                 # or point MLX_C_PREFIX at an install
cd bixverse-rs/python
uv sync --group dev
uv run --no-sync maturin develop --release
cd gpu && uv run --no-sync maturin develop --release --features mlx
```

Then pass `backend="mlx"`; the default stays `"wgpu"`:

```python
bvg.mlx_available()  # True in this build
bvg.pp.calculate_pca(sc, 30, backend="mlx")
bvg.graph.find_neighbours(sc, backend="mlx")
```

MLX runs in f32. `backend="mlx"` on a build without it raises
`bixverse.BixverseError`; `--features mlx` without mlx-c fails the build. After
a `brew upgrade mlx-c`, rebuild.

## Loader and scVI

`CellLoader` streams shuffled minibatches off the cell-major store. A feeder thread
decodes ahead of your training step with the GIL released, and nothing gets
materialised in memory.

```python
reader = bv.CellReader(str(sc.cells_path))
loader = bv.CellLoader(reader, batch_size=256, layer="norm", seed=42)

for batch in loader:
    x = batch.scipy_csr()  # (256, n_genes) CSR
```

Pass an index array for a train / validation split and `genes=` to subset or
reorder the columns. `cell_ids` on a batch joins per-cell covariates back on after
the shuffle. Batches are sparse by default and you want that: a dense batch pays a
zero-fill and a scatter over `batch_size * n_genes` floats, however few counts it
holds.

Store bigger than your RAM? A full shuffle then reads single cells from all over
the disk. `shuffle_block=64` shuffles blocks of 64 neighbouring cells instead,
which come off the disk in larger reads. The order is less random than a full
shuffle.

A few things to watch:

- Cell-major stores only. A gene-major file raises on construction.
- `Ctrl-C` can't interrupt a batch mid-decode, because the GIL is released while
  the feeder works.
- The reader hints random access: right for a shuffled loader, wrong for a
  sequential full scan.

`bv.nn` trains scVI on the experiment itself, on torch, MLX or JAX, with scvi-tools
1.5.1's defaults. The tests load a trained scvi-tools module into it and check that
it reproduces the loss.

```python
bv.pp.find_hvg(sc, hvg_no=2000)
fit = bv.nn.scvi(sc, "sample_id", backend="torch")  # obs column with the batch
bv.graph.find_neighbours(sc, embd_to_use="scvi")

bv.nn.save_scvi(fit, "model.npz")
fit = bv.nn.load_scvi("model.npz", backend="jax")  # opens on any backend
```

The HVG counts are held in memory if they fit into `memory_gb` (8 by default).
Past that, training reads the store in shuffled blocks. Or pass
`hvg_file="hvg_counts.bin"`: the first run writes the HVG counts to a small file of
their own, and training reads that in a full shuffle. Later runs on the same cells
and genes use it again.

scANVI transfers labels on top of it. Cells with null in the label column get theirs
from the ones that have one:

```python
bv.nn.scanvi(sc, "cell_type", pretrained=fit)  # predicted_ and confidence_cell_type
```

The docs have the details and the [validation against scvi-tools](https://bixverse.github.io/bixverse-rs/scvi/).

## Agent skill

The wheel ships an Agent Skill that teaches coding
agents (Claude Code, Codex) the bixverse API. Install it from the project's
environment, so it matches the bixverse version the project uses:

```bash
uv run bixverse skill install --project                # ./.claude/skills
uv run bixverse skill install --project --agent codex  # ./.agents/skills
uv run bixverse skill status                           # installs and versions
```

Drop `--project` to install for your user instead (`~/.claude/skills`,
`~/.agents/skills`). From Python: `bv.install_agent_skill()`. Each install is
stamped with the package version, and `import bixverse` warns when an installed
copy is outdated; `--force` updates it.

## Vignettes

26 notebooks. Start with "Thinking the bixverse way" and "Analysing PBMCs". Each is a jupytext `.py` in
`docs/vignettes/` with its executed `.ipynb` next to it, and the data sets download
themselves on first use.

```bash
uv sync --group dev --group vignettes
uv run python dev/vignettes.py execute                   # all of them
uv run python dev/vignettes.py execute pbmc_single_cell  # or by name
```

## Development

```bash
uv sync --group dev
uv run maturin develop --release
uv run pytest tests -q
```

`tests/test_r_interop.py` checks that a store written by R opens in Python and
the reverse; it skips without Rscript and the bixverse R package. The GPU wheel
builds from `gpu/`.
