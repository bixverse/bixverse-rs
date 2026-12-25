"""The usual single-cell analysis, one call per step. Also reachable as `bv.st`.

Each call checks the request, runs the explicit `bv` function underneath and
stores its result, so you can mix both on the same experiment.

```python
import bixverse as bv
import polars as pl

sc = bv.st.load("experiments/pbmc", "filtered_feature_bc_matrix.h5")
bv.st.qc(sc)
bv.st.scdblfinder(sc)
bv.st.filter_cells(sc, ~pl.col("qc_outlier") & ~pl.col("predicted_doublet"))
bv.st.hvg(sc)
bv.st.pca(sc)
bv.st.neighbours(sc)
bv.st.cluster(sc)
bv.st.umap(sc)
res = bv.st.markers(sc, "leiden")
```

**Several samples.** Pass `batch_key`: the sample to `qc` and `hvg`, the capture
(lane) to the doublet step. After the PCA, correct the embedding and use it for
the neighbours:

```python
bv.integrate.harmony(sc, "donor")
bv.st.neighbours(sc, use_rep="harmony")
```

**Doublets.** `scdblfinder` trains a classifier on simulated doublets, `scrublet`
scores each cell by its simulated neighbours and is quicker. Both take the same
main arguments:

```python
bv.st.scdblfinder(sc, batch_key="lane", expected_doublet_rate=0.08)
bv.st.scrublet(sc, batch_key="lane", key_added="scrublet")
```

**What lands where.**

| Call | Writes |
|---|---|
| `load` | a new experiment on disk; cells and genes below `qc_params` are left out |
| `qc` | obs `qc_outlier`, `qc_outlier_mito` |
| `scdblfinder`, `scrublet` | obs `predicted_doublet`, `predicted_doublet_score` |
| `filter_cells` | the cell selection |
| `hvg` | `sc.map.hvg` |
| `pca`, `neighbours`, `umap` | `sc.cache` |
| `cluster` | obs `leiden` |
| `markers` | nothing, returns a polars frame |

**Gotchas.** `load`, `qc` and the doublet steps refuse to replace what is there
unless `overwrite=True`. `filter_cells` clears the HVG selection, so run `hvg`
after it. `umap` needs `pip install bixverse[embed]`.
"""

from bixverse._core.standard import (
    cluster,
    filter_cells,
    hvg,
    load,
    markers,
    neighbours,
    pca,
    qc,
    scdblfinder,
    scrublet,
    umap,
)

__all__ = [
    "cluster",
    "filter_cells",
    "hvg",
    "load",
    "markers",
    "neighbours",
    "pca",
    "qc",
    "scdblfinder",
    "scrublet",
    "umap",
]
