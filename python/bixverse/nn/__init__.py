"""Neural network models trained straight off a bixverse store.

scVI (Lopez et al., 2018) for batch correction, on torch, MLX or JAX. `scvi`
trains on the raw counts of the HVGs and writes the embedding next to the PCA,
in `sc.cache.embeddings["scvi"]`, where the neighbours, the 2D embeddings and
the integration metrics pick it up by name. Importing this module needs no
framework; training on one needs its extra, `bixverse[torch]`, `bixverse[mlx]`
or `bixverse[jax]`.

```python
bv.pp.find_hvg(sc, hvg_no=2000)
fit = bv.nn.scvi(sc, "sample_id", backend="torch")
bv.graph.find_neighbours(sc, embd_to_use="scvi")
bv.nn.save_scvi(fit, "model.npz")
```

`bv.io.save` keeps the embedding but not the model; `save_scvi` keeps the
model, and `load_scvi` opens it on any of the backends.

scANVI (Xu et al., 2021) transfers labels on top: `scanvi` starts from the scVI,
trains on the cells that have a label and the ones that do not, and writes
`predicted_<column>` and `confidence_<column>` to the obs.

```python
fit = bv.nn.scanvi(sc, "cell_type", unlabelled="Unknown", pretrained=fit)
bv.nn.scanvi_predict(other_sc, fit)
```
"""

from ._api import load_scvi, save_scvi, scvi, scvi_elbo, scvi_embed
from ._params import (
    ScanviFit,
    ScanviHistory,
    ScanviParams,
    ScviFit,
    ScviHistory,
    ScviParams,
)
from ._scanvi import load_scanvi, save_scanvi, scanvi, scanvi_predict

__all__ = [
    "ScanviFit",
    "ScanviHistory",
    "ScanviParams",
    "ScviFit",
    "ScviHistory",
    "ScviParams",
    "load_scanvi",
    "load_scvi",
    "save_scanvi",
    "save_scvi",
    "scanvi",
    "scanvi_predict",
    "scvi",
    "scvi_elbo",
    "scvi_embed",
]
