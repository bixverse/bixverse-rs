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
"""

from ._api import load_scvi, save_scvi, scvi, scvi_elbo, scvi_embed
from ._params import ScviFit, ScviHistory, ScviParams

__all__ = [
    "ScviFit",
    "ScviHistory",
    "ScviParams",
    "load_scvi",
    "save_scvi",
    "scvi",
    "scvi_elbo",
    "scvi_embed",
]
