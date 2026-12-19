"""Experiments as `anndata.AnnData` objects, in memory or from a saved directory.

`to_anndata` builds the object from an opened experiment, `convert` writes a
saved experiment directory to h5ad or Zarr without keeping it open. pandas
and anndata are only imported inside `to_anndata`, so `import bixverse` needs
neither (the `anndata` extra installs them).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Literal, no_type_check

from beartype import beartype

from bixverse._core.io import load_existing
from bixverse._core.single_cells import Selection, SingleCells, get_counts
from bixverse._core.writers import (
    H5adColumn,
    _encode,
    _ids,
    _prepare_export,
    _resolve_layers,
    save_h5ad,
    save_zarr,
)
from bixverse._validate import Verbose

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandas as pd
    from anndata import AnnData

###########
# Helpers #
###########


@no_type_check  # beartype cannot resolve the typing-only pandas import
def _table(ids: list[str], columns: list[H5adColumn]) -> pd.DataFrame:
    """An obs / var table from the columns the writers encode.

    Categoricals come out as pandas categoricals, as when the file is read.
    """
    import pandas as pd

    index = pd.Index(ids)
    data = {}
    for name, kind, payload in columns:
        match kind:
            case "categorical":
                codes, levels = payload
                data[name] = pd.Series(
                    pd.Categorical.from_codes(codes, levels), index=index
                )
            case "string":
                # object, as anndata reads it back (pandas 3 would infer `str`)
                data[name] = pd.Series(payload, index=index, dtype=object)
            case "int" | "float" | "bool":
                data[name] = pd.Series(payload, index=index)
            case _:
                raise ValueError(f"Unknown column kind {kind!r}.")
    return pd.DataFrame(data, index=index)


##########
# Public #
##########


@no_type_check  # beartype cannot resolve the typing-only anndata import
def to_anndata(
    sc: SingleCells,
    *,
    assay: Literal["raw", "norm"] = "norm",
    layers: Mapping[str, Literal["raw", "norm"]] | None = None,
    genes: Selection | None = None,
) -> AnnData:
    """Build a scanpy-ready `anndata.AnnData` from an experiment.

    Holds what `save_zarr` writes and equals what `anndata.read_zarr` returns
    for it: the kept cells in ascending store order, `X` (log1p by default,
    as scanpy expects, with `uns["log1p"]` set), `layers["counts"]` raw, the
    obs / var tables and the cached embeddings and graph that still match
    the cells. Needs the `anndata` extra: `pip install "bixverse[anndata]"`.

    The object is built in memory straight from the store, without a
    temporary file. To keep memory low for a large experiment, pass `genes=`
    or use `convert` to write the file and open it with anndata.

    Args:
        sc: The experiment.
        assay: Which counts go into `X`: `"norm"` (log1p, the scanpy
            convention) or `"raw"`.
        layers: Extra layers as `{name: "raw" | "norm"}`. `None` is the
            scanpy convention, `{"counts": "raw"}` for `assay="norm"` and no
            layers for `assay="raw"`; `{}` writes none.
        genes: 0-based store indices or ids of the genes to keep, in the
            column order wanted. `None` keeps every gene.

    Returns:
        The AnnData object.

    Raises:
        ImportError: If anndata is not installed.
        ValueError: If `genes` repeats an entry.

    Examples:
        >>> adata = bv.io.to_anndata(sc)
        >>> sc_hvg = bv.io.to_anndata(sc, genes=hvg_ids, layers={})
    """
    try:
        import anndata as ad
        from scipy.sparse import csr_matrix
    except ImportError as e:
        raise ImportError(
            "to_anndata needs anndata and scipy: pip install 'bixverse[anndata]'"
        ) from e

    layer_map = _resolve_layers(assay, layers)
    cells, obs, var, gene_idx, obsm, varm, obsp, uns = _prepare_export(
        sc, assay=assay, genes=genes
    )

    # one matrix each: sharing index arrays would let an in-place edit of one
    # layer corrupt the others
    x = get_counts(sc, cells=cells, genes=gene_idx, layer=assay).scipy_csr()
    mats = {
        name: get_counts(sc, cells=cells, genes=gene_idx, layer=layer).scipy_csr()
        for name, layer in layer_map.items()
    }
    n = x.shape[0]
    return ad.AnnData(
        X=x,
        obs=_table(_ids(obs), _encode(obs)),
        var=_table(_ids(var), _encode(var)),
        layers=mats,
        obsm=obsm,
        varm=varm,
        obsp={k: csr_matrix(v, shape=(n, n)) for k, v in obsp.items()},
        uns=uns,
    )


@beartype
def convert(
    directory: Path | str,
    out: Path | str,
    *,
    format: Literal["h5ad", "zarr"] | None = None,
    assay: Literal["raw", "norm"] = "norm",
    layers: Mapping[str, Literal["raw", "norm"]] | None = None,
    genes: Selection | None = None,
    chunk_size: int = 10_000,
    overwrite: bool = True,
    verbose: Verbose = True,
) -> Path:
    """Convert a saved experiment directory to an h5ad file or Zarr store.

    Opens the directory with `load_existing` (so the saved cell filter and
    cache come along) and writes it with `save_h5ad` or `save_zarr`, without
    building anything in memory.

    Args:
        directory: The experiment directory.
        out: File or directory to write. A `.h5ad` or `.zarr` suffix picks
            the format when `format` is `None`.
        format: `"h5ad"` or `"zarr"`; `None` reads it from the suffix of
            `out`.
        assay: Which counts go into `X`: `"norm"` (log1p, the scanpy
            convention) or `"raw"`.
        layers: Extra layers as `{name: "raw" | "norm"}`. `None` is the
            scanpy convention; `{}` writes none.
        genes: 0-based store indices or ids of the genes to keep, in the
            column order wanted. `None` keeps every gene.
        chunk_size: Cells per streaming batch.
        overwrite: Replace an existing output.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail.

    Returns:
        The written path.

    Raises:
        FileExistsError: If `out` exists and `overwrite` is false.
        ValueError: If `format` is `None` and `out` has another suffix.

    Examples:
        >>> bv.io.convert("experiments/demo", "demo.h5ad")
        >>> bv.io.convert("experiments/demo", "demo.zarr", assay="raw", layers={})
    """
    out = Path(out).expanduser()
    fmt = format or {".h5ad": "h5ad", ".zarr": "zarr"}.get(out.suffix)
    if fmt is None:
        raise ValueError(
            f"Cannot tell the format from the suffix {out.suffix!r}: "
            "name the output .h5ad or .zarr, or pass format."
        )
    save = save_h5ad if fmt == "h5ad" else save_zarr
    return save(
        load_existing(directory),
        out,
        assay=assay,
        layers=layers,
        genes=genes,
        chunk_size=chunk_size,
        overwrite=overwrite,
        verbose=verbose,
    )
