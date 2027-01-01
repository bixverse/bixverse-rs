"""scVI on a single cell experiment: train, embed, score, save and load."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
from beartype import beartype

from bixverse._core.integrate import _labels
from bixverse._core.single_cells import Selection, check_rna_counts
from bixverse._core.state import RESERVED_EMBEDDINGS
from bixverse._core.subset import ScOrScSubset

from .._validate import Verbose
from ._data import CellCounts, cell_counts, open_hvg_file
from ._params import Backend, ScviFit, ScviHistory, ScviParams

logger = logging.getLogger(__name__)

###########
# Globals #
###########

SCVI_FORMAT: int = 1

###########
# Helpers #
###########


@beartype
def _backend(name: Backend, *, scanvi: bool = False) -> Any:
    """Import a backend module, naming the extra when it is missing.

    Args:
        name: `"torch"`, `"mlx"` or `"jax"`.
        scanvi: The module of scANVI rather than of scVI.

    Returns:
        The backend module.

    Raises:
        ImportError: If the framework is not installed.
    """
    try:
        match name:
            case "torch":
                from . import _scanvi_torch, _torch

                return _scanvi_torch if scanvi else _torch
            case "mlx":
                from . import _mlx, _scanvi_mlx

                return _scanvi_mlx if scanvi else _mlx
            case "jax":
                from . import _jax, _scanvi_jax

                return _scanvi_jax if scanvi else _jax
    except ImportError as e:
        raise ImportError(
            f"the {name} backend needs `pip install bixverse[{name}]`"
        ) from e


@beartype
def _check_target(sc: ScOrScSubset, key_added: str, model_name: str) -> None:
    """Refuse what would only fail after the training.

    Raises:
        ValueError: If the store does not hold RNA counts, no cell is kept or
            `key_added` is reserved.
    """
    check_rna_counts(sc, model_name, refuse=False)
    if sc.n_cells == 0:
        raise ValueError("No cells are kept.")
    if key_added in RESERVED_EMBEDDINGS:
        raise ValueError(f"'{key_added}' is a reserved artefact name")


@beartype
def _batch_labels(
    sc: ScOrScSubset, column: str | None, cells: Selection | None
) -> tuple[np.ndarray, np.ndarray]:
    """Some kept cells and the batch label of each.

    Args:
        sc: The experiment.
        column: obs column with the batch, `None` for one batch.
        cells: The cells, `None` for every kept cell.

    Returns:
        `(cells, labels)`: store indices and a string per cell.

    Raises:
        ValueError: If a cell is not kept, or the column is missing or
            incomplete.
    """
    kept = sc.cells_to_keep
    if column is None:
        labels = np.full(len(kept), "all")
    else:
        codes, levels = _labels(sc, column)
        labels = np.asarray(levels, dtype=str)[codes]
    if cells is None:
        return kept, labels
    idx = sc._resolve_cells(cells)
    if idx.size == 0:
        raise ValueError("cells is empty")
    row = np.full(sc.dims[0], -1, dtype=np.int64)
    row[kept] = np.arange(len(kept))
    if (row[idx] < 0).any():
        raise ValueError("cells holds cells outside the current selection")
    return idx, labels[row[idx]]


@beartype
def _model_genes(sc: ScOrScSubset, gene_ids: np.ndarray) -> np.ndarray:
    """0-based indices of the model's genes in this experiment.

    Raises:
        ValueError: If the experiment lacks one.
    """
    wanted = gene_ids.tolist()
    missing = set(wanted).difference(sc.gene_ids())
    if missing:
        raise ValueError(
            f"{len(missing)} of the model's {len(wanted)} genes are not in the "
            f"experiment, e.g. '{min(missing)}'."
        )
    return sc.gene_indices(wanted)


@beartype
def _genes_to_model(sc: ScOrScSubset, genes: Selection | None) -> np.ndarray:
    """Indices of the genes asked for, or of the HVGs.

    Raises:
        ValueError: If there are none.
    """
    selected = sc.map.hvg if genes is None else sc._resolve_genes(genes)
    if selected is None or len(selected) == 0:
        raise ValueError("No genes to model. Run bv.pp.find_hvg or pass genes.")
    return selected


@beartype
def _batch_codes(categories: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Codes of batch labels in a trained model's categories.

    Raises:
        ValueError: If the model was not trained on one of them.
    """
    unknown = np.setdiff1d(labels, categories)
    if unknown.size:
        raise ValueError(f"The model was not trained on batch '{unknown[0]}'.")
    return np.searchsorted(categories, labels)


@beartype
def _training_counts(
    sc: ScOrScSubset,
    cells: np.ndarray,
    genes: np.ndarray,
    codes: np.ndarray,
    *,
    memory_gb: float | int,
    hvg_file: Path | str | None,
) -> tuple[CellCounts, CellCounts]:
    """The counts to train on, and those of every kept cell to embed.

    Args:
        sc: The experiment.
        cells: Store indices of the training cells.
        genes: Store indices of the modelled genes.
        codes: Batch code per training cell.
        memory_gb: Memory the training counts may take.
        hvg_file: File for the counts of the modelled genes, or `None`.

    Returns:
        `(training, kept)`. The rows of `training.cells` follow `cells`.
    """
    kept = sc.cells_to_keep
    if hvg_file is None:
        data = cell_counts(sc.reader, cells, genes, codes, memory_gb=float(memory_gb))
        return data, cell_counts(sc.reader, kept, genes)
    reader = open_hvg_file(sc.reader, kept, genes, Path(hvg_file))
    columns = np.arange(len(genes), dtype=np.uint32)
    rows = np.searchsorted(kept, cells).astype(np.uint32)
    data = replace(cell_counts(reader, rows, columns, codes), block_shuffle=False)
    return data, cell_counts(reader, np.arange(len(kept), dtype=np.uint32), columns)


@beartype
def _store_latent(
    sc: ScOrScSubset, fit: ScviFit, data: CellCounts, key_added: str
) -> None:
    """Embed the kept cells, which `data` holds, cache the result and stamp it."""
    sc.cache.embeddings[key_added] = _backend(fit.backend).embed(fit, data)
    sc.stamp(key_added)


########
# scVI #
########


@beartype
def scvi(
    sc: ScOrScSubset,
    batch_column: str | None = None,
    *,
    genes: Selection | None = None,
    train_cells: Selection | None = None,
    scvi_params: ScviParams | None = None,
    backend: Backend = "torch",
    device: str = "auto",
    memory_gb: float | int = 8.0,
    hvg_file: Path | str | None = None,
    key_added: str = "scvi",
    seed: int = 42,
    verbose: Verbose = True,
) -> ScviFit:
    """Train scVI on the raw counts and embed the kept cells.

    The posterior means of z, scvi-tools' `get_latent_representation`, go to
    `sc.cache.embeddings[key_added]`, stamped without a parent.

    Args:
        sc: The experiment or a subset.
        batch_column: obs column with the batch. `None` is one batch.
        genes: 0-based gene indices or gene ids to model. `None` takes the
            HVGs in `sc.map.hvg`. Library size is the sum over these genes, as
            in scvi-tools on a gene-subset AnnData.
        train_cells: 0-based store indices or cell ids to train on, among the
            kept cells. `None` trains on all of them. Every kept cell is
            embedded either way.
        scvi_params: Hyperparameters. `None` takes scvi-tools' defaults.
        backend: `"torch"`, `"mlx"` (Apple Silicon) or `"jax"`.
        device: Torch device, or `"auto"` for cuda, then mps, then cpu. On
            JAX a platform name (`"cpu"`, `"gpu"`), `"auto"` taking JAX's
            default. Ignored by MLX, which runs on the GPU.
        memory_gb: Memory the training counts may take, at about four bytes
            per non-zero. They are read once and shuffled in memory. Past the
            limit, or at 0, every epoch reads the store in shuffled blocks of
            neighbouring cells instead.
        hvg_file: A small file for the counts of the kept cells over the modelled
            genes, read instead of the store and in a full shuffle. `memory_gb`
            is then ignored. Written if it does not exist, used again if it
            does, so delete it when you are done. For data past `memory_gb`.
        key_added: The embedding name to write.
        seed: Seeds initialisation, sampling and shuffling.
        verbose: `0` (`False`) silent, `1` (`True`) a progress bar over the epochs,
            `2` also logs the loss per epoch.

    Returns:
        The fitted model, for `scvi_embed`, `scvi_elbo` and `save_scvi`.

    Raises:
        ValueError: If there are no HVGs and no `genes`, the batch column is
            missing or incomplete, a training cell is not kept, a cell has no
            counts over the genes, or `hvg_file` holds something else.
        ImportError: If the backend's framework is not installed.

    References:
        Lopez, et al., Nat Methods, 2018.

    Examples:
        >>> bv.pp.find_hvg(sc, hvg_no=2000)
        >>> fit = bv.nn.scvi(sc, "sample_id")
        >>> bv.graph.find_neighbours(sc, embd_to_use="scvi")
    """
    _check_target(sc, key_added, "scVI")
    mod = _backend(backend)
    selected = _genes_to_model(sc, genes)
    cells, labels = _batch_labels(sc, batch_column, train_cells)
    categories, codes = np.unique(labels, return_inverse=True)
    params = scvi_params or ScviParams()
    data, embedded = _training_counts(
        sc, cells, selected, codes, memory_gb=memory_gb, hvg_file=hvg_file
    )
    model, used_device, history = mod.train(
        data,
        len(categories),
        params=params,
        device=device,
        seed=seed,
        verbose=verbose,
    )
    fit = ScviFit(
        model=model,
        backend=backend,
        params=params,
        gene_ids=np.asarray(sc.gene_ids(selected), dtype=str),
        batch_column=batch_column,
        batch_categories=categories,
        device=used_device,
        history=history,
    )
    _store_latent(sc, fit, embedded, key_added)
    return fit


@beartype
def scvi_embed(sc: ScOrScSubset, fit: ScviFit, *, key_added: str = "scvi") -> None:
    """Embed the kept cells with a trained model.

    Writes `sc.cache.embeddings[key_added]`, stamped without a parent. The
    encoder never sees the batch, so the cells may come from batches, or from
    an experiment, the model was not trained on. Nothing corrects for a new
    batch though: this is not scArches.

    Args:
        sc: The experiment or a subset. Genes are matched by id.
        fit: The model.
        key_added: The embedding name to write.

    Raises:
        ValueError: If the experiment lacks one of the model's genes, or a
            cell has no counts over them.

    Examples:
        >>> fit = bv.nn.load_scvi("model.npz")
        >>> bv.nn.scvi_embed(sc, fit)
    """
    _check_target(sc, key_added, "scVI")
    data = cell_counts(sc.reader, sc.cells_to_keep, _model_genes(sc, fit.gene_ids))
    _store_latent(sc, fit, data, key_added)


@beartype
def scvi_elbo(
    sc: ScOrScSubset,
    fit: ScviFit,
    *,
    cells: Selection | None = None,
    seed: int = 0,
) -> dict[str, float]:
    """Mean per-cell negative ELBO and its two terms, at KL weight 1.

    The reconstruction term decodes one draw of z per cell, as scvi-tools'
    `get_elbo` does, so it carries Monte Carlo noise. The batches are read
    from the obs column the model was trained with.

    Args:
        sc: The experiment or a subset.
        fit: The model.
        cells: 0-based store indices or cell ids to score, among the kept
            cells, e.g. those left out of `train_cells`. `None` scores all.
        seed: Seeds the draw of z.

    Returns:
        `elbo`, `reconstruction` and `kl`, each a mean over cells.

    Raises:
        ValueError: If a cell is not kept or comes from a batch the model was
            not trained on, or the experiment lacks one of the model's genes.

    Examples:
        >>> fit = bv.nn.scvi(sc, "sample_id", train_cells=train)
        >>> bv.nn.scvi_elbo(sc, fit, cells=held_out)
    """
    idx, labels = _batch_labels(sc, fit.batch_column, cells)
    codes = _batch_codes(fit.batch_categories, labels)
    data = cell_counts(sc.reader, idx, _model_genes(sc, fit.gene_ids), codes)
    out = _backend(fit.backend).evaluate(fit, data, seed=seed)
    recon, kl = float(out["reconstruction"].mean()), float(out["kl"].mean())
    return {"elbo": recon + kl, "reconstruction": recon, "kl": kl}


###############
# Persistence #
###############


@beartype
def _write_model(
    path: Path | str,
    model_name: str,
    state: dict[str, np.ndarray],
    arrays: dict[str, np.ndarray],
    meta: dict[str, Any],
) -> None:
    """Write weights, labelling arrays and JSON metadata to one `.npz`."""
    meta = {"format": SCVI_FORMAT, "model": model_name} | meta
    arrays = arrays | {f"weights/{k}": v for k, v in state.items()}
    arrays["meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    with Path(path).open("wb") as fh:
        np.savez(fh, **arrays)


@beartype
def _read_model(
    path: Path | str, model_name: str
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Undo `_write_model`.

    Returns:
        `(state, arrays, meta)`.

    Raises:
        ValueError: If the file holds no such model of this format.
    """
    with np.load(Path(path), allow_pickle=False) as fh:
        if "meta" not in fh:
            raise ValueError(f"{path} is not a saved {model_name} model.")
        meta = json.loads(fh["meta"].tobytes())
        if meta.get("format") != SCVI_FORMAT or meta.get("model") != model_name:
            raise ValueError(
                f"{path} is not a saved {model_name} model of format {SCVI_FORMAT}."
            )
        arrays = {k: fh[k] for k in fh.files if k != "meta"}
    prefix = "weights/"
    names = [k for k in arrays if k.startswith(prefix)]
    state = {k.removeprefix(prefix): arrays.pop(k) for k in names}
    return state, arrays, meta


@beartype
def save_scvi(fit: ScviFit, path: Path | str) -> None:
    """Write a model to one `.npz`, readable without pickling.

    The weights are stored under the same names whatever the backend, so
    `load_scvi` can open the file on another one. The optimiser is not saved:
    a loaded model embeds and scores, it does not resume training.

    Args:
        fit: The model.
        path: The target file.

    Examples:
        >>> bv.nn.save_scvi(fit, "model.npz")
    """
    _write_model(
        path,
        "scVI",
        _backend(fit.backend).to_state(fit.model),
        {"gene_ids": fit.gene_ids, "batch_categories": fit.batch_categories},
        {
            "backend": fit.backend,
            "batch_column": fit.batch_column,
            "params": asdict(fit.params),
            "history": asdict(fit.history),
        },
    )


@beartype
def load_scvi(
    path: Path | str, *, backend: Backend | None = None, device: str = "auto"
) -> ScviFit:
    """Read a model written by `save_scvi`.

    Args:
        path: The file.
        backend: The backend to run it on. `None` is the one it was trained
            on.
        device: The device, as for `scvi`.

    Returns:
        The model.

    Raises:
        ValueError: If the file is not a saved model of this format.
        ImportError: If the backend's framework is not installed.

    Examples:
        >>> fit = bv.nn.load_scvi("model.npz", backend="torch", device="cpu")
    """
    state, arrays, meta = _read_model(path, "scVI")
    params = ScviParams(**meta["params"])
    name: Backend = backend or meta["backend"]
    model, used_device = _backend(name).from_state(
        state,
        len(arrays["gene_ids"]),
        len(arrays["batch_categories"]),
        params,
        device,
    )
    return ScviFit(
        model=model,
        backend=name,
        params=params,
        gene_ids=arrays["gene_ids"],
        batch_column=meta["batch_column"],
        batch_categories=arrays["batch_categories"],
        device=used_device,
        history=ScviHistory(**meta["history"]),
    )
