"""scANVI on a single cell experiment: train, transfer labels, save and load."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import polars as pl
from beartype import beartype

from bixverse._core.annotate import _label_codes
from bixverse._core.factor import codes_to_labels
from bixverse._core.pp import _obs_aligned
from bixverse._core.single_cells import Selection
from bixverse._core.subset import ScOrScSubset

from .._validate import Verbose
from ._api import (
    _backend,
    _batch_codes,
    _batch_labels,
    _check_target,
    _genes_to_model,
    _model_genes,
    _read_model,
    _training_counts,
    _write_model,
)
from ._data import CellCounts, cell_counts
from ._params import (
    MIN_TRAIN_BATCH,
    Backend,
    ScanviFit,
    ScanviHistory,
    ScanviParams,
    ScviFit,
)

###########
# Globals #
###########

#: Hyperparameters that fix the network, so a pretrained scVI decides them.
ARCHITECTURE: tuple[str, ...] = (
    "n_hidden",
    "n_latent",
    "n_layers",
    "dropout_rate",
    "gene_likelihood",
)

###########
# Helpers #
###########


@beartype
def _training_labels(
    sc: ScOrScSubset, column: str, unlabelled: str | None, rows: np.ndarray
) -> tuple[np.ndarray, list[str]]:
    """Label codes of the training cells, -1 for the unlabelled ones.

    Args:
        sc: The experiment.
        column: obs column with the labels.
        unlabelled: The level that means unlabelled, next to null.
        rows: Positions of the training cells among the kept ones.

    Returns:
        `(codes, levels)`, the levels being those of the training cells.

    Raises:
        ValueError: If the column is missing, `unlabelled` is not in it, or there
            are too few labels or labelled cells to train on.
    """
    obs = _obs_aligned(sc, [column])
    if column not in obs.columns:
        raise ValueError(f"Column '{column}' not found in the obs table.")
    codes, levels = _label_codes(obs[column], column)
    if unlabelled is not None and unlabelled not in levels:
        raise ValueError(f"No kept cell has '{unlabelled}' in '{column}'.")
    codes = codes[rows]
    used = [i for i in np.unique(codes) if levels[i] not in (None, unlabelled)]
    if len(used) < 2:
        raise ValueError(
            f"scANVI needs at least two labels among the training cells, '{column}' "
            f"has {len(used)}."
        )
    lookup = np.full(len(levels), -1, dtype=np.int64)
    lookup[used] = np.arange(len(used))
    codes = lookup[codes]
    if (codes >= 0).sum() < MIN_TRAIN_BATCH:
        raise ValueError(
            f"scANVI needs at least {MIN_TRAIN_BATCH} labelled training cells."
        )
    return codes, [str(levels[i]) for i in used]


@beartype
def _store_predictions(
    sc: ScOrScSubset, fit: ScanviFit, data: CellCounts, key_added: str
) -> pl.DataFrame:
    """Embed and label the kept cells, which `data` holds, and write both.

    Returns:
        The prediction, its probability and the probability of every label.
    """
    latent, probs = _backend(fit.backend, scanvi=True).classify(fit, data)
    sc.cache.embeddings[key_added] = latent
    sc.stamp(key_added)
    levels = fit.label_categories.tolist()
    out = pl.DataFrame(
        {
            f"predicted_{fit.label_column}": codes_to_labels(
                probs.argmax(axis=1), levels
            ),
            f"confidence_{fit.label_column}": probs.max(axis=1).astype(np.float64),
        }
    )
    sc.add_obs(out.with_columns(pl.Series("cell_idx", sc.cells_to_keep)))
    return out.with_columns(
        pl.Series(f"score_{level}", probs[:, j].astype(np.float64))
        for j, level in enumerate(levels)
    )


##########
# scANVI #
##########


@beartype
def scanvi(
    sc: ScOrScSubset,
    label_column: str,
    batch_column: str | None = None,
    *,
    unlabelled: str | None = None,
    pretrained: ScviFit | None = None,
    genes: Selection | None = None,
    train_cells: Selection | None = None,
    scanvi_params: ScanviParams | None = None,
    backend: Backend | None = None,
    device: str = "auto",
    memory_gb: float | int = 8.0,
    hvg_file: Path | str | None = None,
    key_added: str = "scanvi",
    seed: int = 42,
    verbose: Verbose = True,
) -> ScanviFit:
    """Train scANVI on partly labelled cells and label all of them.

    Writes the posterior means of z to `sc.cache.embeddings[key_added]`, stamped
    without a parent, and `predicted_<label_column>` and
    `confidence_<label_column>` to the obs. Cells that had a label get a
    prediction too, as from scvi-tools' `predict`; `label_column` is left alone.

    Args:
        sc: The experiment or a subset, reference and query cells together.
        label_column: obs column with the labels. Null is unlabelled.
        batch_column: obs column with the batch. `None` is one batch, or that of
            `pretrained`.
        unlabelled: A value of `label_column` that means unlabelled as well, such as
            `"Unknown"`.
        pretrained: A scVI to start from, which is how scvi-tools recommends to
            run scANVI. It fixes the genes, the batches and the network, and
            shortens the training. `None` trains from scratch.
        genes: 0-based gene indices or gene ids to model, `None` for the HVGs.
            Not with `pretrained`.
        train_cells: 0-based store indices or cell ids to train on, among the
            kept cells. `None` trains on all of them. Every kept cell is
            labelled either way.
        scanvi_params: Hyperparameters. `None` takes scvi-tools' defaults. With
            `pretrained`, `n_hidden`, `n_latent`, `n_layers`, `dropout_rate`
            and `gene_likelihood` are those of the scVI, whatever is set here.
        backend: `"torch"`, `"mlx"` (Apple Silicon) or `"jax"`. `None` is that of
            `pretrained`, or torch.
        device: The device, as for `scvi`.
        memory_gb: Memory the training counts may take, as for `scvi`.
        hvg_file: File for the counts of the modelled genes, as for `scvi`, and
            the same file when the cells and genes are the same.
        key_added: The embedding name to write.
        seed: Seeds initialisation, sampling and shuffling.
        verbose: `0` (`False`) silent, `1` (`True`) a progress bar over the epochs,
            `2` also logs the loss per epoch.

    Returns:
        The fitted model, for `scanvi_predict` and `save_scanvi`.

    Raises:
        ValueError: If there are fewer than two labels or three labelled cells to
            train on, `unlabelled` is not in the column, `pretrained` comes with
            other genes or batches, or for the reasons `scvi` raises.
        ImportError: If the backend's framework is not installed.

    References:
        Xu, et al., Mol Syst Biol, 2021.

    Examples:
        >>> vae = bv.nn.scvi(sc, "sample_id")
        >>> fit = bv.nn.scanvi(sc, "cell_type", pretrained=vae)
        >>> sc.obs(cols=["predicted_cell_type", "confidence_cell_type"])
    """
    _check_target(sc, key_added, "scANVI")
    params = scanvi_params or ScanviParams()
    if pretrained is None:
        name: Backend = backend or "torch"
        selected = _genes_to_model(sc, genes)
    else:
        if genes is not None:
            raise ValueError("genes come from the pretrained model, do not pass both.")
        if batch_column not in (None, pretrained.batch_column):
            raise ValueError(
                f"The pretrained model has its batches from "
                f"'{pretrained.batch_column}', not '{batch_column}'."
            )
        name = backend or pretrained.backend
        batch_column = pretrained.batch_column
        selected = _model_genes(sc, pretrained.gene_ids)
        params = replace(
            params, **{k: getattr(pretrained.params, k) for k in ARCHITECTURE}
        )
    mod = _backend(name, scanvi=True)

    cells, batches = _batch_labels(sc, batch_column, train_cells)
    if pretrained is None:
        categories, codes = np.unique(batches, return_inverse=True)
    else:
        categories = pretrained.batch_categories
        codes = _batch_codes(categories, batches)
    labels, levels = _training_labels(
        sc, label_column, unlabelled, np.searchsorted(sc.cells_to_keep, cells)
    )
    data, kept = _training_counts(
        sc, cells, selected, codes, memory_gb=memory_gb, hvg_file=hvg_file
    )
    label_codes = np.full(len(data.codes), -1, dtype=np.int64)
    label_codes[data.cells] = labels
    model, used_device, history = mod.train(
        data,
        replace(data, cells=data.cells[labels >= 0], codes=label_codes),
        len(categories),
        len(levels),
        params=params,
        pretrained=None
        if pretrained is None
        else _backend(pretrained.backend).to_state(pretrained.model),
        device=device,
        seed=seed,
        verbose=verbose,
    )
    fit = ScanviFit(
        model=model,
        backend=name,
        params=params,
        gene_ids=np.asarray(sc.gene_ids(selected), dtype=str),
        batch_column=batch_column,
        batch_categories=categories,
        label_column=label_column,
        label_categories=np.asarray(levels, dtype=str),
        device=used_device,
        history=history,
    )
    _store_predictions(sc, fit, kept, key_added)
    return fit


@beartype
def scanvi_predict(
    sc: ScOrScSubset, fit: ScanviFit, *, key_added: str = "scanvi"
) -> pl.DataFrame:
    """Label and embed the kept cells with a trained scANVI.

    Writes what `scanvi` writes. The encoder never sees the batch, so the cells may
    come from batches, or an experiment, the model was not trained on. Nothing
    corrects for a new batch though: this is not scArches. To have it corrected,
    train with the query cells in, unlabelled.

    Args:
        sc: The experiment or a subset. Genes are matched by id.
        fit: The model.
        key_added: The embedding name to write.

    Returns:
        Per kept cell `predicted_<label_column>`, `confidence_<label_column>` (the
        probability of that label) and one `score_<label>` column per label. The
        first two are also written to the obs.

    Raises:
        ValueError: If the experiment lacks one of the model's genes, or a
            cell has no counts over them.

    Examples:
        >>> fit = bv.nn.load_scanvi("model.npz")
        >>> pred = bv.nn.scanvi_predict(query, fit)
    """
    _check_target(sc, key_added, "scANVI")
    data = cell_counts(sc.reader, sc.cells_to_keep, _model_genes(sc, fit.gene_ids))
    return _store_predictions(sc, fit, data, key_added)


###############
# Persistence #
###############


@beartype
def save_scanvi(fit: ScanviFit, path: Path | str) -> None:
    """Write a scANVI model to one `.npz`, readable without pickling.

    As `save_scvi`: any backend can open the file, and training does not resume.

    Args:
        fit: The model.
        path: The target file.

    Examples:
        >>> bv.nn.save_scanvi(fit, "model.npz")
    """
    _write_model(
        path,
        "scANVI",
        _backend(fit.backend, scanvi=True).to_state(fit.model),
        {
            "gene_ids": fit.gene_ids,
            "batch_categories": fit.batch_categories,
            "label_categories": fit.label_categories,
        },
        {
            "backend": fit.backend,
            "batch_column": fit.batch_column,
            "label_column": fit.label_column,
            "params": asdict(fit.params),
            "history": asdict(fit.history),
        },
    )


@beartype
def load_scanvi(
    path: Path | str, *, backend: Backend | None = None, device: str = "auto"
) -> ScanviFit:
    """Read a model written by `save_scanvi`.

    Args:
        path: The file.
        backend: The backend to run it on. `None` is the one it was trained
            on.
        device: The device, as for `scvi`.

    Returns:
        The model.

    Raises:
        ValueError: If the file is not a saved scANVI model of this format.
        ImportError: If the backend's framework is not installed.

    Examples:
        >>> fit = bv.nn.load_scanvi("model.npz", backend="torch", device="cpu")
    """
    state, arrays, meta = _read_model(path, "scANVI")
    params = ScanviParams(**meta["params"])
    name: Backend = backend or meta["backend"]
    model, used_device = _backend(name, scanvi=True).from_state(
        state,
        len(arrays["gene_ids"]),
        len(arrays["batch_categories"]),
        len(arrays["label_categories"]),
        params,
        device,
    )
    return ScanviFit(
        model=model,
        backend=name,
        params=params,
        gene_ids=arrays["gene_ids"],
        batch_column=meta["batch_column"],
        batch_categories=arrays["batch_categories"],
        label_column=meta["label_column"],
        label_categories=arrays["label_categories"],
        device=used_device,
        history=ScanviHistory(**meta["history"]),
    )
