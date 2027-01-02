"""Training, label transfer, scoring and saving of scANVI through `bixverse.nn`."""

import platform
from dataclasses import replace
from typing import Any

import numpy as np
import polars as pl
import pytest

import bixverse as bv
from bixverse.nn import _data
from bixverse.params import MinQualityParams, SyntheticDataParams

BACKENDS = ["torch", "jax"]
if platform.system() == "Darwin" and platform.machine() == "arm64":
    BACKENDS.append("mlx")

RUN: dict[str, Any] = {"device": "cpu", "verbose": False}
PARAMS = bv.nn.ScanviParams(max_epochs=15, batch_size=64)
SHORT = replace(PARAMS, max_epochs=2)


@pytest.fixture(params=BACKENDS)
def backend(request):
    pytest.importorskip("mlx.core" if request.param == "mlx" else request.param)
    return request.param


@pytest.fixture
def sc(tmp_path):
    """400 cells of three types in two batches, the types of batch y hidden.

    `label` holds null for half of the hidden cells and "Unknown" for the others.
    """
    data = bv.io.generate_single_cell_test_data(
        SyntheticDataParams(n_cells=400, n_genes=100), seed=7
    )
    row = pl.int_range(pl.len())
    out = bv.io.load_csr(
        tmp_path / "exp",
        data.counts,
        data.obs.with_columns(
            batch=pl.when(row % 2 == 0).then(pl.lit("x")).otherwise(pl.lit("y")),
            label=pl.when(row % 2 == 0)
            .then(pl.col("cell_grp"))
            .when(row % 4 == 1)
            .then(pl.lit("Unknown")),
        ),
        data.var,
        qc=MinQualityParams(min_unique_genes=1, min_lib_size=1, min_cells=1),
    )
    out.set_cells_to_keep(np.setdiff1d(out.cells_to_keep, np.arange(0, 400, 9)))
    bv.pp.find_hvg(out, hvg_no=100, verbose=False)
    return out


def _hidden_accuracy(sc):
    obs = sc.obs(filtered=True).filter(pl.col("batch") == "y")
    return (obs["predicted_label"] == obs["cell_grp"]).mean()


def _short(sc, **kwargs):
    args: dict[str, Any] = (
        {"unlabelled": "Unknown", "scanvi_params": SHORT} | RUN | kwargs
    )
    return bv.nn.scanvi(sc, "label", "batch", **args)


def test_hidden_labels_are_recovered(sc, backend):
    vae = bv.nn.scvi(
        sc,
        "batch",
        backend=backend,
        scvi_params=bv.nn.ScviParams(max_epochs=20, batch_size=64),
        **RUN,
    )
    fit = bv.nn.scanvi(
        sc,
        "label",
        unlabelled="Unknown",
        pretrained=vae,
        scanvi_params=PARAMS,
        **RUN,
    )
    assert (fit.backend, fit.batch_column) == (backend, "batch")
    assert list(fit.label_categories) == sorted(sc.obs()["cell_grp"].unique())
    assert list(fit.gene_ids) == list(vae.gene_ids)
    for name in (*fit.history.terms(), "kl_weight"):
        assert len(getattr(fit.history, name)) == 15
        assert np.isfinite(getattr(fit.history, name)).all()
    # over all genes scvi-tools and a logistic regression get every cell right
    assert _hidden_accuracy(sc) > 0.95
    conf = sc.obs(filtered=True)["confidence_label"]
    assert conf.is_between(1 / 3, 1 + 1e-6).all()

    latent = sc.cache.embeddings["scanvi"]
    assert latent.shape == (sc.n_cells, PARAMS.n_latent)
    assert sc.check_state(["scanvi"]) is True


def test_trains_from_scratch(sc, backend):
    bv.nn.scanvi(
        sc,
        "label",
        "batch",
        unlabelled="Unknown",
        backend=backend,
        scanvi_params=replace(PARAMS, max_epochs=40),
        **RUN,
    )
    assert _hidden_accuracy(sc) > 0.95


@pytest.mark.parametrize("target", BACKENDS)
@pytest.mark.parametrize("linear", [False, True])
def test_saved_model_opens_on_every_backend(sc, backend, target, linear, tmp_path):
    pytest.importorskip("mlx.core" if target == "mlx" else target)
    params = replace(SHORT, n_layers=2, linear_classifier=linear)
    fit = _short(sc, backend=backend, scanvi_params=params)
    want = bv.nn.scanvi_predict(sc, fit)
    bv.nn.save_scanvi(fit, tmp_path / "model.npz")
    back = bv.nn.load_scanvi(tmp_path / "model.npz", backend=target, device="cpu")
    assert (back.backend, back.params, back.history) == (target, params, fit.history)
    assert (back.label_column, back.batch_column) == ("label", "batch")

    got = bv.nn.scanvi_predict(sc, back, key_added="loaded")
    # MLX runs on the GPU, so its floats round differently
    np.testing.assert_allclose(
        sc.cache.embeddings["loaded"],
        sc.cache.embeddings["scanvi"],
        rtol=1e-3,
        atol=1e-4,
    )
    scores = [c for c in want.columns if c.startswith("score_")]
    assert len(scores) == 3
    np.testing.assert_allclose(got[scores], want[scores], atol=1e-3)
    np.testing.assert_allclose(got[scores].sum_horizontal(), 1.0, atol=1e-5)


def test_pretrained_model_moves_between_backends(sc, backend):
    """Without a training step, the scVI it starts from has to come back out."""
    pytest.importorskip("torch")
    short = bv.nn.ScviParams(max_epochs=2, batch_size=64, n_latent=7)
    vae = bv.nn.scvi(sc, "batch", scvi_params=short, **RUN)
    untrained = replace(SHORT, max_epochs=0)
    fit = _short(sc, pretrained=vae, backend=backend, scanvi_params=untrained)
    assert fit.params.n_latent == 7
    np.testing.assert_allclose(
        sc.cache.embeddings["scanvi"],
        sc.cache.embeddings["scvi"],
        rtol=1e-3,
        atol=1e-4,
    )


def test_subset_keeps_its_predictions(sc):
    pytest.importorskip("torch")
    fit = _short(sc)
    sub = bv.SingleCellsSubset(sc, "batch", "y")
    want = bv.nn.scanvi_predict(sc, fit)["predicted_label"]
    y = sc.obs(filtered=True)["batch"] == "y"
    got = bv.nn.scanvi_predict(sub, fit)["predicted_label"]
    assert got.to_list() == want.filter(y).to_list()
    assert "scanvi" in sub.cache.embeddings


def test_hvg_file_and_store_train_too(sc, tmp_path):
    pytest.importorskip("torch")
    train = sc.cells_to_keep[5:300]
    _short(sc, train_cells=train, key_added="memory")
    _short(sc, train_cells=train, key_added="file", hvg_file=tmp_path / "h.bin")
    np.testing.assert_array_equal(
        sc.cache.embeddings["file"], sc.cache.embeddings["memory"]
    )
    fit = _short(sc, memory_gb=0)
    assert np.isfinite(fit.history.loss).all()


def test_torch_is_reproducible_under_a_seed(sc):
    pytest.importorskip("torch")
    for name in ("a", "b"):
        _short(sc, seed=3, key_added=name)
    np.testing.assert_array_equal(sc.cache.embeddings["a"], sc.cache.embeddings["b"])


@pytest.mark.parametrize("n_samples", [None, 2, 5])
def test_labelled_batches_cycle_and_balance(reader, truth, n_samples):
    cells = np.arange(30, dtype=np.uint32)
    genes = np.arange(50, dtype=np.uint32)
    labels = np.repeat([0, 1, 2], [20, 7, 3])
    data = _data.cell_counts(reader, cells, genes, labels, memory_gb=1.0)
    stream = _data.iterate_labelled(
        data, batch_size=30, n_samples_per_label=n_samples, seed=1
    )
    passes = [next(stream) for _ in range(3)]
    for x, y in passes:
        sizes = [20, 7, 3] if n_samples is None else [min(n_samples, 20)] * 2
        want = sizes if n_samples is None else [*sizes, min(n_samples, 3)]
        assert np.bincount(y).tolist() == want
        for row, label in zip(x, y, strict=True):
            hits = np.flatnonzero((truth[:30] == row).all(axis=1))
            assert label in labels[hits]
    assert not np.array_equal(passes[0][0], passes[1][0])


def test_load_refuses_the_other_model(sc, tmp_path):
    pytest.importorskip("torch")
    vae = bv.nn.scvi(sc, scvi_params=bv.nn.ScviParams(max_epochs=1), **RUN)
    bv.nn.save_scvi(vae, tmp_path / "scvi.npz")
    bv.nn.save_scanvi(_short(sc), tmp_path / "scanvi.npz")
    with pytest.raises(ValueError, match="not a saved scANVI model"):
        bv.nn.load_scanvi(tmp_path / "scvi.npz")
    with pytest.raises(ValueError, match="not a saved scVI model"):
        bv.nn.load_scvi(tmp_path / "scanvi.npz")


def test_refuses_bad_requests(sc):
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="not found in the obs"):
        bv.nn.scanvi(sc, "nope", **RUN)
    with pytest.raises(ValueError, match="No kept cell has 'unknown'"):
        _short(sc, unlabelled="unknown")
    hidden = sc.obs(filtered=True).filter(pl.col("batch") == "y")["cell_idx"]
    with pytest.raises(ValueError, match="at least two labels"):
        _short(sc, train_cells=hidden.to_numpy())
    obs = sc.obs(filtered=True)
    two = obs.filter(pl.col("batch") == "x").unique("cell_grp").head(2)["cell_idx"]
    with pytest.raises(ValueError, match="3 labelled training cells"):
        _short(sc, train_cells=pl.concat([two, hidden]).to_numpy())

    x = obs.filter(pl.col("batch") == "x")["cell_idx"].to_numpy()
    short = bv.nn.ScviParams(max_epochs=1, batch_size=64)
    vae = bv.nn.scvi(sc, "batch", train_cells=x, scvi_params=short, **RUN)
    with pytest.raises(ValueError, match="not trained on batch 'y'"):
        _short(sc, pretrained=vae)
    with pytest.raises(ValueError, match="genes come from"):
        _short(sc, pretrained=vae, genes=[1, 2])
    with pytest.raises(ValueError, match="has its batches from 'batch'"):
        bv.nn.scanvi(sc, "label", "cell_grp", pretrained=vae, **RUN)
