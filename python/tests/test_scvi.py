"""Training, embedding, scoring and saving through `bixverse.nn`."""

import platform
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy.sparse import csr_matrix

import bixverse as bv
from bixverse.nn import _data
from bixverse.params import MinQualityParams, SyntheticDataParams

BACKENDS = ["torch", "jax"]
if platform.system() == "Darwin" and platform.machine() == "arm64":
    BACKENDS.append("mlx")

SHORT = bv.nn.ScviParams(max_epochs=5, batch_size=64)
RUN: dict[str, Any] = {"scvi_params": SHORT, "device": "cpu", "verbose": False}


@pytest.fixture(params=BACKENDS)
def backend(request):
    pytest.importorskip("mlx.core" if request.param == "mlx" else request.param)
    return request.param


@pytest.fixture
def sc(tmp_path):
    """400 cells in two batches, some dropped, with the HVGs selected."""
    data = bv.io.generate_single_cell_test_data(
        SyntheticDataParams(n_cells=400, n_genes=100), seed=7
    )
    row = pl.int_range(pl.len())
    out = bv.io.load_csr(
        tmp_path / "exp",
        data.counts,
        data.obs.with_columns(
            batch=pl.when(row % 2 == 0).then(pl.lit("x")).otherwise(pl.lit("y"))
        ),
        data.var,
        qc=MinQualityParams(min_unique_genes=1, min_lib_size=1, min_cells=1),
    )
    out.set_cells_to_keep(np.setdiff1d(out.cells_to_keep, np.arange(0, 400, 9)))
    bv.pp.find_hvg(out, hvg_no=40, verbose=False)
    return out


def test_writes_a_stamped_embedding_the_suite_can_use(sc, backend):
    fit = bv.nn.scvi(sc, "batch", backend=backend, **RUN)
    latent = sc.cache.embeddings["scvi"]
    assert latent.shape == (sc.n_cells, SHORT.n_latent)
    assert latent.dtype == np.float32
    assert np.isfinite(latent).all()
    assert sc.check_state(["scvi"]) is True
    assert list(fit.batch_categories) == ["x", "y"]
    assert list(fit.gene_ids) == list(sc.gene_ids(sc.map.hvg))
    assert len(fit.history.loss) == 5

    bv.st.neighbours(sc, use_rep="scvi", verbose=False)
    assert sc.cache.stamps["knn"].parents == (sc.cache.stamps["scvi"].id,)
    sc.set_cells_to_keep(sc.cells_to_keep[:-5])
    assert sc.check_state(["scvi"]) is not True


def test_latent_rows_follow_the_kept_cells(sc, backend):
    fit = bv.nn.scvi(sc, "batch", backend=backend, **RUN)
    full, cells = sc.cache.embeddings["scvi"], sc.cells_to_keep
    sc.set_cells_to_keep(cells[10:90])
    bv.nn.scvi_embed(sc, fit, key_added="again")
    np.testing.assert_allclose(
        sc.cache.embeddings["again"], full[10:90], rtol=1e-4, atol=1e-5
    )


def test_held_out_cells_are_embedded_and_scored(sc, backend):
    train, held_out = sc.cells_to_keep[:250], sc.cells_to_keep[250:]
    fit = bv.nn.scvi(sc, "batch", train_cells=train, backend=backend, **RUN)
    assert len(sc.cache.embeddings["scvi"]) == sc.n_cells
    elbo = bv.nn.scvi_elbo(sc, fit, cells=held_out)
    assert np.isfinite(list(elbo.values())).all()
    # a KL divergence is non-negative, and so is the negative log-likelihood
    # of counts under a discrete (ZI)NB
    assert elbo["kl"] >= 0
    assert elbo["reconstruction"] > 0


@pytest.mark.parametrize("target", BACKENDS)
@pytest.mark.parametrize("lik", ["nb", "zinb"])
def test_saved_model_opens_on_every_backend(sc, backend, target, lik, tmp_path):
    pytest.importorskip("mlx.core" if target == "mlx" else target)
    params = bv.nn.ScviParams(
        max_epochs=2, batch_size=64, n_layers=2, gene_likelihood=lik
    )
    fit = bv.nn.scvi(
        sc, "batch", scvi_params=params, backend=backend, device="cpu", verbose=False
    )
    bv.nn.save_scvi(fit, tmp_path / "model.npz")
    back = bv.nn.load_scvi(tmp_path / "model.npz", backend=target, device="cpu")

    assert (back.backend, back.params) == (target, params)
    assert (back.batch_column, back.history) == ("batch", fit.history)
    bv.nn.scvi_embed(sc, back, key_added="loaded")
    # MLX runs on the GPU, so its floats round differently
    np.testing.assert_allclose(
        sc.cache.embeddings["loaded"],
        sc.cache.embeddings["scvi"],
        rtol=1e-3,
        atol=1e-4,
    )
    # the KL has no Monte Carlo noise, so it checks the variance head too
    assert bv.nn.scvi_elbo(sc, back)["kl"] == pytest.approx(
        bv.nn.scvi_elbo(sc, fit)["kl"], rel=1e-3
    )


def test_load_refuses_another_file(tmp_path):
    np.savez(tmp_path / "other.npz", x=np.zeros(3))
    with pytest.raises(ValueError, match="not a saved scVI model"):
        bv.nn.load_scvi(tmp_path / "other.npz")


def test_subset_gets_its_own_embedding(sc):
    pytest.importorskip("torch")
    sub = bv.SingleCellsSubset(sc, "batch", "x")
    fit = bv.nn.scvi(sub, genes=sc.map.hvg, **RUN)
    assert sub.cache.embeddings["scvi"].shape[0] == sub.n_cells
    assert "scvi" not in sc.cache.embeddings
    assert len(fit.batch_categories) == 1


def test_torch_is_reproducible_under_a_seed(sc):
    pytest.importorskip("torch")
    for name in ("a", "b"):
        bv.nn.scvi(sc, "batch", seed=3, key_added=name, **RUN)
    np.testing.assert_array_equal(sc.cache.embeddings["a"], sc.cache.embeddings["b"])


def test_trains_off_the_store_without_memory(sc):
    pytest.importorskip("torch")
    fit = bv.nn.scvi(sc, "batch", memory_gb=0, **RUN)
    assert np.isfinite(fit.history.loss).all()


@pytest.mark.parametrize("memory_gb", [0.0, 1.0])
def test_batches_hold_the_right_counts(reader, truth, memory_gb):
    cells = np.array([150, 3, 42, 7, 99, 12], dtype=np.uint32)
    genes = np.array([40, 3, 17, 0, 49, 21, 8], dtype=np.uint32)
    codes = np.array([0, 1, 1, 0, 2, 1])
    data = _data.cell_counts(reader, cells, genes, codes, memory_gb=memory_gb)
    x, b = map(
        np.concatenate,
        zip(*_data.iterate_counts(data, batch_size=4, shuffle=False), strict=True),
    )
    np.testing.assert_array_equal(x, truth[np.ix_(cells, genes)])
    np.testing.assert_array_equal(b, codes)


def test_refuses_bad_requests(sc):
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="reserved"):
        bv.nn.scvi(sc, "batch", key_added="pca", **RUN)
    with pytest.raises(ValueError, match="outside the current selection"):
        bv.nn.scvi(sc, "batch", train_cells=[0, 1], **RUN)
    with pytest.raises(ValueError, match="not found in the obs"):
        bv.nn.scvi(sc, "nope", **RUN)
    sc.map.hvg = None
    with pytest.raises(ValueError, match="No genes to model"):
        bv.nn.scvi(sc, "batch", **RUN)


def test_refuses_an_unseen_batch_when_scoring(sc):
    pytest.importorskip("torch")
    x = sc.obs(filtered=True).filter(pl.col("batch") == "x")["cell_idx"].to_numpy()
    fit = bv.nn.scvi(sc, "batch", train_cells=x, **RUN)
    with pytest.raises(ValueError, match="not trained on batch 'y'"):
        bv.nn.scvi_elbo(sc, fit)


@pytest.mark.parametrize("memory_gb", [0.0, 1.0])
def test_refuses_cells_without_counts_over_the_genes(reader, truth, memory_gb):
    empty = np.flatnonzero(truth[:, 0] == 0)[:1].astype(np.uint32)
    with pytest.raises(ValueError, match="no counts"):
        data = _data.cell_counts(
            reader, empty, np.array([0], dtype=np.uint32), memory_gb=memory_gb
        )
        list(_data.iterate_counts(data, batch_size=4, shuffle=False))


def test_counts_past_sixteen_bits_survive_the_cache(tmp_path):
    counts = np.array([[1, 70_000, 0], [2, 0, 65_535], [3, 1, 65_536]], dtype=np.uint32)
    big = bv.io.load_csr(
        tmp_path / "big",
        csr_matrix(counts),
        pl.DataFrame({"cell_id": ["a", "b", "c"]}),
        pl.DataFrame({"gene_id": ["g1", "g2", "g3"]}),
        qc=MinQualityParams(min_unique_genes=1, min_lib_size=1, min_cells=1),
    )
    data = _data.cell_counts(
        big.reader, big.cells_to_keep, np.arange(3, dtype=np.uint32), memory_gb=1.0
    )
    assert data.cache is not None
    x = next(_data.iterate_counts(data, batch_size=3, shuffle=False))[0]
    np.testing.assert_array_equal(x, counts)


def test_hvg_file_trains_as_the_counts_in_memory(sc, tmp_path):
    pytest.importorskip("torch")
    path, train = tmp_path / "hvg.bin", sc.cells_to_keep[5:300]
    bv.nn.scvi(sc, "batch", train_cells=train, **RUN)
    for key in ("written", "reused"):
        bv.nn.scvi(sc, "batch", train_cells=train, hvg_file=path, key_added=key, **RUN)
        np.testing.assert_array_equal(
            sc.cache.embeddings[key], sc.cache.embeddings["scvi"]
        )
    assert [p.name for p in tmp_path.glob("hvg*")] == ["hvg.bin"]


def test_hvg_file_follows_a_subset_and_the_gene_order(sc, tmp_path):
    pytest.importorskip("torch")
    sub = bv.SingleCellsSubset(sc, "batch", "x")
    genes = sc.map.hvg[::-1].copy()
    bv.nn.scvi(sub, genes=genes, **RUN)
    bv.nn.scvi(sub, genes=genes, hvg_file=tmp_path / "h", key_added="f", **RUN)
    np.testing.assert_array_equal(
        sub.cache.embeddings["f"], sub.cache.embeddings["scvi"]
    )


def test_hvg_file_refuses_other_cells_genes_and_counts(reader, tmp_path):
    cells, genes = np.arange(100, dtype=np.uint32), np.arange(40, dtype=np.uint32)
    _data.open_hvg_file(reader, cells, genes, tmp_path / "h")
    for c, g in ((cells[1:], genes), (cells, genes[::-1])):
        with pytest.raises(ValueError, match="other cells, genes or counts"):
            _data.open_hvg_file(reader, c, g, tmp_path / "h")
    bv._bixverse._write_synthetic_store(str(tmp_path / "o"), 200, 50, 0.3, 1)
    other = bv.CellReader(str(tmp_path / "o"))
    with pytest.raises(ValueError, match="other cells, genes or counts"):
        _data.open_hvg_file(other, cells, genes, tmp_path / "h")


def test_hvg_file_is_not_left_behind_for_empty_cells(reader, tmp_path):
    with pytest.raises(ValueError, match="no counts"):
        _data.open_hvg_file(
            reader,
            np.arange(200, dtype=np.uint32),
            np.array([0], dtype=np.uint32),
            tmp_path / "h",
        )
    assert list(tmp_path.iterdir()) == []
