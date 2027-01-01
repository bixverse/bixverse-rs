"""Batching, shuffling and the CSR contract."""

from typing import Any

import numpy as np
import pytest

import bixverse as bv

from .conftest import N_CELLS, N_GENES


def test_batch_count_and_shapes(reader):
    loader = bv.CellLoader(reader, batch_size=64, shuffle=False)
    assert len(loader) == 4  # 200 cells -> 64, 64, 64, 8

    batches = list(loader)
    assert len(batches) == 4
    assert [b.shape[0] for b in batches] == [64, 64, 64, 8]
    assert all(b.shape[1] == N_GENES for b in batches)


def test_drop_last_trims_the_partial_batch(reader):
    loader = bv.CellLoader(reader, batch_size=64, shuffle=False, drop_last=True)
    assert len(loader) == 3
    assert [b.shape[0] for b in loader] == [64, 64, 64]


def test_sparse_is_the_default(reader):
    batch = next(iter(bv.CellLoader(reader, batch_size=8, shuffle=False)))
    assert batch.is_sparse
    assert batch.indptr is not None
    assert batch.indices.dtype == np.uint32
    assert batch.indptr.dtype == np.int64
    assert batch.norm.dtype == np.float32


def test_indptr_is_a_valid_csr_row_pointer(reader):
    batch = next(iter(bv.CellLoader(reader, batch_size=32, shuffle=False)))
    assert len(batch.indptr) == batch.shape[0] + 1
    assert batch.indptr[0] == 0
    assert batch.indptr[-1] == len(batch.indices)
    assert np.all(np.diff(batch.indptr) >= 0)


def test_raw_layer_matches_the_dense_truth(reader, truth):
    loader = bv.CellLoader(reader, batch_size=50, shuffle=False, layer="raw")
    rows = [b.scipy_csr().toarray() for b in loader]
    np.testing.assert_array_equal(np.vstack(rows), truth)


def test_dense_layout_matches_the_dense_truth(reader, truth):
    loader = bv.CellLoader(
        reader, batch_size=50, shuffle=False, layer="raw", sparse=False
    )
    batches = list(loader)
    assert not batches[0].is_sparse
    assert batches[0].raw.shape == (50, N_GENES)
    np.testing.assert_array_equal(np.vstack([b.raw for b in batches]), truth)


def test_both_layers_share_a_sparsity_pattern(reader):
    batch = next(
        iter(bv.CellLoader(reader, batch_size=16, shuffle=False, layer="both"))
    )
    assert batch.raw is not None and batch.norm is not None
    assert len(batch.raw) == len(batch.norm) == len(batch.indices)
    with pytest.raises(ValueError, match="both layers"):
        batch.values()


def test_norm_layer_is_log1p_of_a_scaled_library(reader, truth):
    batch = next(iter(bv.CellLoader(reader, batch_size=4, shuffle=False, layer="both")))
    csr_raw = batch.scipy_csr("raw").toarray()
    csr_norm = batch.scipy_csr("norm").toarray()
    expected = np.log1p(csr_raw / csr_raw.sum(axis=1, keepdims=True) * 1e4)
    # data_norm is stored as f16, so the tolerance is the storage, not the maths.
    np.testing.assert_allclose(csr_norm, expected, rtol=2e-3, atol=2e-3)
    np.testing.assert_array_equal(csr_raw, truth[:4])


def test_unshuffled_epoch_visits_every_cell_once(reader, truth):
    loader = bv.CellLoader(reader, batch_size=33, shuffle=False, layer="raw")
    seen = np.vstack([b.scipy_csr().toarray() for b in loader])
    assert seen.shape == (N_CELLS, N_GENES)
    np.testing.assert_array_equal(seen, truth)


def test_shuffled_epoch_is_a_permutation(reader, truth):
    loader = bv.CellLoader(reader, batch_size=33, shuffle=True, seed=7, layer="raw")
    seen = np.vstack([b.scipy_csr().toarray() for b in loader])
    assert sorted(map(tuple, seen)) == sorted(map(tuple, truth))


def test_same_seed_gives_the_same_order(reader):
    def first_batch(seed):
        loader = bv.CellLoader(reader, batch_size=8, seed=seed, layer="raw")
        return next(iter(loader)).scipy_csr().toarray()

    np.testing.assert_array_equal(first_batch(11), first_batch(11))
    # and the seed is honoured, not fixed inside
    assert not np.array_equal(first_batch(11), first_batch(12))


def test_successive_epochs_reshuffle(reader):
    loader = bv.CellLoader(reader, batch_size=8, seed=11, layer="raw")
    first = next(iter(loader)).scipy_csr().toarray()
    second = next(iter(loader)).scipy_csr().toarray()
    assert not np.array_equal(first, second)


def test_two_iterators_do_not_share_state(reader):
    loader = bv.CellLoader(reader, batch_size=8, shuffle=False, layer="raw")
    a, b = iter(loader), iter(loader)
    np.testing.assert_array_equal(
        next(a).scipy_csr().toarray(), next(b).scipy_csr().toarray()
    )


def test_subset_of_cells_is_respected(reader, truth):
    wanted = np.array([3, 1, 7, 100], dtype=np.uint32)
    loader = bv.CellLoader(reader, wanted, batch_size=4, shuffle=False, layer="raw")
    batch = next(iter(loader))
    assert batch.shape == (4, N_GENES)
    np.testing.assert_array_equal(batch.scipy_csr().toarray(), truth[wanted])


def test_abandoned_iterator_shuts_the_feeder_down(reader):
    loader = bv.CellLoader(reader, batch_size=1, shuffle=False, prefetch=1)
    it = iter(loader)
    next(it)
    del it  # the feeder is parked on a full channel; dropping must unblock it


def test_dense_batch_refuses_scipy_csr(reader):
    batch = next(iter(bv.CellLoader(reader, batch_size=4, sparse=False)))
    with pytest.raises(ValueError, match="dense"):
        batch.scipy_csr()


def test_cell_ids_follow_the_rows(reader, truth):
    loader = bv.CellLoader(reader, batch_size=33, shuffle=True, seed=3, layer="raw")
    for batch in loader:
        assert batch.cell_ids.dtype == np.uint32
        np.testing.assert_array_equal(
            batch.scipy_csr().toarray(), truth[batch.cell_ids]
        )


def test_cell_ids_cover_the_subset_once(reader):
    wanted = np.array([5, 9, 2, 150, 77], dtype=np.uint32)
    loader = bv.CellLoader(reader, wanted, batch_size=2, seed=1)
    seen = np.concatenate([b.cell_ids for b in loader])
    assert sorted(seen) == sorted(wanted)


@pytest.mark.parametrize("sparse", [True, False])
def test_gene_subset_selects_and_reorders_columns(reader, truth, sparse):
    genes = np.array([40, 3, 17, 0, 49], dtype=np.uint32)
    loader = bv.CellLoader(
        reader, batch_size=64, shuffle=False, layer="raw", sparse=sparse, genes=genes
    )
    rows = [b.scipy_csr().toarray() if sparse else b.raw for b in loader]
    assert all(r.shape[1] == len(genes) for r in rows)
    np.testing.assert_array_equal(np.vstack(rows), truth[:, genes])


def test_gene_subset_keeps_both_layers_aligned(reader):
    genes = np.arange(0, N_GENES, 3, dtype=np.uint32)
    full = next(iter(bv.CellLoader(reader, batch_size=8, shuffle=False, layer="both")))
    sub = next(
        iter(
            bv.CellLoader(
                reader, batch_size=8, shuffle=False, layer="both", genes=genes
            )
        )
    )
    np.testing.assert_array_equal(
        sub.scipy_csr("norm").toarray(), full.scipy_csr("norm").toarray()[:, genes]
    )


def test_rejects_repeated_genes(reader):
    with pytest.raises(ValueError, match="repeated"):
        bv.CellLoader(reader, genes=np.array([1, 1], dtype=np.uint32))


def test_rejects_out_of_range_genes(reader):
    with pytest.raises(ValueError, match="out of range"):
        bv.CellLoader(reader, genes=np.array([N_GENES], dtype=np.uint32))


def _cache(reader, cells, genes, max_bytes=10**9):
    return bv._bixverse.CountCache.build(reader, cells, genes, max_bytes)


def test_cached_counts_give_the_batches_of_the_store(reader):
    cells = np.array([190, 5, 9, 2, 150, 77, 31], dtype=np.uint32)
    genes = np.array([40, 3, 17, 0, 49], dtype=np.uint32)
    kwargs: dict[str, Any] = {
        "batch_size": 3,
        "seed": 5,
        "layer": "raw",
        "sparse": False,
    }
    stored = bv.CellLoader(reader, cells, genes=genes, **kwargs)
    cached = bv.CellLoader(
        reader, cells, genes=genes, cache=_cache(reader, cells, genes), **kwargs
    )
    for a, b in zip(stored, cached, strict=True):
        np.testing.assert_array_equal(a.cell_ids, b.cell_ids)
        np.testing.assert_array_equal(a.raw, b.raw)


def test_count_cache_reports_size_and_empty_cells(reader, truth):
    cells = np.arange(N_CELLS, dtype=np.uint32)
    genes = np.array([0, 1], dtype=np.uint32)
    cache = _cache(reader, cells, genes)
    np.testing.assert_array_equal(
        cache.empty_cells, np.flatnonzero(truth[:, :2].sum(axis=1) == 0)
    )
    assert cache.n_bytes > 0
    assert _cache(reader, cells, genes, cache.n_bytes) is not None
    assert _cache(reader, cells, genes, cache.n_bytes - 1) is None


def test_count_cache_refuses_other_cells_genes_and_layers(reader):
    cells, genes = np.arange(10, dtype=np.uint32), np.arange(5, dtype=np.uint32)
    cache = _cache(reader, cells, genes)
    with pytest.raises(ValueError, match="other cells or genes"):
        bv.CellLoader(reader, genes=genes, layer="raw", sparse=False, cache=cache)
    with pytest.raises(ValueError, match="other cells or genes"):
        bv.CellLoader(reader, cells, layer="raw", sparse=False, cache=cache)
    with pytest.raises(ValueError, match="dense raw"):
        bv.CellLoader(reader, cells, genes=genes, cache=cache)


def test_block_shuffle_visits_every_cell_once(reader, truth):
    loader = bv.CellLoader(
        reader, batch_size=33, seed=7, layer="raw", sparse=False, shuffle_block=8
    )
    batches = list(loader)
    assert [len(b.cell_ids) for b in batches] == [33] * 6 + [2]
    ids = np.concatenate([b.cell_ids for b in batches])
    assert not np.array_equal(ids, np.arange(N_CELLS))
    np.testing.assert_array_equal(np.sort(ids), np.arange(N_CELLS))
    np.testing.assert_array_equal(np.vstack([b.raw for b in batches]), truth[ids])


def test_rejects_an_empty_shuffle_block(reader):
    with pytest.raises(ValueError, match="shuffle_block"):
        bv.CellLoader(reader, shuffle_block=0)


@pytest.mark.parametrize("sparse", [True, False])
@pytest.mark.parametrize("batch_size", [1, 7, 64, 3000])
def test_batches_cut_from_one_read_hold_their_own_cells(tmp_path, batch_size, sparse):
    path = tmp_path / "counts.bin"
    truth = np.asarray(bv._bixverse._write_synthetic_store(str(path), 5000, 20, 0.3, 1))
    loader = bv.CellLoader(
        bv.CellReader(str(path)),
        batch_size=batch_size,
        seed=2,
        layer="raw",
        sparse=sparse,
    )
    batches = list(loader)
    assert [len(b.cell_ids) for b in batches[:-1]] == [batch_size] * (len(loader) - 1)
    ids = np.concatenate([b.cell_ids for b in batches])
    np.testing.assert_array_equal(np.sort(ids), np.arange(5000))
    rows = [b.scipy_csr().toarray() if sparse else b.raw for b in batches]
    np.testing.assert_array_equal(np.vstack(rows), truth[ids])
