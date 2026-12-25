"""Ingestion, writers, store maintenance and downloads.

Round trips through the writers and loaders, the encoding rules,
the archive, and the download cache.
"""

import gzip
import json
import shutil
import sys
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp

import bixverse as bv
from bixverse._core import db
from bixverse._core.ingest import _make_unique
from bixverse._core.state import CsrMatrix
from bixverse._core.writers import _permute_square, h5ad_columns
from bixverse.params import (
    HvgParams,
    MinQualityParams,
    MtxIoParams,
    SyntheticDataParams,
)

QC = MinQualityParams(min_unique_genes=1, min_lib_size=1, min_cells=1)


@pytest.fixture(scope="module")
def data():
    """A small synthetic experiment."""
    return bv.io.generate_single_cell_test_data(
        SyntheticDataParams(n_cells=120, n_genes=40), seed=9
    )


def _dense(sc: bv.SingleCells) -> np.ndarray:
    return bv.get_counts(sc).scipy_csr().toarray()


def _truth(d) -> np.ndarray:
    return d.counts.scipy_csr().toarray()


###########
# Loaders #
###########


def test_load_csr_takes_scipy_and_keeps_every_cell(data, tmp_path):
    csr = sp.csr_matrix(_truth(data))
    sc = bv.io.load_csr(tmp_path / "sc", csr, data.obs, data.var, qc=QC)
    assert sc.shape == (120, 40)
    np.testing.assert_array_equal(_dense(sc), _truth(data))
    assert sc.obs()["cell_id"].to_list() == data.obs["cell_id"].to_list()
    lib = sc.obs(cols=["lib_size"])["lib_size"].to_numpy()
    np.testing.assert_array_equal(lib, _truth(data).sum(axis=1))


def test_load_csr_snake_cases_and_dedups_obs_names(data, tmp_path):
    obs = data.obs.rename({"cell_id": "Barcode", "cell_grp": "CellGrp"}).with_columns(
        pl.lit(1).alias("cell_grp")
    )
    sc = bv.io.load_csr(tmp_path / "sc", data.counts, obs, data.var, qc=QC)
    cols = sc.obs().columns
    assert cols[:2] == ["cell_idx", "cell_id"]
    assert "cell_grp" in cols and "cell_grp.1" in cols


def test_load_csr_rejects_fractional_counts(data, tmp_path):
    bad = CsrMatrix(
        data.counts.data + 0.5, data.counts.indices, data.counts.indptr, (120, 40)
    )
    with pytest.raises(ValueError, match="integers"):
        bv.io.load_csr(tmp_path / "sc", bad, data.obs, data.var, qc=QC)
    with pytest.raises(ValueError, match="rows"):
        bv.io.load_csr(tmp_path / "sc", data.counts, data.obs[:5], data.var, qc=QC)


def test_qc_drops_cells_and_genes(data, tmp_path):
    strict = MinQualityParams(min_unique_genes=25, min_lib_size=1, min_cells=1)
    sc = bv.io.load_csr(tmp_path / "sc", data.counts, data.obs, data.var, qc=strict)
    kept = (_truth(data) > 0).sum(axis=1) >= 25
    assert sc.dims[0] == int(kept.sum())
    assert sc.obs()["cell_id"].to_list() == data.obs["cell_id"].filter(kept).to_list()


def test_h5ad_round_trip_and_auto_slot(data, tmp_path):
    f = tmp_path / "x.h5ad"
    bv.io.write_h5ad_sc(f, data.counts, data.obs, data.var)
    assert bv.io.detect_raw_count_slot(f) == "X"
    meta = bv.io.read_h5ad_metadata(f)
    obs = meta["obs"]
    assert isinstance(obs, pl.DataFrame)
    assert meta["dims"] == (120, 40)
    assert obs["cell_id"].to_list() == data.obs["cell_id"].to_list()
    sc = bv.io.load_h5ad(tmp_path / "sc", f, qc=QC)
    np.testing.assert_array_equal(_dense(sc), _truth(data))
    with pytest.raises(FileExistsError):
        bv.io.write_h5ad_sc(f, data.counts, data.obs, data.var, overwrite=False)


@pytest.mark.parametrize("layout", ["raw", "layer"])
def test_load_h5ad_reads_counts_from_the_slot_not_x(data, layout, tmp_path):
    # raw keeps every gene while X is a subset; a layer can be CSC under a CSR X
    ad = pytest.importorskip("anndata")
    sp = pytest.importorskip("scipy.sparse")
    counts = sp.csr_matrix(_truth(data).astype(np.float32))
    a = ad.AnnData(X=counts * 0.37)
    a.obs_names = data.obs["cell_id"].to_list()
    a.var_names = data.var["gene_id"].to_list()
    if layout == "raw":
        a.raw = ad.AnnData(X=counts, obs=a.obs, var=a.var)
        a = a[:, 1::2].copy()
    else:
        a.layers["counts"] = counts.tocsc()
    f = tmp_path / "x.h5ad"
    a.write_h5ad(f)

    sc = bv.io.load_h5ad(tmp_path / "sc", f, qc=QC)
    np.testing.assert_array_equal(_dense(sc), _truth(data))
    assert sc.var()["gene_id"].to_list() == data.var["gene_id"].to_list()

    multi = bv.io.load_multi_h5ad(
        tmp_path / "multi", bv.io.prescan_h5ad_files({"a": f, "b": f}), qc=QC
    )
    np.testing.assert_array_equal(_dense(multi), np.tile(_truth(data), (2, 1)))
    assert multi.var()["gene_id"].to_list() == data.var["gene_id"].to_list()


def _anndata(data, **obs_cols):
    """The fixture as anndata writes it: pandas string indexes and columns."""
    ad = pytest.importorskip("anndata")
    a = ad.AnnData(X=sp.csr_matrix(_truth(data).astype(np.float32)))
    a.obs_names = data.obs["cell_id"].to_list()
    a.var_names = data.var["gene_id"].to_list()
    for name, values in obs_cols.items():
        a.obs[name] = values
    return a


def test_multi_h5ad_keeps_gene_columns_from_the_first_file_holding_a_gene(
    data, tmp_path
):
    a, b = _anndata(data), _anndata(data)
    a.var["symbol"] = [f"S{i}" for i in range(40)]
    b.var["symbol"] = [f"other{i}" for i in range(40)]
    a[:, :30].copy().write_h5ad(tmp_path / "a.h5ad")
    b.write_h5ad(tmp_path / "b.h5ad")
    prescan = bv.io.prescan_h5ad_files(
        {"a": tmp_path / "a.h5ad", "b": tmp_path / "b.h5ad"}, gene_universe="union"
    )

    var = bv.io.load_multi_h5ad(tmp_path / "sc", prescan, qc=QC).var()

    symbols = dict(zip(var["gene_id"], var["symbol"], strict=True))
    truth = data.var["gene_id"].to_list()
    assert symbols[truth[0]] == "S0"
    assert symbols[truth[35]] == "other35"


@pytest.mark.parametrize("fmt", ["h5ad", "zarr"])
def test_prescan_reads_a_named_nullable_var_index(data, fmt, tmp_path):
    ad = pytest.importorskip("anndata")
    a = _anndata(data)
    a.var["symbol"] = [f"S{i:02d}" for i in range(40)]
    a.var.index.name = "ensembl"
    f = tmp_path / f"x.{fmt}"
    with ad.settings.override(allow_write_nullable_strings=True):
        getattr(a, f"write_{fmt}")(f)
    files = {"a": f, "b": f}

    prescan = bv.io.prescan_h5ad_files(files)
    assert list(prescan.universe) == data.var["gene_id"].to_list()
    sc = bv.io.load_multi_h5ad(tmp_path / "sc", prescan, qc=QC)
    assert sc.var()["gene_id"].to_list() == data.var["gene_id"].to_list()

    by_symbol = bv.io.prescan_h5ad_files(files, var_index="symbol")
    assert list(by_symbol.universe) == a.var["symbol"].tolist()


def test_legacy_compound_obs_says_how_to_fix(data, tmp_path):
    h5py = pytest.importorskip("h5py")
    f = tmp_path / "x.h5ad"
    with h5py.File(f, "w") as h:
        h["X"] = _truth(data).astype(np.float32)
        for name, frame in (("obs", data.obs), ("var", data.var)):
            table = np.zeros(frame.height, dtype=[("index", "S16")])
            table["index"] = frame[frame.columns[0]].to_list()
            h[name] = table
    with pytest.raises(bv.BixverseError, match="re-save"):
        bv.io.load_h5ad(tmp_path / "sc", f, qc=QC)


@pytest.mark.parametrize(
    "start",
    [2**31 - 1, -(2**31), 2**53, 2**63 - 120],  # the second is R's NA
)
def test_load_h5ad_keeps_integers_beyond_int32(data, start, tmp_path):
    big = np.arange(120, dtype=np.int64) + start
    f = tmp_path / "x.h5ad"
    _anndata(data, big=big).write_h5ad(f)
    sc = bv.io.load_h5ad(tmp_path / "sc", f, qc=QC)
    np.testing.assert_array_equal(sc.obs(cols=["big"])["big"].to_numpy(), big)


def test_h5ad_uint64_beyond_int64_is_skipped_not_rounded(data, tmp_path):
    big = np.arange(120, dtype=np.uint64) + np.uint64(2**63)
    f = tmp_path / "x.h5ad"
    _anndata(data, big=big).write_h5ad(f)
    sc = bv.io.load_h5ad(tmp_path / "sc", f, qc=QC)
    assert "big" not in sc.obs().columns


def test_h5ad_export_keeps_large_integers_exact(data, tmp_path):
    big = np.arange(120, dtype=np.int64) + 2**53
    f = tmp_path / "x.h5ad"
    _anndata(data, big=big).write_h5ad(f)
    sc = bv.io.load_h5ad(tmp_path / "sc", f, qc=QC)
    out = tmp_path / "out.h5ad"
    bv.io.save_h5ad(sc, out)
    back = pytest.importorskip("anndata").read_h5ad(out)
    assert back.obs["big"].astype(str).astype("int64").tolist() == big.tolist()


@pytest.mark.parametrize("index_name", [None, "cell_id"])
def test_load_h5ad_honours_cell_id_col_beside_an_index(data, index_name, tmp_path):
    codes = [f"code{i}" for i in range(120)]
    f = tmp_path / "x.h5ad"
    a = _anndata(data, code=codes)
    a.obs.index.name = index_name
    a.write_h5ad(f)
    sc = bv.io.load_h5ad(tmp_path / "sc", f, qc=QC, cell_id_col="code")
    assert sc.obs()["cell_id"].to_list() == codes
    assert sc.obs()["index"].to_list() == data.obs["cell_id"].to_list()
    # naming the index itself stays valid
    sc = bv.io.load_h5ad(tmp_path / "sc2", f, qc=QC, cell_id_col="_index")
    assert sc.obs()["cell_id"].to_list() == data.obs["cell_id"].to_list()
    with pytest.raises(bv.BixverseError, match="'cdoe' not found"):
        bv.io.load_h5ad(tmp_path / "sc3", f, qc=QC, cell_id_col="cdoe")


def test_load_h5ad_stores_a_numeric_cell_id_col_as_strings(data, tmp_path):
    f = tmp_path / "x.h5ad"
    _anndata(data, num=np.arange(120)).write_h5ad(f)
    sc = bv.io.load_h5ad(tmp_path / "sc", f, qc=QC, cell_id_col="num")
    assert sc.obs()["cell_id"].to_list() == [str(i) for i in range(120)]
    assert sc.cell_indices(["7"]).tolist() == [7]


def test_a_source_to_keep_column_does_not_filter_cells(data, tmp_path):
    f = tmp_path / "x.h5ad"
    _anndata(data, to_keep=np.arange(120) < 10).write_h5ad(f)
    with pytest.warns(UserWarning, match="to_keep"):
        sc = bv.io.load_h5ad(tmp_path / "sc", f, qc=QC)
    assert sc.cells_to_keep.size == 120
    assert sc.obs()["to_keep_source"].sum() == 10


def test_duplicate_ids_warn_and_are_refused_by_name(data, tmp_path):
    obs = data.obs.with_columns(
        cell_id=pl.Series(["twin", "twin", *data.obs["cell_id"].to_list()[2:]])
    )
    genes = data.var["gene_id"].to_list()
    var = data.var.with_columns(gene_id=pl.Series(["dup", "dup", *genes[2:]]))
    with pytest.warns(UserWarning, match="ids are not unique"):
        sc = bv.io.load_csr(tmp_path / "sc", data.counts, obs, var, qc=QC)
    assert sc.var()["gene_id"].to_list()[:2] == ["dup", "dup"]
    assert sc.gene_indices([genes[5]]).tolist() == [5]
    with pytest.raises(ValueError, match="'dup' is ambiguous"):
        sc.gene_indices(["dup"])
    with pytest.raises(ValueError, match="'twin' is ambiguous"):
        sc.cell_indices(["twin"])


def test_load_h5ad_without_raw_counts_raises(data, tmp_path):
    frac = CsrMatrix(
        data.counts.data * 0.37, data.counts.indices, data.counts.indptr, (120, 40)
    )
    f = tmp_path / "frac.h5ad"
    bv.io.write_h5ad_sc(f, frac, data.obs, data.var)
    assert bv.io.detect_raw_count_slot(f) is None
    with pytest.raises(ValueError, match="raw count slot"):
        bv.io.load_h5ad(tmp_path / "sc", f, qc=QC)


def test_gene_major_mtx_round_trip(data, tmp_path):
    bv.io.write_cellranger_output(
        tmp_path / "cr",
        data.counts,
        data.obs,
        data.var,
        rows="genes",
        format_type="tsv",
    )
    params = MtxIoParams(
        path_mtx=str(tmp_path / "cr" / "matrix.mtx"),
        path_obs=str(tmp_path / "cr" / "barcodes.tsv"),
        path_var=str(tmp_path / "cr" / "features.tsv"),
        cells_as_rows=False,
        has_hdr=True,
    )
    sc = bv.io.load_mtx(tmp_path / "sc", params, qc=QC)
    np.testing.assert_array_equal(_dense(sc), _truth(data))
    assert sc.var()["ensembl_id"].to_list() == data.var["ensembl_id"].to_list()


def test_tenx_v2_round_trip(data, tmp_path):
    f = tmp_path / "v2.h5"
    features = pl.DataFrame({"id": data.var["gene_id"], "name": data.var["ensembl_id"]})
    bv.io.write_tenx_h5_sc(
        f, data.counts, data.obs["cell_id"].to_list(), features, version="v2"
    )
    meta = bv.io.read_tenx_h5_metadata(f)
    assert meta["version"] == "v2"
    assert meta["feature_types"] is None
    var = meta["var"]
    assert isinstance(var, pl.DataFrame)
    assert var[".id"].to_list() == data.var["gene_id"].to_list()
    sc = bv.io.load_tenx_h5(tmp_path / "sc", f, qc=QC)
    np.testing.assert_array_equal(_dense(sc), _truth(data))


@pytest.mark.parametrize("fmt", ["mtx", "tenx"])
def test_multi_loads_keep_the_gene_columns_of_a_single_load(data, fmt, tmp_path):
    cells = data.obs["cell_id"].to_list()
    if fmt == "tenx":
        features = pl.DataFrame(
            {"id": data.var["gene_id"], "name": data.var["ensembl_id"]}
        )
        f = tmp_path / "x.h5"
        bv.io.write_tenx_h5_sc(f, data.counts, cells, features)
        single = bv.io.load_tenx_h5(tmp_path / "one", f, qc=QC)
        prescan = bv.io.prescan_tenx_h5_files({"a": f, "b": f})
        multi = bv.io.load_multi_tenx_h5(tmp_path / "two", prescan, qc=QC)
    else:
        dirs = [tmp_path / "a", tmp_path / "b"]
        for d in dirs:
            bv.io.write_cellranger_output(
                d, data.counts, data.obs, data.var, rows="genes", format_type="tsv"
            )
        params = bv.io.get_cell_ranger_params(dirs[0], has_hdr=True)
        single = bv.io.load_mtx(tmp_path / "one", params, qc=QC)
        prescan = bv.io.prescan_mtx_dirs(dirs, ["a", "b"], has_hdr=True)
        multi = bv.io.load_multi_mtx(tmp_path / "two", prescan, qc=QC)

    # no_cells_exp counts the cells, which the second file doubles
    expected = single.var().drop("no_cells_exp")
    assert multi.var().drop("no_cells_exp").equals(expected)


def test_multi_loads_survive_awkward_gene_files(data, tmp_path):
    dirs = [tmp_path / "a", tmp_path / "b"]
    for d in dirs:
        bv.io.write_cellranger_output(
            d, data.counts, data.obs, data.var, rows="genes", format_type="tsv"
        )
        with (d / "features.tsv").open("a") as f:
            f.write("\n")
    prescan = bv.io.prescan_mtx_dirs(dirs, ["a", "b"], has_hdr=True)
    sc = bv.io.load_multi_mtx(tmp_path / "blank", prescan, qc=QC)
    assert sc.var()["ensembl_id"].to_list() == data.var["ensembl_id"].to_list()

    # two columns that snake_case to one name: the load keeps the ids
    a = _anndata(data)
    a.var["Symbol"] = a.var["symbol"] = a.var_names.to_list()
    a.write_h5ad(tmp_path / "x.h5ad")
    prescan = bv.io.prescan_h5ad_files(
        {"a": tmp_path / "x.h5ad", "b": tmp_path / "x.h5ad"}
    )
    with pytest.warns(UserWarning, match="gene_id only"):
        sc = bv.io.load_multi_h5ad(tmp_path / "dup", prescan, qc=QC)
    assert sc.var()["gene_id"].to_list() == data.var["gene_id"].to_list()


def test_multi_h5ad_keeps_the_index_next_to_a_named_var_index(data, tmp_path):
    a = _anndata(data)
    a.var["symbol"] = [f"S{i:02d}" for i in range(40)]
    a.write_h5ad(tmp_path / "x.h5ad")
    prescan = bv.io.prescan_h5ad_files(
        {"a": tmp_path / "x.h5ad", "b": tmp_path / "x.h5ad"}, var_index="symbol"
    )
    var = bv.io.load_multi_h5ad(tmp_path / "sc", prescan, qc=QC).var()
    assert var["gene_id"].to_list() == a.var["symbol"].tolist()
    assert var["var_index"].to_list() == data.var["gene_id"].to_list()


def test_merge_rejects_merged_input(data, tmp_path):
    a = bv.io.load_csr(tmp_path / "a", data.counts, data.obs, data.var, qc=QC)
    b = bv.io.load_csr(tmp_path / "b", data.counts, data.obs, data.var, qc=QC)
    m = bv.io.merge_sc_experiments(tmp_path / "m", [a, b], ["a", "b"])
    assert m.shape == (240, 40)
    np.testing.assert_array_equal(_dense(m), np.vstack([_truth(data)] * 2))
    with pytest.raises(ValueError, match="already has an exp_id"):
        bv.io.merge_sc_experiments(tmp_path / "m2", [m, a], ["m", "a"])


#####################
# Store maintenance #
#####################


def test_archive_restores_on_load_existing(data, tmp_path):
    sc = bv.io.load_csr(tmp_path / "sc", data.counts, data.obs, data.var, qc=QC)
    before = _dense(sc)
    stats = bv.io.archive_sc_exp(sc)
    assert stats["n_cells"] == 120
    assert not sc.cells_path.exists() and not sc.genes_path.exists()
    np.testing.assert_array_equal(_dense(bv.io.load_existing(tmp_path / "sc")), before)


def test_upgrade_is_a_no_op_on_v5(data, tmp_path):
    sc = bv.io.load_csr(tmp_path / "sc", data.counts, data.obs, data.var, qc=QC)
    assert bv._bixverse.file_version(sc.cells_path) == 5
    assert bv.io.upgrade_sc_store(sc) is sc
    assert not (sc.dir / "counts_cells.bin.v4.bak").exists()


###########
# Writers #
###########


def test_h5ad_column_encoding_follows_r():
    frame = pl.DataFrame(
        {
            "grp": ["b", "a", "b"],
            "uniq": ["x", None, "z"],
            "n": [1, None, 3],
            "flag": [True, False, True],
            "empty": pl.Series([None, None, None], dtype=pl.String),
        }
    )
    cols = {
        name: (kind, payload)
        for name, kind, payload in h5ad_columns(frame, factorise=True)
    }
    kind, payload = cols["grp"]
    assert isinstance(payload, tuple)
    codes, levels = payload
    assert (kind, codes.tolist(), levels) == ("categorical", [1, 0, 1], ["a", "b"])
    assert cols["uniq"] == ("string", ["x", "NA", "z"])
    n_kind, n_payload = cols["n"]
    assert isinstance(n_payload, list | np.ndarray)
    assert n_kind == "float" and np.isnan(n_payload[1])
    assert cols["flag"][0] == "bool"
    # repeated values factorise, but there is no level to write
    assert cols["empty"] == ("string", ["NA", "NA", "NA"])


def test_permute_square_matches_dense():
    rng = np.random.default_rng(0)
    dense = (rng.random((6, 6)) < 0.4) * rng.random((6, 6)).astype(np.float32)
    s = sp.csr_matrix(dense.astype(np.float32))
    m = CsrMatrix(
        s.data.astype(np.float32),
        s.indices.astype(np.uint32),
        s.indptr.astype(np.int64),
        (6, 6),
    )
    order = np.array([3, 0, 5, 1, 4, 2])
    out = _permute_square(m, order)
    np.testing.assert_allclose(out.scipy_csr().toarray(), dense[np.ix_(order, order)])


def test_save_h5ad_skips_stale(data, tmp_path):
    sc = bv.io.load_csr(tmp_path / "sc", data.counts, data.obs, data.var, qc=QC)
    sc.set_cells_to_keep(np.array([7, 3, 50, 20], dtype=np.uint32))
    sc.cache.embeddings["old"] = np.zeros((4, 2), dtype=np.float32)
    sc.stamp("old")
    keep = np.array([7, 3, 50, 1], dtype=np.uint32)
    with pytest.warns(UserWarning, match="stale"):
        sc.set_cells_to_keep(keep)
    sc.cache.embeddings["umap"] = np.arange(8, dtype=np.float32).reshape(4, 2)
    sc.stamp("umap")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = bv.io.save_h5ad(sc, tmp_path / "s.h5ad")
    assert any("Skipping 'old'" in str(w.message) for w in caught)
    back = bv.io.load_h5ad(tmp_path / "back", out, qc=QC)
    # gene QC on four cells drops the genes none of them express
    sub = _truth(data)[np.sort(keep)]
    np.testing.assert_array_equal(_dense(back), sub[:, sub.sum(axis=0) > 0])


#############
# Synthetic #
#############


def test_synthetic_samples_and_seed():
    p = SyntheticDataParams(n_cells=90, n_genes=30, n_samples=3, sample_bias="even")
    a = bv.io.generate_single_cell_test_data(p, seed=1)
    b = bv.io.generate_single_cell_test_data(p, seed=1)
    assert a.obs.columns == ["cell_id", "cell_grp", "batch_index", "sample_id"]
    np.testing.assert_array_equal(a.counts.data, b.counts.data)
    assert a.obs["cell_id"][0] == "cell_01"


##########
# Helpers #
##########


def test_make_unique_matches_r():
    assert _make_unique(["a", "a", "b", "a", "a.1"]) == ["a", "a.2", "b", "a.3", "a.1"]


def test_rbind_fill_unions_levels():
    one = pl.DataFrame({"g": pl.Series(["x", "y"], dtype=pl.Enum(["y", "x"]))})
    two = pl.DataFrame({"g": ["z", "x"], "n": [1, 2]})
    out = db.rbind_fill([one, two])
    assert out.columns == ["g", "n"]
    assert out["g"].dtype == pl.Enum(["y", "x", "z"])
    assert out["n"].to_list() == [None, None, 1, 2]


###########
# Reloads #
###########


@pytest.fixture
def other():
    """A second, smaller experiment to load over the first."""
    return bv.io.generate_single_cell_test_data(
        SyntheticDataParams(n_cells=50, n_genes=40), seed=1
    )


def _load_with_memory(data, directory: Path) -> bv.SingleCells:
    sc = bv.io.load_csr(directory, data.counts, data.obs, data.var, qc=QC)
    sc.set_cells_to_keep(np.arange(10, dtype=np.uint32))
    bv.io.save(sc)
    return sc


def test_save_keeps_results_the_object_never_loaded(data, tmp_path):
    embed = pytest.importorskip("bixverse.embed", exc_type=ImportError)
    path = tmp_path / "sc"
    sc = bv.io.load_csr(path, data.counts, data.obs, data.var, qc=QC)
    bv.pp.find_hvg(sc, hvg_no=15)
    bv.pp.calculate_pca(sc, 3)
    bv.graph.find_neighbours(sc)
    embed.umap(sc)
    bv.io.save(sc)
    files = [path / name for name in ("memory_py.npz", "memory_py.json")]
    before = [f.read_bytes() for f in files]

    with pytest.raises(FileExistsError, match="load_existing"):
        bv.io.save(bv.SingleCells(path))

    assert [f.read_bytes() for f in files] == before
    back = bv.io.load_existing(path)
    old, new = sc.cache, back.cache
    np.testing.assert_array_equal(new.pca_factors, old.pca_factors)
    np.testing.assert_array_equal(new.embeddings["umap"], old.embeddings["umap"])
    assert new.connectivities is not None and old.connectivities is not None
    assert (new.connectivities.scipy_csr() != old.connectivities.scipy_csr()).nnz == 0
    bv.io.save(back)  # loaded them, so may replace them
    bv.io.save(back)


def test_failed_reload_keeps_the_old_experiment(data, other, tmp_path):
    ad = pytest.importorskip("anndata")
    a = ad.AnnData(X=sp.csr_matrix(_truth(other).astype(np.float32)))
    a.obs["Batch"] = 1
    a.obs["batch"] = 2  # collides after snake_casing, once the counts are written
    a.write_h5ad(tmp_path / "bad.h5ad")
    _load_with_memory(data, tmp_path / "sc")
    files = sorted(p.name for p in (tmp_path / "sc").iterdir())

    with pytest.raises(bv.BixverseError, match="Duplicate column"):
        bv.io.load_h5ad(tmp_path / "sc", tmp_path / "bad.h5ad", qc=QC)

    assert sorted(p.name for p in (tmp_path / "sc").iterdir()) == files
    back = bv.io.load_existing(tmp_path / "sc")
    np.testing.assert_array_equal(_dense(back), _truth(data)[:10])


@pytest.mark.skipif(sys.platform == "win32", reason="cannot replace a mapped file")
def test_reload_replaces_the_old_experiment(data, other, tmp_path):
    old = _load_with_memory(data, tmp_path / "sc")
    before = _dense(old)

    new = bv.io.load_csr(tmp_path / "sc", other.counts, other.obs, other.var, qc=QC)

    np.testing.assert_array_equal(_dense(new), _truth(other))
    assert sorted(p.name for p in (tmp_path / "sc").iterdir()) == [
        "counts_cells.bin",
        "counts_genes.bin",
        "sc_duckdb.db",
    ]
    # a reader opened before the reload still holds the old file
    np.testing.assert_array_equal(_dense(old), before)


def test_a_replaced_experiment_refuses_the_old_object(data, other, tmp_path):
    old = bv.io.load_csr(tmp_path / "sc", data.counts, data.obs, data.var, qc=QC)
    subset = bv.SingleCellsSubset(old, "cell_grp", old.obs()["cell_grp"][0])
    new = bv.io.load_csr(tmp_path / "sc", other.counts, other.obs, other.var, qc=QC)
    for stale in (old, subset):
        with pytest.raises(RuntimeError, match="replaced"):
            _ = stale.genes_path
    with pytest.raises(RuntimeError, match="replaced"):
        old.obs()
    with pytest.raises(RuntimeError, match="replaced"):
        bv.io.save(old)
    assert "sc" in repr(old)
    assert new.obs().height == new.dims[0]


def test_load_h5ad_norm_takes_size_factors(data, tmp_path):
    counts = _truth(data)
    factors = counts.sum(axis=1) / counts.sum(axis=1).mean()
    a = _anndata(data, sf=factors)
    a.X = sp.csr_matrix(np.log1p(counts / factors[:, None]).astype(np.float32))
    a.write_h5ad(tmp_path / "x.h5ad")
    sc = bv.io.load_h5ad_norm(tmp_path / "sc", tmp_path / "x.h5ad", "sf", 1.0, qc=QC)
    np.testing.assert_array_equal(_dense(sc), counts)


def test_reload_drops_the_archive_of_the_old_experiment(data, other, tmp_path):
    bv.io.load_csr(tmp_path / "sc", data.counts, data.obs, data.var, qc=QC)
    archive = tmp_path / "sc" / "counts.bxa"
    archive.write_bytes(b"old")
    bv.io.load_csr(tmp_path / "sc", other.counts, other.obs, other.var, qc=QC)
    assert not archive.exists()


def test_interrupted_publish_leaves_no_stale_memory(data, other, tmp_path, monkeypatch):
    _load_with_memory(data, tmp_path / "sc")
    publish = bv._bixverse.publish_files

    def interrupted(*args):
        publish(*args)
        raise KeyboardInterrupt  # Ctrl-C while the files are flushed lands here

    monkeypatch.setattr(bv._bixverse, "publish_files", interrupted)
    with pytest.raises(KeyboardInterrupt):
        bv.io.load_csr(tmp_path / "sc", other.counts, other.obs, other.var, qc=QC)
    assert not list((tmp_path / "sc").glob("memory_py.*"))


def test_reload_drops_a_stale_duckdb_wal(data, other, tmp_path):
    bv.io.load_csr(tmp_path / "sc", data.counts, data.obs, data.var, qc=QC)
    wal = tmp_path / "sc" / "sc_duckdb.db.wal"
    with db.connect(db.db_path(tmp_path / "sc")) as con:
        con.execute("PRAGMA disable_checkpoint_on_shutdown")
        con.execute("SET checkpoint_threshold = '1TB'")
        con.execute("CREATE TABLE left_behind AS SELECT 1 AS x")
    assert wal.exists()

    sc = bv.io.load_csr(tmp_path / "sc", other.counts, other.obs, other.var, qc=QC)

    assert not wal.exists()
    assert sc.obs()["cell_id"].to_list() == other.obs["cell_id"].to_list()


@pytest.mark.parametrize(
    "loader",
    [
        "csr",
        "h5ad",
        "stream_h5ad",
        "h5ad_norm",
        "multi_h5ad",
        "mtx",
        "multi_mtx",
        "tenx_h5",
        "multi_tenx_h5",
    ],
)
def test_overwrite_false_refuses_a_used_directory(data, loader, tmp_path):
    h5ad, h5, cr = tmp_path / "x.h5ad", tmp_path / "x.h5", tmp_path / "cr"
    bv.io.write_h5ad_sc(h5ad, data.counts, data.obs, data.var)
    features = pl.DataFrame({"id": data.var["gene_id"], "name": data.var["gene_id"]})
    bv.io.write_tenx_h5_sc(h5, data.counts, data.obs["cell_id"].to_list(), features)
    bv.io.write_cellranger_output(
        cr, data.counts, data.obs, data.var, rows="genes", format_type="tsv"
    )
    bv.io.load_csr(tmp_path / "sc", data.counts, data.obs, data.var, qc=QC)
    load = {
        "csr": lambda d, **kw: bv.io.load_csr(d, data.counts, data.obs, data.var, **kw),
        "h5ad": lambda d, **kw: bv.io.load_h5ad(d, h5ad, **kw),
        "stream_h5ad": lambda d, **kw: bv.io.stream_h5ad(d, h5ad, **kw),
        "h5ad_norm": lambda d, **kw: bv.io.load_h5ad_norm(d, h5ad, "n", 1e4, **kw),
        "multi_h5ad": lambda d, **kw: bv.io.load_multi_h5ad(
            d, bv.io.prescan_h5ad_files({"a": h5ad, "b": h5ad}), **kw
        ),
        "mtx": lambda d, **kw: bv.io.load_mtx(
            d, bv.io.get_cell_ranger_params(cr, has_hdr=True), **kw
        ),
        "multi_mtx": lambda d, **kw: bv.io.load_multi_mtx(
            d, bv.io.prescan_mtx_dirs([cr, cr], ["a", "b"], has_hdr=True), **kw
        ),
        "tenx_h5": lambda d, **kw: bv.io.load_tenx_h5(d, h5, **kw),
        "multi_tenx_h5": lambda d, **kw: bv.io.load_multi_tenx_h5(
            d, bv.io.prescan_tenx_h5_files({"a": h5, "b": h5}), **kw
        ),
    }[loader]
    with pytest.raises(FileExistsError):
        load(tmp_path / "sc", qc=QC, overwrite=False)
    assert bv.io.load_existing(tmp_path / "sc").shape == (120, 40)


#############
# Downloads #
#############


def test_downloads_hit_the_cache(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        raise AssertionError("a cached download touched the network")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    cached = {
        bv.io.download_pbmc3k: "filtered_gene_bc_matrices/hg19",
        bv.io.download_pbmc8k: "pmbc-8k",
        bv.io.download_demuxlet_pbmc: "demuxlet_PBMCs",
        bv.io.download_pbmc_batches: "pbmc_batches",
        bv.io.download_pbmc_1k_5p: "sc5p_v2_hs_PBMC_1k_raw_feature_bc_matrix.h5",
        bv.io.download_cd34_data: "cd34_multiome_rna.h5ad",
        bv.io.download_dialogue_uc: "dialogue_uc.h5ad",
        bv.io.download_marrow_cd34: "marrow_sample_scseq_counts.h5ad",
        bv.io.download_pbmc_totalseq_data: "10k_Human_PBMC_TotalSeqB.h5",
        bv.io.download_kang_pbmc: "kang18_8vs8.h5ad",
        bv.io.download_thymus_ageing: "thymus_ageing_droplet.h5ad",
    }
    for fn, rel in cached.items():
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"cached")
        assert fn(tmp_path) == target


######################
# Review regressions #
######################

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize(
    "name",
    [
        "anndata_csr.h5ad",
        "anndata_csc.h5ad",
        "anndata_dense.h5ad",
        "anndata_csr_v2.zarr",
        "anndata_csc_v2.zarr",
        "anndata_dense_v2.zarr",
        "anndata_csr_v3.zarr",
        "anndata_csc_v3.zarr",
        "anndata_dense_v3.zarr",
        "anndata_csr_v3_sharded.zarr",
    ],
)
def test_reads_an_h5ad_anndata_wrote(name, tmp_path):
    # written by anndata (dev/gen_anndata_fixture.py), not by bixverse, so a
    # convention the reader and writer share cannot pass unnoticed
    truth = np.load(FIXTURES / "anndata_counts.npy")
    f = FIXTURES / name
    meta = bv.io.read_h5ad_metadata(f)
    assert meta["dims"] == truth.shape
    obs = meta["obs"]
    assert isinstance(obs, pl.DataFrame)
    assert obs["cell_id"].to_list() == [f"cell_{i}" for i in range(30)]
    sc = bv.io.load_h5ad(tmp_path / "sc", f, qc=QC)
    np.testing.assert_array_equal(_dense(sc), truth)
    assert sc.var()["gene_id"].to_list() == [f"gene_{j}" for j in range(12)]
    assert sorted(set(sc.obs()["cell_type"].to_list())) == ["a", "b", "c"]


def test_load_records_the_obs_cell_ids(tmp_path):
    # the hash covers the ids obs ends up with: same cells, same hash whatever
    # the source format, on both binaries
    from bixverse import _bixverse

    a = bv.io.load_h5ad(tmp_path / "a", FIXTURES / "anndata_csr.h5ad", qc=QC)
    b = bv.io.load_h5ad(tmp_path / "b", FIXTURES / "anndata_csc_v3.zarr", qc=QC)
    h = _bixverse.cell_id_hash(a.cells_path)
    assert h is not None
    assert _bixverse.cell_id_hash(a.genes_path) == h
    assert _bixverse.cell_id_hash(b.cells_path) == h
    ids = a.obs()["cell_id"].to_list()
    _bixverse.set_cell_ids(b.cells_path, b.genes_path, ids[::-1])
    assert _bixverse.cell_id_hash(b.cells_path) != h


def test_cell_ranger_params_find_gzipped_files(data, tmp_path):
    # Cell Ranger v3+ writes all three files gzipped
    bv.io.write_cellranger_output(
        tmp_path / "cr",
        data.counts,
        data.obs,
        data.var,
        rows="genes",
        format_type="tsv",
    )
    gz = tmp_path / "gz"
    gz.mkdir()
    for name in ("matrix.mtx", "barcodes.tsv", "features.tsv"):
        with (
            (tmp_path / "cr" / name).open("rb") as src,
            gzip.open(gz / f"{name}.gz", "wb") as dst,
        ):
            shutil.copyfileobj(src, dst)
    params = bv.io.get_cell_ranger_params(gz, has_hdr=True)
    assert params.path_mtx.endswith("matrix.mtx.gz")
    sc = bv.io.load_mtx(tmp_path / "sc", params, qc=QC)
    np.testing.assert_array_equal(_dense(sc), _truth(data))


@pytest.mark.parametrize("fmt", ["h5ad", "zarr"])
def test_save_round_trips_through_the_loader(data, fmt, tmp_path):
    sc = bv.io.load_csr(tmp_path / "sc", data.counts, data.obs, data.var, qc=QC)
    save = bv.io.save_zarr if fmt == "zarr" else bv.io.save_h5ad
    out = save(sc, tmp_path / f"out.{fmt}")
    assert bv.io.detect_raw_count_slot(out) == "layers.counts"
    back = bv.io.load_h5ad(tmp_path / "back", out, qc=QC)
    np.testing.assert_array_equal(_dense(back), _dense(sc))
    assert back.obs()["cell_id"].to_list() == sc.obs()["cell_id"].to_list()
    assert back.var()["gene_id"].to_list() == sc.var()["gene_id"].to_list()
    if fmt == "zarr":
        ad = pytest.importorskip("anndata")
        # X is log1p by default, so the raw counts are in layers["counts"]
        np.testing.assert_array_equal(
            sp.csr_array(ad.read_zarr(out).layers["counts"]).toarray(), _dense(sc)
        )


def test_varm_pcs_sit_on_the_genes_the_pca_ran_on(data, tmp_path):
    h5py = pytest.importorskip("h5py")
    sc = bv.io.load_csr(tmp_path / "sc", data.counts, data.obs, data.var, qc=QC)
    bv.pp.find_hvg(sc, hvg_no=15)
    assert sc.map.hvg is not None
    genes = sc.map.hvg.copy()
    bv.pp.calculate_pca(sc, 3)
    assert sc.cache.pca_loadings is not None
    loadings = sc.cache.pca_loadings.copy()
    # new HVGs after the PCA: the loadings still belong to the old ones
    bv.pp.find_hvg(sc, hvg_no=15, hvg_params=HvgParams(method="meanvarbin"))
    assert not np.array_equal(np.sort(sc.map.hvg), np.sort(genes))
    out = bv.io.save_h5ad(sc, tmp_path / "s.h5ad")
    with h5py.File(out) as f:
        pcs = f["varm/PCs"][:]
    np.testing.assert_allclose(pcs[genes], loadings, rtol=1e-6)
    others = np.setdiff1d(np.arange(sc.n_genes), genes)
    assert np.all(pcs[others] == 0)


@pytest.mark.parametrize("fmt", ["h5ad", "zarr"])
def test_save_writes_a_gene_selection(data, fmt, tmp_path):
    ad = pytest.importorskip("anndata")
    sc = bv.io.load_csr(tmp_path / "sc", data.counts, data.obs, data.var, qc=QC)
    bv.pp.find_hvg(sc, hvg_no=15)
    bv.pp.calculate_pca(sc, 3)
    full = bv.io.save_h5ad(sc, tmp_path / "full.h5ad")
    # out of store order, once as indices and once as ids
    idx = np.array([30, 2, 17, 5, 11], dtype=np.uint32)
    ids = sc.var().sort("gene_idx")["gene_id"].to_numpy()[idx].tolist()
    save = bv.io.save_zarr if fmt == "zarr" else bv.io.save_h5ad
    read = ad.read_zarr if fmt == "zarr" else ad.read_h5ad
    ref = ad.read_h5ad(full)
    for i, genes in enumerate((idx, ids)):
        got = read(save(sc, tmp_path / f"g{i}.{fmt}", genes=genes))
        assert got.var_names.tolist() == ids
        np.testing.assert_array_equal(
            sp.csr_array(got.X).toarray(),
            sp.csr_array(ref.X).toarray()[:, idx.astype(np.int64)],
        )
        np.testing.assert_array_equal(got.varm["PCs"], ref.varm["PCs"][idx])
        np.testing.assert_array_equal(
            sp.csr_array(got.layers["counts"]).toarray(),
            sp.csr_array(ref.layers["counts"]).toarray()[:, idx.astype(np.int64)],
        )
        assert got.obs_names.tolist() == ref.obs_names.tolist()
    with pytest.raises(ValueError, match="repeated"):
        save(sc, tmp_path / "bad", genes=[1, 1])


@pytest.mark.parametrize("store", ["counts_cells.bin", "counts_genes.bin"])
def test_verify_checks_both_store_files(data, store, tmp_path, monkeypatch):
    csr = sp.csr_matrix(_truth(data))
    bv.io.load_csr(tmp_path / "sc", csr, data.obs, data.var, qc=QC)
    assert bv.io.verify(tmp_path / "sc") is True
    path = tmp_path / "sc" / store
    raw = bytearray(path.read_bytes())
    # past the 128 byte header and the first chunk's length prefix and header
    raw[128 + 8 + 32] ^= 0x01
    path.write_bytes(bytes(raw))
    with pytest.raises(bv.SparseFileError, match="checksum"):
        bv.io.verify(tmp_path / "sc")
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(bv.SparseFileError, match="checksum"):
        bv.io.verify("~/sc")


@pytest.mark.parametrize("name", ["anndata_csr_v2.zarr", "anndata_csc_v2.zarr"])
def test_get_array_dtype_matches_the_zarr_metadata(name):
    meta = json.loads((FIXTURES / name / "X" / "data" / ".zarray").read_text())
    got = bv.io.get_array_dtype(FIXTURES / name, "X/data")
    assert got == np.dtype(meta["dtype"]).name


def test_get_array_dtype_h5ad_and_errors():
    got = bv.io.get_array_dtype(FIXTURES / "anndata_csr.h5ad", "X/data")
    assert got in {"int32", "int64", "uint32", "uint64", "float32", "float64"}
    assert bv.io.get_array_dtype(FIXTURES / "anndata_csr.h5ad", "X/indptr") is not None
    with pytest.raises(bv.BixverseError):
        bv.io.get_array_dtype(FIXTURES / "anndata_csr.h5ad", "X/nope")
    with pytest.raises(FileNotFoundError):
        bv.io.get_array_dtype(FIXTURES / "missing.h5ad", "X/data")


@pytest.mark.parametrize("gz", [False, True])
def test_read_mtx_csr_matches_the_truth_and_the_dtype(data, tmp_path, gz):
    bv.io.write_cellranger_output(
        tmp_path / "cr",
        data.counts,
        data.obs,
        data.var,
        rows="genes",
        format_type="tsv",
    )
    f = tmp_path / "cr" / "matrix.mtx"
    if gz:
        with f.open("rb") as src, gzip.open(f"{f}.gz", "wb") as dst:
            shutil.copyfileobj(src, dst)
        f = Path(f"{f}.gz")
    csr = bv.io.read_mtx_csr(f)
    assert isinstance(csr, bv.CsrMatrix)
    assert csr.shape == (120, 40)
    assert csr.data.dtype == np.float32 and csr.indices.dtype == np.uint32
    np.testing.assert_array_equal(csr.scipy_csr().toarray(), _truth(data))
    with pytest.raises(FileNotFoundError):
        bv.io.read_mtx_csr(tmp_path / "missing.mtx")
