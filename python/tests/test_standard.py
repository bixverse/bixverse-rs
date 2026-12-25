"""`bv.standard`: the namespace, and that each workflow verb is its `bv` calls."""

import gzip
import inspect
import subprocess
import sys

import h5py
import numpy as np
import polars as pl
import pytest
from scipy.io import mmwrite
from scipy.sparse import csr_matrix

import bixverse as bv
from bixverse._core import standard
from bixverse.params import MinQualityParams, NeighboursParams, SyntheticDataParams


def test_namespace():
    assert bv.st is bv.standard
    assert sys.modules["bixverse.standard"] is bv.st
    assert {"st", "standard"} <= set(bv.__all__)
    assert set(bv.st.__all__) <= set(dir(bv.st))
    for name in bv.st.__all__:
        kinds = {
            p.kind for p in inspect.signature(getattr(bv.st, name)).parameters.values()
        }
        assert inspect.Parameter.VAR_KEYWORD not in kinds


def test_import_leaves_the_optional_extras_alone():
    code = (
        "import sys, bixverse as bv; bv.st; "
        "assert not {'manifolds_rs', 'bixverse.embed'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


############
# Workflow #
############


@pytest.fixture
def fresh(tmp_path):
    """Builds the same experiment anew, with four `mt-` genes and two batches.
    `mask` turns the counts into others first."""
    data = bv.io.generate_single_cell_test_data(
        SyntheticDataParams(n_cells=600, n_genes=200), seed=7
    )
    row = pl.int_range(pl.len())
    obs = data.obs.with_columns(
        batch=pl.when(row % 2 == 0).then(pl.lit("x")).otherwise(pl.lit("y"))
    )
    var = data.var.with_columns(
        symbol=pl.when(row < 4).then(pl.format("mt-{}", row)).otherwise(pl.lit("g"))
    )

    def build(name, mask=lambda x: x):
        return bv.io.load_csr(
            tmp_path / name,
            mask(data.counts),
            obs,
            var,
            qc=MinQualityParams(min_unique_genes=1, min_lib_size=1, min_cells=1),
        )

    return build


def test_workflow_is_the_explicit_route(fresh):
    a, b = fresh("a"), fresh("b")
    v = {"verbose": False}

    bv.st.qc(a, batch_key="batch")
    ids = b.var().filter(pl.col("symbol").str.starts_with("mt-"))["gene_id"].to_list()
    bv.qc.gene_set_proportions(b, {"mito": ids}, **v)
    obs = b.obs(filtered=True)
    metrics = {
        "lib": obs["lib_size"].log10().to_numpy(),
        "nnz": obs["nnz"].log10().to_numpy(),
        "mito": obs["mito"].to_numpy(),
    }
    directions = {"lib": "below", "nnz": "below", "mito": "above"}
    res = bv.qc.run_cell_qc(
        metrics, b.cells_to_keep, directions=directions, groups=obs["batch"]
    )
    np.testing.assert_array_equal(a.obs()["qc_outlier"], res.combined)
    assert a.obs()["qc_outlier_mito"].equals(b.obs()["mito"].alias("qc_outlier_mito"))
    assert a.n_cells == 600

    bv.st.scdblfinder(a, batch_key="batch", **v)
    calls = bv.doublets.scdblfinder(b, group_by="batch", **v)
    np.testing.assert_array_equal(
        a.obs()["predicted_doublet"], calls.predicted_doublets
    )
    np.testing.assert_array_equal(
        a.obs()["predicted_doublet_score"], calls.doublet_score
    )

    good = ~pl.col("qc_outlier") & ~pl.col("predicted_doublet")
    bv.st.filter_cells(a, good)
    b.set_cells_to_keep(np.flatnonzero(~res.combined & ~calls.predicted_doublets))
    np.testing.assert_array_equal(a.cells_to_keep, b.cells_to_keep)

    bv.st.hvg(a, n_top_genes=40, batch_key="batch", **v)
    of = bv.pp.find_hvg_batch_aware(
        b, "batch", hvg_no=40, gene_comb_method="average", **v
    )
    np.testing.assert_array_equal(a.map.hvg, of.hvg_gene_idx)
    assert len(a.map.hvg) == 40
    bv.st.hvg(a, n_top_genes=40, **v)
    bv.pp.find_hvg(b, hvg_no=40, **v)
    np.testing.assert_array_equal(a.map.hvg, b.map.hvg)

    bv.st.pca(a, n_comps=10, **v)
    bv.pp.calculate_pca(b, 10, **v)
    np.testing.assert_array_equal(a.cache.pca_factors, b.cache.pca_factors)

    bv.st.neighbours(a, **v)
    bv.graph.find_neighbours(b, **v)
    np.testing.assert_array_equal(a.cache.knn.indices, b.cache.knn.indices)

    bv.st.cluster(a, resolution=2)
    bv.graph.find_clusters(b, res=2.0, name="leiden")
    assert a.obs()["leiden"].equals(b.obs()["leiden"])

    ours = bv.st.markers(a, "leiden", **v)
    assert ours.drop("gene_name").equals(bv.de.find_all_markers(b, "leiden", **v))
    names = dict(b.var().select("gene_id", "symbol").rows())
    assert ours["gene_name"].to_list() == [names[g] for g in ours["gene_id"]]
    assert a.cache_status()["stale"].sum() == b.cache_status()["stale"].sum() == 0


def test_qc_flags_nothing_where_the_mad_is_0(fresh):
    def few_reads_in_y(counts):
        counts = counts.scipy_csr().tolil()
        counts[[i for i in range(1, 600, 2) if i % 5], :4] = 0
        return counts.tocsr()

    sc = fresh("flat", few_reads_in_y)
    with pytest.warns(UserWarning, match=r"MAD of qc_outlier_mito is 0 in \['y'\]"):
        bv.st.qc(sc, batch_key="batch")
    y = sc.obs().filter(pl.col("batch") == "y", pl.col("qc_outlier_mito") > 0)
    assert y.height > 30 and y["qc_outlier"].mean() < 0.2


def test_qc_max_mito_replaces_the_mad_of_the_share_alone(fresh):
    sc = fresh("cutoff")
    bv.st.qc(sc, mito_prefix=None, key_added="rest", threshold=1)
    bv.st.qc(sc, key_added="mads", threshold=1)
    cut = float(sc.obs()["mads_mito"].quantile(0.9))
    bv.st.qc(sc, key_added="fixed", threshold=1, max_mito=cut)
    obs = sc.obs()
    assert obs["fixed"].equals(
        obs["rest"] | (obs["fixed_mito"] > cut), check_names=False
    )
    assert (obs["mads"] & ~obs["fixed"]).any()
    for wrong in ({"max_mito": 15}, {"max_mito": 0.1, "mito_prefix": None}):
        with pytest.raises(ValueError, match="from 0 to 1"):
            bv.st.qc(sc, overwrite=True, **wrong)


def test_qc_leaves_no_temporary_column(fresh, monkeypatch):
    sc = fresh("temporary")
    sc.add_obs(sc.obs().select("cell_idx", qc_outlier_mito_new=pl.lit(7)))
    before = sc.obs()
    real = standard.gene_set_proportions

    def fail_after_writing(*args, **kwargs):
        real(*args, **kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(standard, "gene_set_proportions", fail_after_writing)
    with pytest.raises(RuntimeError, match="stop"):
        bv.st.qc(sc)
    assert sc.obs().equals(before)
    monkeypatch.undo()
    bv.st.qc(sc)
    assert set(sc.obs_columns()) - set(before.columns) == {
        "qc_outlier",
        "qc_outlier_mito",
    }
    assert sc.obs().select(before.columns).equals(before)


def test_neighbours_wants_a_choice_after_harmony(fresh):
    sc = fresh("harmony")
    v = {"verbose": False}
    bv.st.hvg(sc, n_top_genes=40, **v)
    bv.st.pca(sc, n_comps=10, **v)
    bv.integrate.harmony(sc, "batch", **v)
    with pytest.raises(ValueError, match="use_rep='harmony' or use_rep='pca'"):
        bv.st.neighbours(sc)
    with pytest.raises(ValueError, match="No embedding 'x'"):
        bv.st.neighbours(sc, use_rep="x")
    bv.st.neighbours(sc, use_rep="harmony", **v)
    assert sc.cache.stamps["knn"].parents == (sc.cache.stamps["harmony"].id,)

    embed = pytest.importorskip("bixverse.embed", exc_type=ImportError)
    bv.st.umap(sc)
    ours = sc.cache.embeddings["umap"].copy()
    assert sc.cache.stamps["harmony"].id in sc.cache.stamps["umap"].parents
    embed.umap(sc, embd_to_use="harmony")
    np.testing.assert_array_equal(ours, sc.cache.embeddings["umap"])


def test_filter_cells_narrows_and_clears_the_hvgs(fresh):
    sc = fresh("filter")
    bv.st.hvg(sc, n_top_genes=40, verbose=False)
    bv.st.filter_cells(sc, pl.col("lib_size") > 0)
    assert sc.map.hvg is not None
    bv.st.filter_cells(sc, pl.col("batch") == "x")
    assert sc.map.hvg is None and sc.n_cells == 300
    bv.st.filter_cells(sc, pl.col("lib_size") > pl.col("lib_size").median())
    assert set(sc.obs(filtered=True)["batch"]) == {"x"} and sc.n_cells < 300
    with pytest.raises(TypeError, match="boolean"):
        bv.st.filter_cells(sc, pl.col("lib_size"))
    with pytest.raises(ValueError, match="NULL"):
        bv.st.filter_cells(sc, pl.lit(None, dtype=pl.Boolean).repeat_by(1).list.first())


def test_steps_out_of_order_raise(fresh):
    sc = fresh("order")
    for step, match in (
        (bv.st.pca, "highly variable"),
        (bv.st.neighbours, "No embedding 'pca'"),
        (bv.st.cluster, "No neighbour graph"),
    ):
        with pytest.raises(ValueError, match=match):
            step(sc)
    with pytest.raises(ValueError, match="No gene symbol starts with"):
        bv.st.qc(sc, mito_prefix="nope-")
    with pytest.raises(ValueError, match="No var column"):
        bv.st.qc(sc, gene_symbols="nope")


def test_load_picks_the_loader(fresh, tmp_path):
    bv.io.save_h5ad(fresh("src"), tmp_path / "x.h5ad")
    qc = MinQualityParams(min_unique_genes=1, min_lib_size=1, min_cells=1)
    sc = bv.st.load(tmp_path / "out", tmp_path / "x.h5ad", qc_params=qc, verbose=False)
    ref = bv.io.load_h5ad(tmp_path / "ref", tmp_path / "x.h5ad", qc=qc, verbose=False)
    assert sc.obs().equals(ref.obs()) and sc.var().equals(ref.var())
    with pytest.raises(FileExistsError):
        bv.st.load(tmp_path / "out", tmp_path / "x.h5ad")
    with pytest.raises(ValueError, match="is not an"):
        bv.st.load(tmp_path / "no", tmp_path / "x.csv")
    with pytest.raises(FileNotFoundError):
        bv.st.load(tmp_path / "no", tmp_path)


def test_load_reads_both_cell_ranger_formats(tmp_path):
    counts = csr_matrix(np.random.default_rng(0).poisson(3, (50, 30)))
    kinds = ["Gene Expression"] * 28 + ["Antibody Capture"] * 2
    ids, cells = [f"G{i}" for i in range(30)], [f"c{i}" for i in range(50)]
    folder = tmp_path / "cr"
    folder.mkdir()
    mmwrite(folder / "matrix.mtx", counts.T.tocoo())
    (folder / "barcodes.tsv").write_text("\n".join(cells) + "\n")
    (folder / "features.tsv").write_text(
        "".join(f"{i}\t{i}\t{k}\n" for i, k in zip(ids, kinds, strict=True))
    )
    for f in list(folder.iterdir()):
        f.with_name(f.name + ".gz").write_bytes(gzip.compress(f.read_bytes()))
        f.unlink()
    with h5py.File(tmp_path / "x.h5", "w") as f:
        g = f.create_group("matrix")
        g["data"], g["indices"] = counts.data.astype("i4"), counts.indices.astype("i8")
        g["indptr"], g["shape"] = counts.indptr.astype("i8"), np.array([30, 50], "i4")
        g["barcodes"] = np.array(cells, "S")
        for key, x in (("id", ids), ("name", ids), ("feature_type", kinds)):
            g[f"features/{key}"] = np.array(x, "S")
        g["features/genome"] = np.array(["x"] * 30, "S")

    v = {
        "qc_params": MinQualityParams(min_unique_genes=1, min_lib_size=1, min_cells=1),
        "verbose": False,
    }
    with pytest.warns(UserWarning, match="Leaving out 2 Antibody Capture features"):
        a = bv.st.load(tmp_path / "a", folder, **v)
    b = bv.st.load(tmp_path / "b", tmp_path / "x.h5", **v)
    assert a.gene_ids().tolist() == b.gene_ids().tolist() == ids[:28]
    assert a.obs().equals(b.obs().select(a.obs().columns))
    np.testing.assert_array_equal(
        bv.get_counts(a).scipy_csr().toarray(), counts[:, :28].toarray()
    )
    np.testing.assert_array_equal(b.obs()["lib_size"], counts[:, :28].sum(axis=1).A1)


def test_an_embedding_set_by_hand_runs_through(fresh):
    sc = fresh("own")
    own = np.random.default_rng(0).normal(size=(600, 5)).astype(np.float32)
    sc.cache.embeddings["scvi"] = own
    bv.st.neighbours(sc, use_rep="scvi", verbose=False)
    assert sc.cache.stamps["knn"].parents == (sc.cache.stamps["scvi"].id,)
    pytest.importorskip("bixverse.embed", exc_type=ImportError)
    bv.st.umap(sc)
    assert sc.cache_status()["stale"].sum() == 0

    sc.cache.embeddings["short"] = own[:10]
    with pytest.raises(ValueError, match="10 rows for 600 kept cells"):
        bv.st.neighbours(sc, use_rep="short")


def test_load_takes_a_folder_without_feature_types(tmp_path):
    counts = csr_matrix(np.random.default_rng(0).poisson(3, (50, 30)))
    folder = tmp_path / "v2"
    folder.mkdir()
    mmwrite(folder / "matrix.mtx", counts.T.tocoo())
    (folder / "barcodes.tsv").write_text("".join(f"c{i}\n" for i in range(50)))
    (folder / "genes.tsv").write_text("".join(f"G{i}\tS{i}\n" for i in range(30)))
    qc = MinQualityParams(min_unique_genes=1, min_lib_size=1, min_cells=1)
    sc = bv.st.load(tmp_path / "a", folder, qc_params=qc, verbose=False)
    assert sc.shape == (50, 30)


@pytest.mark.parametrize(
    ("name", "params"),
    [
        ("scrublet", bv.params.ScrubletParams),
        ("scdblfinder", bv.params.ScdblfinderParams),
    ],
)
def test_doublet_arguments_reach_the_caller(fresh, name, params):
    sc = fresh(f"args_{name}")
    step, explicit = getattr(bv.st, name), getattr(bv.doublets, name)
    v = {"verbose": False}
    step(sc, key_added="auto", **v)
    cut = float(sc.obs()["auto_score"].median())
    step(sc, manual_threshold=cut, expected_doublet_rate=0.2, key_added="cut", **v)
    res = explicit(
        sc,
        **{f"{name}_params": params(manual_threshold=cut, expected_doublet_rate=0.2)},
        **v,
    )
    np.testing.assert_array_equal(sc.obs()["cut"], res.predicted_doublets)
    assert sc.obs()["cut"].sum() > sc.obs()["auto"].sum()

    # an argument wins over the same field of the params
    both = params(manual_threshold=0.0, expected_doublet_rate=0.2)
    step(sc, manual_threshold=cut, key_added="won", **{f"{name}_params": both}, **v)
    assert sc.obs()["won"].equals(sc.obs()["cut"].alias("won"))
    with pytest.raises(ValueError, match="expected_doublet_rate"):
        step(sc, expected_doublet_rate=5, key_added="bad", **v)
    with pytest.raises(ValueError, match="from 0 to 1"):
        step(sc, manual_threshold=25, key_added="bad", **v)


def test_qc_and_scdblfinder_keep_what_is_there(fresh):
    sc = fresh("again")
    bv.st.qc(sc)
    bv.st.scdblfinder(sc, verbose=False)
    first = sc.obs()
    for step in (bv.st.qc, bv.st.scdblfinder):
        with pytest.raises(ValueError, match="overwrite=True"):
            step(sc)
    with pytest.raises(ValueError, match="obs already holds qc_outlier"):
        bv.st.qc(sc, key_added="QC_outlier", overwrite=True)
    assert sc.obs().equals(first)

    bv.st.filter_cells(sc, pl.col("batch") == "x")
    bv.st.qc(sc, overwrite=True, threshold=1)
    bv.st.scdblfinder(sc, overwrite=True, verbose=False)
    new = [c for c in first.columns if c.startswith(("qc_", "predicted_"))]
    out = pl.col("batch") == "y"
    assert sc.obs().filter(out)[new].equals(first.filter(out)[new])
    assert not sc.obs().filter(~out)[new].equals(first.filter(~out)[new])
    assert sc.obs()[new].null_count().sum_horizontal().item() == 0


def test_cluster_does_not_clear_other_cells(fresh):
    sc = fresh("labels")
    v = {"verbose": False}

    def upto_graph():
        bv.st.hvg(sc, n_top_genes=40, **v)
        bv.st.pca(sc, n_comps=10, **v)
        bv.st.neighbours(sc, **v)

    upto_graph()
    bv.st.cluster(sc)
    bv.st.cluster(sc, resolution=2)  # same cells: replaced
    before = sc.obs()["leiden"]
    bv.st.filter_cells(sc, pl.col("batch") == "x")
    upto_graph()
    with pytest.raises(ValueError, match="300 cells outside"):
        bv.st.cluster(sc)
    bv.st.cluster(sc, key_added="leiden_x")
    assert sc.obs()["leiden"].equals(before)


def test_n_neighbors(fresh):
    a, b = fresh("a"), fresh("b")
    v = {"verbose": False}
    for sc in (a, b):
        bv.st.hvg(sc, n_top_genes=40, **v)
        bv.st.pca(sc, n_comps=10, **v)
    bv.st.neighbours(a, n_neighbors=7, **v)
    bv.graph.find_neighbours(b, neighbours_params=NeighboursParams(k=7), **v)
    np.testing.assert_array_equal(a.cache.knn.indices, b.cache.knn.indices)
    assert a.cache.knn.indices.shape[1] == 7
    bv.st.neighbours(a, n_neighbors=7, neighbours_params=NeighboursParams(k=7), **v)
    with pytest.raises(ValueError, match=r"n_neighbors=7 but .* k=15"):
        bv.st.neighbours(a, n_neighbors=7, neighbours_params=NeighboursParams())
