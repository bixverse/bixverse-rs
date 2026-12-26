"""DGE, markers, pseudobulk, NEBULA, Milo and MELD: designs,
result records, getters and input checks.
"""

import numpy as np
import polars as pl
import pytest
from scipy.sparse import csr_matrix

import bixverse as bv
from bixverse import _bixverse, de, graph, pp
from bixverse._core.annotate import _label_codes
from bixverse._core.de import _model_matrix
from bixverse._core.metacells_metrics import _split_rows
from bixverse.params import (
    EdgerQlParams,
    MinQualityParams,
    NebulaParams,
    SyntheticDataParams,
)

QC = MinQualityParams(min_unique_genes=1, min_lib_size=1, min_cells=1)
TRT = ("sample_4", "sample_5", "sample_6")


@pytest.fixture(scope="module")
def data():
    """A small synthetic experiment with six samples and a condition."""
    data = bv.io.generate_single_cell_test_data(
        SyntheticDataParams(n_cells=600, n_genes=80, n_samples=6, sample_bias="even"),
        seed=5,
    )
    trt = pl.col("sample_id").is_in(TRT)
    # population "b" holds every tenth cell in control, every third in treated
    row = pl.int_range(pl.len())
    obs = data.obs.with_columns(
        condition=pl.when(trt).then(pl.lit("trt")).otherwise(pl.lit("ctr")),
        pop=pl.when(pl.when(trt).then(row % 3 == 0).otherwise(row % 10 == 0))
        .then(pl.lit("b"))
        .otherwise(pl.lit("a")),
    )
    return data, obs


@pytest.fixture(scope="module")
def sc(data, tmp_path_factory):
    """The experiment with a PCA and the kNN on it. Nothing here writes to it."""
    data, obs = data
    sc = bv.io.load_csr(
        tmp_path_factory.mktemp("de") / "sc", data.counts, obs, data.var, qc=QC
    )
    pp.find_hvg(sc, hvg_no=50)
    pp.calculate_pca(sc, no_pcs=10)
    graph.find_neighbours(sc)
    return sc


@pytest.fixture(scope="module")
def bare(data, tmp_path_factory):
    """The experiment without a kNN."""
    data, obs = data
    return bv.io.load_csr(
        tmp_path_factory.mktemp("de") / "bare", data.counts, obs, data.var, qc=QC
    )


##########
# Design #
##########


def test_model_matrix_codes_like_r():
    frame = pl.DataFrame(
        {
            "grp": ["b", "a", "c", "a"],
            "age": [1, 2, 3, 4],
            "flag": [True, False, True, True],
        }
    )
    mm, names = _model_matrix(frame, "~ grp + age + flag")
    assert names == ["(Intercept)", "grpb", "grpc", "age", "flagTRUE"]
    np.testing.assert_array_equal(
        mm,
        [[1, 1, 0, 1, 1], [1, 0, 0, 2, 0], [1, 0, 1, 3, 1], [1, 0, 0, 4, 1]],
    )


@pytest.mark.parametrize("bad", [None, np.nan, np.inf])
def test_model_matrix_rejects_non_finite_numbers(bad):
    frame = pl.DataFrame({"x": [1.0, bad, 3.0]}, schema={"x": pl.Float64})
    with pytest.raises(ValueError, match="'x' holds missing or non-finite"):
        _model_matrix(frame, "~ x")


@pytest.mark.parametrize("formula", ["grp", "y ~ grp", "~ grp:age", "~ log(age)", "~"])
def test_model_matrix_rejects_unsupported(formula):
    frame = pl.DataFrame({"grp": ["a", "b"], "age": [1.0, 2.0]})
    with pytest.raises(ValueError, match=r"formula|main effects"):
        _model_matrix(frame, formula)


###########
# Markers #
###########


def test_find_markers_ranks_planted_markers(sc):
    obs = sc.obs(cols=["cell_id", "cell_grp"], filtered=True)
    ids = {
        g: obs.filter(pl.col("cell_grp") == g)["cell_id"].to_list()
        for g in ("cell_type_1", "cell_type_2")
    }
    res = de.find_markers(
        sc, ids["cell_type_1"], ids["cell_type_2"], alternative="greater"
    )
    assert res.columns == [
        "gene_id",
        "lfc",
        "prop1",
        "prop2",
        "mean1",
        "mean2",
        "z_scores",
        "p_values",
        "fdr",
    ]
    top = res.sort("z_scores", descending=True)["gene_id"].head(10).to_list()
    assert set(top) == set(sc.gene_ids()[:10])


def test_lr_test_dispatch(sc):
    obs = sc.obs(filtered=True)
    g1 = obs.filter(pl.col("cell_grp") == "cell_type_1")["cell_idx"].to_numpy()
    g2 = obs.filter(pl.col("cell_grp") == "cell_type_2")["cell_idx"].to_numpy()
    wil = de.find_markers(sc, g1, g2, verbose=False)
    assert wil.equals(de.find_markers(sc, g1, g2, method="wilcox", verbose=False))
    lr = de.find_markers(sc, g1, g2, method="lr", verbose=False)
    assert lr.columns == wil.columns
    assert not np.allclose(lr["p_values"].to_numpy(), wil["p_values"].to_numpy())

    arms = de.find_all_markers(sc, "cell_grp", method="lr", verbose=False)
    assert arms.columns == de.find_all_markers(sc, "cell_grp", verbose=False).columns
    res = de.find_specific_markers(sc, "cell_grp", method="lr", verbose=False)
    assert res is not None and res.params["method"] == "lr"
    ref = de.find_specific_markers(sc, "cell_grp", verbose=False)
    assert ref is not None and ref.params["method"] == "wilcox"
    # the AUROCs are the Wilcoxon ones either way, the p-values are not
    assert res.summary["min_auroc"].equals(ref.summary["min_auroc"])
    assert not res.summary["simes_p"].equals(ref.summary["simes_p"])


def test_find_all_markers_one_block_per_group(sc):
    res = de.find_all_markers(sc, "cell_grp")
    assert res.columns[:2] == ["grp", "gene_id"]
    groups = sc.obs(cols=["cell_grp"], filtered=True)["cell_grp"].unique(
        maintain_order=True
    )
    assert res["grp"].unique(maintain_order=True).to_list() == groups.to_list()


def test_find_specific_markers_record(sc):
    res = de.find_specific_markers(sc, "cell_grp", reference_group="cell_type_3")
    assert res is not None
    assert de.get_marker_summary(res)["ref_grp"].unique().to_list() == ["cell_type_3"]
    comp = de.get_marker_comparisons(res)
    assert set(comp["rival_grp"].unique()) == {"cell_type_1", "cell_type_2"}
    assert comp.height == 2 * de.get_marker_summary(res).height
    assert repr(res).startswith("ScSpecificMarkers(") and "n_references=1" in repr(res)


def test_find_specific_markers_checks(sc):
    with pytest.raises(ValueError, match="not one of"):
        de.find_specific_markers(sc, "cell_grp", reference_group="nope")
    with pytest.raises(ValueError, match="Not found"):
        de.find_specific_markers(sc, "nope")


##############
# Pseudobulk #
##############


def _cell_list(sc: bv.SingleCells) -> dict[str, list[str]]:
    obs = sc.obs(cols=["cell_id", "sample_id"], filtered=True)
    return {
        s: obs.filter(pl.col("sample_id") == s)["cell_id"].to_list()
        for s in sorted(obs["sample_id"].unique())
    }


def test_pseudobulk_dense_and_sparse_agree(sc):
    cell_list = _cell_list(sc)
    dense = de.get_pseudobulked(sc, cell_list)
    sparse = de.get_pseudobulked(sc, cell_list, return_format="sparse")
    assert isinstance(dense.counts, np.ndarray) and isinstance(
        sparse.counts, bv.CsrMatrix
    )
    assert dense.counts.shape == (6, sc.n_genes)
    np.testing.assert_array_equal(sparse.counts.scipy_csr().toarray(), dense.counts)
    counts = bv.get_counts(sc, cells=sc.cell_indices(cell_list["sample_1"]))
    np.testing.assert_array_equal(
        dense.counts[0], np.asarray(counts.scipy_csr().sum(axis=0)).ravel()
    )


def test_pseudobulk_dge_table(sc):
    cell_list = _cell_list(sc)
    design = pl.DataFrame(
        {"(Intercept)": [1.0] * 6, "trt": [float(s in TRT) for s in cell_list]}
    )
    res = de.pseudobulk_dge(sc, cell_list, design, coef="trt")
    assert res.columns == [
        "feature_id",
        "log_fc",
        "log_cpm",
        "f_stat",
        "p_value",
        "fdr",
    ]
    assert res.height <= sc.n_genes
    assert res["fdr"].is_between(0, 1).all()


def test_run_edger_ql_checks():
    counts = np.full((5, 4), 10.0)
    design = np.column_stack([np.ones(4), [0, 0, 1, 1]])
    ids = [f"g{i}" for i in range(5)]
    with pytest.raises(ValueError, match="two columns"):
        de.run_edger_ql(counts, design[:, :1], ids)
    with pytest.raises(ValueError, match="rows against"):
        de.run_edger_ql(counts, design[:3], ids)
    with pytest.raises(ValueError, match="negative"):
        de.run_edger_ql(-counts, design, ids)
    with pytest.raises(ValueError, match="not both"):
        de.run_edger_ql(counts, design, ids, coef=1, contrast=[0, 1])
    with pytest.raises(ValueError, match="not a design column"):
        de.run_edger_ql(counts, design, ids, coef="trt")
    with pytest.raises(ValueError, match="rows against 2 design"):
        de.run_edger_ql(counts, design, ids, contrast=[0, 1, 0])


def test_edger_ql_lfc_threshold_only_raises_p_values(sc):
    cell_list = _cell_list(sc)
    design = pl.DataFrame(
        {"(Intercept)": [1.0] * 6, "trt": [float(s in TRT) for s in cell_list]}
    )
    point = de.pseudobulk_dge(sc, cell_list, design, coef="trt")
    treat = de.pseudobulk_dge(
        sc,
        cell_list,
        design,
        coef="trt",
        edger_params=EdgerQlParams(lfc=1.0, upshot=False),
    )
    np.testing.assert_allclose(treat["log_fc"], point["log_fc"])
    assert (treat["p_value"] >= point["p_value"] * (1 - 1e-9)).all()
    with pytest.raises(ValueError, match="lfc"):
        EdgerQlParams(lfc=-1.0)


def test_pseudobulk_dge_checks_design_rows(sc):
    with pytest.raises(ValueError, match="pseudo-bulk"):
        de.pseudobulk_dge(sc, _cell_list(sc), np.ones((3, 2)))


##########
# NEBULA #
##########


def test_nebula_record(sc):
    res = de.nebula(sc, "sample_id", "~ condition", genes_to_use=list(range(10)))
    assert res.params["tested"] == "conditiontrt"
    assert res.coefficients.columns == ["gene_id", "(Intercept)", "conditiontrt"]
    assert res.results["gene_id"].to_list() == res.coefficients["gene_id"].to_list()
    assert "cell_overdispersion_shrunk" in res.results.columns
    assert de.get_params(res)["n_subjects"] == 6
    assert "method='ln'" in repr(res) and "subject_col='sample_id'" in repr(res)
    plain = de.nebula(
        sc,
        "sample_id",
        "~ condition",
        coef=0,
        genes_to_use=list(range(10)),
        nebula_params=NebulaParams(shrink_dispersion=False),
    )
    assert plain.params["tested"] == "(Intercept)"
    assert "cell_overdispersion_shrunk" not in plain.results.columns


def test_nebula_checks(sc):
    with pytest.raises(ValueError, match="not both"):
        de.nebula(sc, "sample_id", "~ condition", coef=1, contrast=[0, 1])
    with pytest.raises(ValueError, match="Not found"):
        de.nebula(sc, "sample_id", "~ nope")
    with pytest.raises(ValueError, match="offset"):
        de.nebula(sc, "sample_id", "~ condition", offset=[1.0, 2.0])
    with pytest.raises(ValueError, match="finite weights"):
        de.nebula(sc, "sample_id", "~ condition", contrast=[1.0])
    with pytest.raises(ValueError, match="could be matched"):
        de.nebula(sc, "sample_id", "~ condition", cells_to_use=["nope"])


def test_nan_counts_as_missing(data, tmp_path):
    data, obs = data
    x = np.linspace(0, 1, obs.height)
    x[:5] = np.nan
    donor = obs["sample_id"].rank("dense").cast(pl.Float64).to_numpy().copy()
    donor[5:10] = np.nan
    obs = obs.with_columns(x=pl.Series(x), donor=pl.Series(donor))
    sc = bv.io.load_csr(tmp_path / "nan", data.counts, obs, data.var, qc=QC)

    with pytest.warns(UserWarning, match="Dropping 10 cell"):
        res = de.nebula(sc, "donor", "~ condition + x", genes_to_use=list(range(10)))
    assert res.params["n_cells"] == obs.height - 10
    assert res.params["n_subjects"] == 6
    assert np.isfinite(res.results["log_fc"].to_numpy()).all()

    markers = de.find_all_markers(sc, "donor")
    assert np.isfinite(markers["grp"].to_numpy()).all()
    with pytest.raises(ValueError, match="missing values"):
        de.test_proportions(sc, "donor", "pop", "~ condition")
    pp.find_hvg(sc, hvg_no=50)
    pp.calculate_pca(sc, no_pcs=10)
    graph.find_neighbours(sc)
    with pytest.raises(ValueError, match="missing value"):
        de.get_milor_abundances(sc, "donor")


########
# Milo #
########


@pytest.fixture(scope="module")
def milo(sc):
    milo = de.get_milor_abundances(
        sc,
        "sample_id",
        milor_params=de.MiloRParams(k_refine=10, index_type="exhaustive"),
    )
    assert milo is not None
    return milo


def test_milo_record(sc, milo):
    n_nhoods = milo.sample_counts.shape[0]
    assert milo.nhoods.shape == (sc.n_cells, n_nhoods)
    assert milo.samples == tuple(f"sample_{i}" for i in range(1, 7))
    # each neighbourhood counts every member once, in its sample
    per_nhood = np.bincount(milo.nhoods.indices, minlength=n_nhoods)
    np.testing.assert_array_equal(milo.sample_counts.sum(axis=1), per_nhood)
    index_cells = de.get_index_cells(milo)
    assert len(index_cells) == n_nhoods and (np.diff(index_cells) > 0).all()
    assert de.get_params(milo)["used_emb"] == "pca"


def test_milo_test_and_annotate(sc, milo):
    with pytest.warns(UserWarning, match="test_nhoods"):
        assert de.add_nhoods_info(milo, ["x"] * sc.n_cells) is milo
    with pytest.warns(UserWarning, match="No differential"):
        assert de.get_differential_abundance_res(milo) is None
    design_df = pl.DataFrame(
        {
            "sample_id": list(reversed(milo.samples)),
            "condition": ["trt"] * 3 + ["ctr"] * 3,
        }
    )
    with pytest.warns(UserWarning, match="Reordering"):
        tested = de.test_nhoods(milo, "~ condition", design_df)
    info = de.get_differential_abundance_res(tested)
    assert info is not None
    assert info.columns == [
        "Nhood",
        "logFC",
        "logCPM",
        "F",
        "PValue",
        "FDR",
        "SpatialFDR",
    ]
    assert info["Nhood"].to_list() == list(range(milo.sample_counts.shape[0]))
    labels = sc.obs(cols=["cell_grp"], filtered=True)["cell_grp"]
    annotated = de.add_nhoods_info(tested, labels).nhoods_info
    assert annotated is not None
    assert annotated["majority_prop"].is_between(0, 1).all()
    with pytest.raises(ValueError, match="Length of cell_info"):
        de.add_nhoods_info(tested, ["x"])
    with pytest.raises(ValueError, match="don't match"):
        de.test_nhoods(milo, "~ condition", design_df.head(3))


def test_milo_and_meld_need_a_knn(bare):
    bare.cache.pca_factors = np.zeros((bare.n_cells, 5), dtype=np.float32)
    with pytest.warns(UserWarning, match="No kNN"):
        assert de.get_milor_abundances(bare, "sample_id") is None
    with pytest.warns(UserWarning, match="No kNN"):
        assert de.meld(bare, "sample_id") is None


def test_milor_params_checks():
    with pytest.raises(ValueError, match="prop"):
        de.MiloRParams(prop=1.0)
    with pytest.raises(ValueError, match="index_type"):
        _bixverse.milor_nhoods(
            np.zeros((3, 2), dtype=np.float32),
            np.zeros((3, 1), dtype=np.uint32),
            np.zeros(3, dtype=np.uint32),
            1,
            {"index_type": "ivf"},
        )


########
# MELD #
########


def test_meld_rows_are_likelihoods(sc):
    res = de.meld(sc, "condition")
    assert res is not None
    assert res.norm_scores.columns == ["cell_id", "ctr", "trt"]
    sums = res.norm_scores.drop("cell_id").sum_horizontal().to_numpy()
    np.testing.assert_allclose(sums, 1.0, rtol=1e-5)
    assert res.raw_scores.height == sc.n_cells


########################
# Independent oracles #
########################


def test_find_markers_lr_matches_scipy_mle(sc):
    # the likelihood ratio from maximising both binomial likelihoods with
    # scipy, `group ~ x + lib_size` against `group ~ lib_size`
    from scipy import optimize, special, stats

    obs = sc.obs(filtered=True)
    g1 = obs.filter(pl.col("cell_grp") == "cell_type_1")
    g2 = obs.filter(pl.col("cell_grp") == "cell_type_2")
    cells = np.concatenate([g1["cell_idx"].to_numpy(), g2["cell_idx"].to_numpy()])
    res = de.find_markers(
        sc, cells[: g1.height], cells[g1.height :], method="lr", verbose=False
    )

    genes = res["gene_id"].head(12).to_list()
    x = bv.get_counts(sc, cells=cells, genes=genes, layer="norm").scipy_csr().toarray()
    lib = np.concatenate([g1["lib_size"].to_numpy(), g2["lib_size"].to_numpy()])
    lib = (lib - lib.mean()) / lib.std()
    y = np.r_[np.ones(g1.height), np.zeros(g2.height)]

    def deviance(design: np.ndarray) -> float:
        def nll(b: np.ndarray) -> tuple[float, np.ndarray]:
            eta = design @ b
            return (
                float(np.sum(np.logaddexp(0, eta) - y * eta)),
                design.T @ (special.expit(eta) - y),
            )

        fit = optimize.minimize(
            nll,
            np.zeros(design.shape[1]),
            jac=True,
            method="BFGS",
            options={"gtol": 1e-10},
        )
        return 2 * fit.fun

    ones = np.ones_like(lib)
    null = deviance(np.column_stack([ones, lib]))
    stat = np.array(
        [
            null
            - deviance(
                np.column_stack([ones, (x[:, j] - x[:, j].mean()) / x[:, j].std(), lib])
            )
            for j in range(len(genes))
        ]
    )
    np.testing.assert_allclose(
        res["z_scores"].head(len(genes)).to_numpy() ** 2, stat, rtol=1e-6, atol=1e-8
    )
    np.testing.assert_allclose(
        res["p_values"].head(len(genes)).to_numpy(), stats.chi2.sf(stat, 1), rtol=1e-5
    )


def test_find_markers_matches_scipy(sc):
    # tie-corrected normal approximation, no continuity correction (as scran),
    # on the norm layer the test reads; BH over the tested genes
    from scipy import stats

    obs = sc.obs(filtered=True)
    g1 = obs.filter(pl.col("cell_grp") == "cell_type_1")["cell_idx"].to_numpy()
    g2 = obs.filter(pl.col("cell_grp") == "cell_type_2")["cell_idx"].to_numpy()
    res = de.find_markers(sc, g1, g2, verbose=False)

    genes = res["gene_id"].to_list()
    x1 = bv.get_counts(sc, cells=g1, genes=genes, layer="norm").scipy_csr().toarray()
    x2 = bv.get_counts(sc, cells=g2, genes=genes, layer="norm").scipy_csr().toarray()
    n1, n2 = len(g1), len(g2)
    p_want, z_want = [], []
    for j in range(len(genes)):
        u = stats.mannwhitneyu(
            x1[:, j], x2[:, j], use_continuity=False, method="asymptotic"
        )
        p_want.append(u.pvalue)
        ranks = stats.rankdata(np.concatenate([x1[:, j], x2[:, j]]))
        _, t = np.unique(ranks, return_counts=True)
        n = n1 + n2
        var = n1 * n2 / 12 * ((n + 1) - (t**3 - t).sum() / (n * (n - 1)))
        z_want.append((u.statistic - n1 * n2 / 2) / np.sqrt(var))

    z_want = np.asarray(z_want)
    np.testing.assert_allclose(res["z_scores"].to_numpy(), z_want, rtol=1e-6, atol=1e-9)
    # scipy's own p rounds the deep tail to 0, so take the normal tail of the
    # same z; bixverse holds 1e-10 relative above 1e-10 and ~1e-4 below
    p_ref = 2 * stats.norm.sf(np.abs(z_want))
    p = res["p_values"].to_numpy()
    big = p_ref > 1e-10
    np.testing.assert_allclose(p[big], np.asarray(p_want)[big], rtol=1e-6)
    np.testing.assert_allclose(p, p_ref, rtol=1e-3)
    np.testing.assert_allclose(
        res["fdr"].to_numpy(), stats.false_discovery_control(p_ref), rtol=1e-3
    )
    np.testing.assert_allclose(
        res["prop1"].to_numpy(), (x1 > 0).mean(axis=0), rtol=1e-6
    )
    np.testing.assert_allclose(
        res["prop2"].to_numpy(), (x2 > 0).mean(axis=0), rtol=1e-6
    )
    np.testing.assert_allclose(res["mean1"].to_numpy(), x1.mean(axis=0), rtol=1e-6)
    np.testing.assert_allclose(res["mean2"].to_numpy(), x2.mean(axis=0), rtol=1e-6)


def test_tie_correct_false_drops_the_tie_term(sc):
    # scanpy's default: the plain variance of U, ties or not
    from scipy import stats

    obs = sc.obs(filtered=True)
    levels = sorted(obs["cell_grp"].unique().to_list())
    cells = {
        g: obs.filter(pl.col("cell_grp") == g)["cell_idx"].to_numpy() for g in levels
    }

    def z_want(g1: np.ndarray, g2: np.ndarray, genes: list[str]) -> np.ndarray:
        x1, x2 = (
            bv.get_counts(sc, cells=g, genes=genes, layer="norm").scipy_csr().toarray()
            for g in (g1, g2)
        )
        n1, n2 = len(g1), len(g2)
        u = stats.mannwhitneyu(x1, x2, method="asymptotic").statistic
        return (u - n1 * n2 / 2) / np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)

    a, b = levels[:2]
    pair = de.find_markers(sc, cells[a], cells[b], tie_correct=False, verbose=False)
    want = z_want(cells[a], cells[b], pair["gene_id"].to_list())
    z = pair["z_scores"].to_numpy()
    np.testing.assert_allclose(z, want, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(
        pair["p_values"].to_numpy(), 2 * stats.norm.sf(np.abs(want)), rtol=1e-5
    )
    corrected = de.find_markers(sc, cells[a], cells[b], verbose=False)
    assert (np.abs(z) < np.abs(corrected["z_scores"].to_numpy())).any()

    rest = de.find_all_markers(sc, "cell_grp", tie_correct=False, verbose=False)
    arm = rest.filter(pl.col("grp") == a)
    others = np.concatenate([cells[g] for g in levels[1:]])
    np.testing.assert_allclose(
        arm["z_scores"].to_numpy(),
        z_want(cells[a], others, arm["gene_id"].to_list()),
        rtol=1e-6,
        atol=1e-9,
    )

    res = de.find_specific_markers(sc, "cell_grp", tie_correct=False, verbose=False)
    assert res is not None
    rival = de.get_marker_comparisons(res).filter(
        (pl.col("ref_grp") == a) & (pl.col("rival_grp") == b)
    )
    np.testing.assert_allclose(
        rival["z_scores"].to_numpy(),
        z_want(cells[a], cells[b], rival["gene_id"].to_list()),
        rtol=1e-6,
        atol=1e-9,
    )


def test_tie_correct_false_refuses_lr(sc):
    with pytest.raises(ValueError, match="tie_correct"):
        de.find_all_markers(sc, "cell_grp", method="lr", tie_correct=False)


###############
# Proportions #
###############


def test_test_proportions_finds_the_planted_shift(sc):
    res = de.test_proportions(sc, "sample_id", "pop", "~ condition")
    assert res.columns == ["group", "log_or", "prop", "f_stat", "p_value", "fdr"]
    assert res["group"].to_list() == ["a", "b"]
    obs = sc.obs(cols=["pop"], filtered=True)
    np.testing.assert_allclose(res["prop"][1], (obs["pop"] == "b").mean())
    b = res.row(1, named=True)
    assert b["log_or"] > 0 and b["fdr"] < 0.05


def test_test_proportions_design_df_and_threshold(sc):
    design_df = pl.DataFrame(
        {
            "sample_id": [f"sample_{i}" for i in range(6, 0, -1)],
            "condition": ["trt"] * 3 + ["ctr"] * 3,
            "total": [1000.0] * 6,
        }
    )
    point = de.test_proportions(sc, "sample_id", "pop", "~ condition", design_df)
    # same samples, same design: the row order of design_df does not matter
    from_obs = de.test_proportions(sc, "sample_id", "pop", "~ condition")
    np.testing.assert_allclose(point["p_value"], from_obs["p_value"])
    treat = de.test_proportions(
        sc, "sample_id", "pop", "~ condition", design_df, lor=1.0, upshot=False
    )
    assert (treat["p_value"] >= point["p_value"] * (1 - 1e-9)).all()
    denom = de.test_proportions(
        sc, "sample_id", "pop", "~ condition", design_df, denominator_col="total"
    )
    assert (denom["prop"] < point["prop"]).all()
    with pytest.raises(ValueError, match="below"):
        de.test_proportions(
            sc,
            "sample_id",
            "pop",
            "~ condition",
            design_df.with_columns(total=pl.lit(1.0)),
            denominator_col="total",
        )
    with pytest.raises(ValueError, match="vary within a sample"):
        de.test_proportions(sc, "sample_id", "pop", "~ cell_grp")


##########
# MiloDE #
##########


@pytest.fixture(scope="module")
def milo2(sc):
    milo = de.get_milor_abundances(
        sc,
        "sample_id",
        milor_params=de.MiloRParams(k_refine=10, index_type="exhaustive"),
        order="second",
    )
    assert milo is not None
    return milo


def _members(x) -> list[set[int]]:
    """The cells of each neighbourhood."""
    rows = np.repeat(np.arange(x.nhoods.shape[0]), np.diff(x.nhoods.indptr))
    out: list[set[int]] = [set() for _ in range(x.nhoods.shape[1])]
    for cell, hood in zip(rows, x.nhoods.indices, strict=True):
        out[hood].add(int(cell))
    return out


def test_second_order_nhoods_contain_the_first(milo, milo2):
    np.testing.assert_array_equal(de.get_index_cells(milo), de.get_index_cells(milo2))
    np.testing.assert_array_equal(milo.spatial_dist, milo2.spatial_dist)
    first, second = _members(milo), _members(milo2)
    assert all(a <= b for a, b in zip(first, second, strict=True))
    assert sum(map(len, second)) > sum(map(len, first))
    assert de.get_params(milo2)["order"] == "second"


def test_filter_nhoods_covers_every_member(milo2):
    keep = de.filter_nhoods(milo2)
    assert (np.diff(keep) > 0).all() and len(keep) < milo2.nhoods.shape[1]
    members = _members(milo2)
    assert set().union(*(members[k] for k in keep)) == set().union(*members)


def _design_df(x) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "sample_id": list(x.samples),
            "condition": ["trt" if s in TRT else "ctr" for s in x.samples],
        }
    )


def test_de_nhoods_record(sc, milo2):
    keep = de.filter_nhoods(milo2)
    res = de.de_nhoods(
        sc, milo2, "~ condition", _design_df(milo2), nhoods=keep, min_count=0.0
    )
    assert isinstance(res, de.MiloDe)
    assert res.nhoods["Nhood"].to_list() == keep.tolist()
    assert res.results.columns == [
        "Nhood",
        "gene_id",
        "logFC",
        "F",
        "PValue",
        "FDR",
        "SpatialFDR",
    ]
    tested = res.nhoods.filter(pl.col("status") == "tested")["Nhood"]
    assert tested.len() > 0
    assert set(res.results["Nhood"].unique()) <= set(tested)
    assert res.results.select(
        pl.col("PValue", "FDR", "SpatialFDR").is_between(0, 1).all()
    ).row(0) == (True, True, True)
    # a sample stays in a fit with at least 3 of its cells in the neighbourhood
    codes = np.asarray(de.get_params(milo2)["sample_codes"])
    members = _members(milo2)
    expected = [
        int((np.bincount(codes[list(members[k])], minlength=6) >= 3).sum())
        for k in keep
    ]
    assert res.nhoods["n_samples"].to_list() == expected


def test_de_nhoods_on_a_cell_subset(data, tmp_path_factory):
    data, obs = data
    sub = bv.io.load_csr(
        tmp_path_factory.mktemp("de") / "sub", data.counts, obs, data.var, qc=QC
    )
    sub.set_cells_to_keep(np.arange(50, sub.dims[0]))
    pp.find_hvg(sub, hvg_no=50)
    pp.calculate_pca(sub, no_pcs=10)
    graph.find_neighbours(sub)
    milo = de.get_milor_abundances(
        sub,
        "sample_id",
        milor_params=de.MiloRParams(k_refine=10, index_type="exhaustive"),
        order="second",
    )
    assert milo is not None
    np.testing.assert_array_equal(de.get_params(milo)["cell_idx"], sub.cells_to_keep)
    res = de.de_nhoods(sub, milo, "~ condition", _design_df(milo), min_count=0.0)
    codes = np.asarray(de.get_params(milo)["sample_codes"])
    expected = [
        int((np.bincount(codes[list(m)], minlength=6) >= 3).sum())
        for m in _members(milo)
    ]
    assert res.nhoods["n_samples"].to_list() == expected


def test_group_nhoods_and_group_tests(sc, milo):
    with pytest.raises(ValueError, match="test_nhoods"):
        de.group_nhoods(milo)
    tested = de.test_nhoods(milo, "~ condition", _design_df(milo))
    with pytest.raises(ValueError, match="group_nhoods"):
        de.find_nhood_group_markers(sc, tested, 0)
    # every tested neighbourhood is eligible below an FDR cut-off of one
    grouped = de.group_nhoods(tested, da_fdr=1.0)
    info = grouped.nhoods_info
    assert info is not None and "NhoodGroup" in info.columns
    groups = info["NhoodGroup"].drop_nulls()
    assert groups.len() > 0 and groups.min() == 0
    again = de.group_nhoods(tested, da_fdr=1.0).nhoods_info
    assert again is not None and again["NhoodGroup"].equals(info["NhoodGroup"])
    big = info.group_by("NhoodGroup").len().drop_nulls().sort("len").row(-1)[0]
    markers = de.find_nhood_group_markers(sc, grouped, big)
    assert markers.columns == [
        "gene_id",
        "log_fc",
        "log_cpm",
        "f_stat",
        "p_value",
        "fdr",
    ]
    assert markers.height > 0
    dge = de.test_nhood_group_dge(
        sc, grouped, big, "~ condition", _design_df(milo), coef="conditiontrt"
    )
    assert dge.height > 0 and dge["fdr"].is_between(0, 1).all()
    with pytest.raises(bv.BixverseError, match="group"):
        de.find_nhood_group_markers(sc, grouped, 10_000)
    # a new test invalidates the grouping
    retested = de.test_nhoods(grouped, "~ condition", _design_df(milo))
    assert "nhood_groups" not in retested.params
    with pytest.raises(ValueError, match="group_nhoods"):
        de.find_nhood_group_markers(sc, retested, big)


def test_find_markers_rejects_an_empty_group(sc):
    ids = sc.obs(cols=["cell_id"], filtered=True)["cell_id"].to_list()
    for a, b in (([], ids), (ids, [])):
        with pytest.raises(ValueError, match="no cells"):
            de.find_markers(sc, a, b)


def test_specific_markers_of_peaks_print():
    summary = pl.DataFrame({"ref_grp": ["a"], "feature_id": ["peak_1"]})
    params = {"column_of_interest": "c", "alternative": "greater", "min_prop": 0.05}
    res = de.ScSpecificMarkers(summary=summary, per_comparison=summary, params=params)
    assert "n_genes=1" in repr(res)


@pytest.mark.parametrize("other", ["batch2", "gene_id"])
def test_model_matrix_rejects_clashing_names(other):
    frame = pl.DataFrame({"batch": ["1", "2", "1"], other: [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="share a name"):
        _model_matrix(frame, f"~ batch + {other}")


def test_infinite_contrast_weights_are_refused(sc):
    counts = np.arange(1, 41, dtype=np.float64).reshape(10, 4)
    design = np.column_stack([np.ones(4), [0, 0, 1, 1]])
    ids = [f"g{i}" for i in range(10)]
    with pytest.raises(ValueError, match="finite"):
        de.run_edger_ql(counts, design, ids, contrast=[0.0, np.inf])
    with pytest.raises(ValueError, match="finite"):
        de.nebula(sc, "sample_id", "~ condition", contrast=[0.0, np.inf])


def test_marker_tables_survive_groups_without_genes(tmp_path):
    x = (np.random.default_rng(0).random((90, 20)) < 0.2).astype(np.float32)
    x[:30, :2] = 1
    obs = pl.DataFrame(
        {
            "cell_id": [f"c{i}" for i in range(90)],
            "grp": ["a"] * 30 + ["b"] * 30 + ["c"] * 30,
        }
    )
    var = pl.DataFrame({"gene_id": [f"g{i}" for i in range(20)]})
    sc = bv.io.load_csr(tmp_path / "toy", csr_matrix(x), obs, var, qc=QC)
    markers = de.find_all_markers(sc, "grp", min_prop=0.9)
    assert markers["grp"].unique().to_list() == ["a"]
    ids = obs["cell_id"].to_list()
    empty = de.find_markers(sc, ids[30:60], ids[60:], min_prop=0.99)
    assert empty.height == 0 and empty.schema["gene_id"] == pl.String


def test_de_nhoods_on_no_neighbourhoods_prints(sc, milo2):
    res = de.de_nhoods(sc, milo2, "~ condition", _design_df(milo2), nhoods=[])
    assert res.results.schema["gene_id"] == pl.String
    assert repr(res)


def test_nan_parameter_is_refused():
    with pytest.raises(ValueError, match="beta"):
        bv.params.MeldParams(beta=np.nan)


def test_nan_stays_an_unlabelled_cell():
    values = pl.Series([1.0, np.nan, 2.0])
    codes, levels = _label_codes(values, "x")
    assert codes.tolist() == [0, 2, 1] and levels == ["1", "2", None]
    levels, groups = _split_rows([1.0, np.nan, 1.0], 3)
    assert levels == ["1"] and groups[0].tolist() == [0, 2]
