"""HALS NMF: shapes, getters, guards and the meta cell twins on
synthetic data.
"""

from dataclasses import replace

import numpy as np
import polars as pl
import pytest

import bixverse as bv
from bixverse import metacells, pp
from bixverse import nmf as bvnmf
from bixverse.params import (
    BtMetacellsParams,
    MinQualityParams,
    NeighboursParams,
    NmfConsensusParams,
    NmfHalsParams,
    SyntheticDataParams,
)

QC = MinQualityParams(min_unique_genes=1, min_lib_size=1, min_cells=1)
HALS = NmfHalsParams(max_iter=60)


@pytest.fixture(scope="module")
def sc(tmp_path_factory):
    """A small synthetic experiment with HVGs, PCA and a kNN."""
    data = bv.io.generate_single_cell_test_data(
        SyntheticDataParams(n_cells=300, n_genes=60), seed=5
    )
    sc = bv.io.load_csr(
        tmp_path_factory.mktemp("nmf") / "sc", data.counts, data.obs, data.var, qc=QC
    )
    sc.set_cells_to_keep(sc.cell_ids()[5:])
    pp.find_hvg(sc, hvg_no=30)
    pp.calculate_pca(sc, 8)
    bv.graph.find_neighbours(sc, neighbours_params=NeighboursParams(k=10))
    return sc


@pytest.fixture(scope="module")
def mc(sc):
    mc = metacells.generate_bt_meta_cells(
        sc, params=BtMetacellsParams(target_no_metacells=40, k=8)
    )
    assert mc is not None
    pp.find_hvg(mc, hvg_no=30)
    return mc


def test_nmf_shapes_and_getters(sc):
    res = bvnmf.nmf(sc, 3)
    assert res.shape == (30, sc.n_cells, 3)
    assert (res.w >= 0).all() and (res.h >= 0).all()
    w = bvnmf.get_w(res)
    assert w.columns == ["gene_id", "comp_01", "comp_02", "comp_03"]
    obs = bvnmf.get_data(res)
    assert obs.columns == ["comp_01", "comp_02", "comp_03", "cell_idx"]
    assert obs["cell_idx"].to_list() == sc.cells_to_keep.tolist()
    sc.add_obs(obs)
    assert bvnmf.get_params(res)["k"] == 3
    assert repr(res).startswith("NmfResult(") and "k=3" in repr(res)


def test_nmf_is_seeded(sc):
    p = NmfHalsParams(nmf_init="random", max_iter=40)
    a = bvnmf.nmf(sc, 3, nmf_hals_params=p, seed=1)
    b = bvnmf.nmf(sc, 3, nmf_hals_params=p, seed=1)
    np.testing.assert_array_equal(a.w, b.w)
    c = bvnmf.nmf(sc, 3, nmf_hals_params=p, seed=2)
    assert not np.array_equal(a.w, c.w)


def test_nmf_needs_genes(tmp_path):
    data = bv.io.generate_single_cell_test_data(
        SyntheticDataParams(n_cells=60, n_genes=30), seed=2
    )
    sc = bv.io.load_csr(tmp_path / "sc", data.counts, data.obs, data.var, qc=QC)
    with pytest.raises(ValueError, match="No HVGs"):
        bvnmf.nmf(sc, 2)
    assert bvnmf.nmf(sc, 2, gene_ids=sc.gene_ids()[:10].tolist()).shape[0] == 10


def test_stabilised_nmf_best_run(sc):
    res = bvnmf.stabilised_nmf(sc, 3, n_runs=3, nmf_hals_params=HALS)
    assert res.w_all.shape == (30, 9)
    assert len(bvnmf.get_h(res)) == 3
    best = bvnmf.get_best_run(res)
    assert best.n_iter is None
    np.testing.assert_array_equal(best.h, res.h_per_run[res.best_idx])
    assert best.final_loss == res.losses.min()
    assert f"best_run={res.best_idx}" in repr(res)


def test_consensus_nmf_frames(sc):
    res = bvnmf.consensus_nmf(sc, 3, n_runs=4, nmf_hals_params=HALS)
    assert res.clusters.height == 12
    assert res.clusters["component_id"][0] == "run_01.comp_01"
    assert res.cluster_sizes["n"].sum() == int(res.clusters["kept"].sum())
    stab = bvnmf.get_stability(res)
    assert stab["stability"] == res.stability
    assert repr(res).startswith("ConsensusNmfResult(")


def test_consensus_nmf_guards(sc):
    with pytest.raises(ValueError, match="k must be at least 2"):
        bvnmf.consensus_nmf(sc, 1)
    with pytest.raises(ValueError, match="n_runs"):
        bvnmf.consensus_nmf(sc, 2, n_runs=1)
    with pytest.raises(ValueError, match="k_range"):
        bvnmf.nmf_k_sweep(sc, [1, 2])
    with pytest.raises(ValueError, match="k_range"):
        bvnmf.nmf_k_sweep(sc, [2, 2])


def test_k_sweep_nulls_failed_stability(sc):
    # a density filter that drops everything makes every k fail
    tight = NmfConsensusParams(density_threshold=0.0)
    with pytest.warns(UserWarning, match="consensus step failed"):
        res = bvnmf.nmf_k_sweep(
            sc, [2, 3], n_runs=3, nmf_hals_params=HALS, nmf_consensus_params=tight
        )
    assert res.frame["stability"].null_count() == 2
    assert "best_k=None" in repr(res)
    with pytest.raises(ValueError, match="density_threshold"):
        bvnmf.consensus_nmf(
            sc, 2, n_runs=3, nmf_hals_params=HALS, nmf_consensus_params=tight
        )


def test_meta_cell_twins(mc):
    res = bvnmf.nmf(mc, 3)
    assert res.source_class == "MetaCells"
    assert bvnmf.get_data(res).columns[-1] == "meta_cell_idx"
    raw = bvnmf.nmf(mc, 3, use_second_layer=False)
    assert not np.allclose(raw.w, res.w)
    sweep = bvnmf.nmf_k_sweep(mc, [2, 3], n_runs=3, nmf_hals_params=HALS)
    assert sweep.frame["k"].to_list() == [2, 3]


def _cnmf_reference(counts, usage):
    """cNMF's recipe in numpy on dense counts (cells x genes) and raw usage
    (cells x k): gene score by OLS of the z-scored TPM, TPM spectra by NNLS."""
    from scipy.optimize import nnls

    tpm = counts / counts.sum(axis=1, keepdims=True) * 1e6
    mean, sd = tpm.mean(axis=0), tpm.std(axis=0)
    z = (tpm - mean) / np.where(sd < 1e-6, np.inf, sd)
    score = np.linalg.lstsq(usage.T @ usage, usage.T @ z, rcond=None)[0]
    norm_usage = usage / usage.sum(axis=1, keepdims=True)
    spectra = np.array([nnls(norm_usage, tpm[:, g])[0] for g in range(tpm.shape[1])])
    return score.T, spectra, mean, sd


def test_spectra_score_matches_numpy_reference(sc):
    res = bvnmf.consensus_nmf(sc, 3, n_runs=4, nmf_hals_params=HALS)
    scores = bvnmf.spectra_score(sc, res, n_top_genes=5)
    assert scores.shape == (60, sc.n_cells, 3)
    counts = bv.get_counts(sc).scipy_csr().toarray().astype(np.float64)
    usage = (res.h * res.w.sum(axis=0)[:, None]).T
    score, spectra, mean, sd = _cnmf_reference(counts, usage)
    np.testing.assert_allclose(scores.gene_mean, mean, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(scores.gene_sd, sd, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(scores.score, score, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(scores.tpm, spectra, rtol=1e-6, atol=1e-6)
    assert scores.top_genes.shape == (3, 5)
    for j in range(3):
        assert set(scores.top_genes[j]) == set(
            np.argsort(-score[:, j], kind="stable")[:5]
        )


def test_spectra_score_getters(sc):
    res = bvnmf.consensus_nmf(sc, 3, n_runs=4, nmf_hals_params=HALS)
    scores = bvnmf.spectra_score(sc, res, n_top_genes=4)
    frame = bvnmf.get_scores(scores)
    assert frame.columns == ["gene_id", "comp_01", "comp_02", "comp_03"]
    assert frame.height == sc.n_genes
    assert bvnmf.get_scores(scores, what="tpm").drop("gene_id").to_numpy().min() >= 0
    top = bvnmf.get_top_genes(scores, n=2)
    assert top.columns == ["component", "rank", "gene_id", "score"]
    assert top.height == 6
    # the best gene of a programme has the highest score of that programme
    best = top.filter(top["rank"] == 1)
    for comp, score in zip(best["component"], best["score"], strict=True):
        assert score == frame[comp].max()
    obs = bvnmf.get_data(scores)
    assert obs.columns == ["comp_01", "comp_02", "comp_03", "cell_idx"]
    assert obs["cell_idx"].to_list() == sc.cells_to_keep.tolist()
    assert (obs.drop("cell_idx").to_numpy() >= 0).all()
    assert repr(scores).startswith("SpectraScoreResult(")


def test_spectra_score_without_refit_and_guards(sc, mc):
    res = bvnmf.consensus_nmf(sc, 3, n_runs=4, nmf_hals_params=HALS)
    scores = bvnmf.spectra_score(sc, res, refit_usage=False)
    assert scores.usage is None
    with pytest.raises(ValueError, match="refit_usage"):
        bvnmf.get_data(scores)
    before = res.h.copy()
    bvnmf.spectra_score(sc, res)
    np.testing.assert_array_equal(res.h, before)
    with pytest.raises(ValueError, match="fitted on SingleCells"):
        bvnmf.spectra_score(mc, res)
    with pytest.raises(ValueError, match="at least 1"):
        bvnmf.spectra_score(sc, res, n_top_genes=0)
    with pytest.raises(ValueError, match="at least 1"):
        bvnmf.get_top_genes(scores, n=0)


def test_spectra_score_refuses_cells_that_are_not_the_fitted_ones(sc, mc):
    res = bvnmf.nmf(sc, 3, nmf_hals_params=HALS)
    other = res.cell_indices.copy()
    other[0] = other[1]
    ids = (res.cell_ids[1], *res.cell_ids[1:])
    with pytest.raises(bv.BixverseError, match="unique"):
        bvnmf.spectra_score(sc, replace(res, cell_indices=other, cell_ids=ids))
    for x in (sc, mc):
        fitted = bvnmf.nmf(x, 3, nmf_hals_params=HALS)
        renamed = replace(fitted, cell_ids=("nobody", *fitted.cell_ids[1:]))
        outside = replace(fitted, cell_indices=fitted.cell_indices + 1000)
        for bad in (renamed, outside):
            with pytest.raises(ValueError, match="not the cells"):
                bvnmf.spectra_score(x, bad)


def test_spectra_score_on_meta_cells_matches_the_store_route(mc):
    res = bvnmf.consensus_nmf(mc, 3, n_runs=4, nmf_hals_params=HALS)
    scores = bvnmf.spectra_score(mc, res, n_top_genes=5)
    assert scores.source_class == "MetaCells"
    raw = mc.raw
    counts = np.zeros(raw.shape)
    for i in range(raw.shape[0]):
        row = slice(raw.indptr[i], raw.indptr[i + 1])
        counts[i, raw.indices[row]] = raw.data[row]
    usage = (res.h * res.w.sum(axis=0)[:, None]).T
    score, _, mean, _ = _cnmf_reference(counts[res.cell_indices], usage)
    np.testing.assert_allclose(scores.gene_mean, mean, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(scores.score, score, rtol=1e-5, atol=1e-8)
    assert "meta_cell_idx" in bvnmf.get_data(scores).columns


def _fit(sc, h, w):
    """An NmfResult with chosen usages over the kept cells of `sc`."""
    cells = sc.cells_to_keep
    return bvnmf.NmfResult(
        w=w,
        h=h,
        gene_ids=tuple(sc.gene_ids()[: w.shape[0]].tolist()),
        cell_ids=tuple(sc.cell_ids()[cells].tolist()),
        cell_indices=cells,
        final_loss=0.0,
        n_iter=1,
        converged=True,
        source_class="SingleCells",
        params={},
    )


@pytest.fixture(scope="module")
def donors(sc):
    """Eight samples, four per condition, and usages shifted in one programme."""
    cells = sc.cells_to_keep
    sample = np.arange(len(cells)) % 8
    sc.add_obs(
        pl.DataFrame(
            {
                "cell_idx": cells.astype(np.uint32),
                "donor": [f"s{s}" for s in sample],
                "condition": ["ctrl" if s < 4 else "stim" for s in sample],
                "batch": [f"b{s % 3}" for s in sample],
                "mixed": [f"m{i // 8 % 2}" for i in range(len(cells))],
            }
        )
    )
    h = np.random.default_rng(1).uniform(0.1, 1.0, (3, len(cells)))
    h[0, sample >= 4] *= 3
    w = np.random.default_rng(2).uniform(0.1, 1.0, (10, 3))
    return _fit(sc, h, w), sample


def test_usage_test_matches_scipy_reference(sc, donors):
    from scipy.stats import false_discovery_control, mannwhitneyu

    res, sample = donors
    out = bvnmf.usage_test(sc, res, "donor", "condition")
    assert out.groups == ("ctrl", "stim")
    share = res.h * res.w.sum(axis=0)[:, None]
    share = share / share.sum(axis=0)
    per_sample = np.array([share[:, sample == s].mean(axis=1) for s in range(8)])
    assert out.sample_usage.columns == [
        "sample",
        "group",
        "comp_01",
        "comp_02",
        "comp_03",
    ]
    assert out.sample_usage["sample"].to_list() == [f"s{s}" for s in range(8)]
    np.testing.assert_allclose(
        out.sample_usage[:, 2:].to_numpy(), per_sample, rtol=1e-12
    )
    pval = [
        mannwhitneyu(per_sample[4:, j], per_sample[:4, j], method="exact").pvalue
        for j in range(3)
    ]
    table = out.table
    assert table["component"].to_list() == ["comp_01", "comp_02", "comp_03"]
    np.testing.assert_allclose(table["p_value"], pval, rtol=1e-12)
    np.testing.assert_allclose(table["fdr"], false_discovery_control(pval), rtol=1e-12)
    np.testing.assert_allclose(table["mean_a"], per_sample[:4].mean(axis=0))
    np.testing.assert_allclose(table["difference"], table["mean_b"] - table["mean_a"])
    assert table["difference"][0] > 0
    swapped = bvnmf.usage_test(sc, res, "donor", "condition", groups=("stim", "ctrl"))
    np.testing.assert_allclose(swapped.table["difference"], -table["difference"])
    assert repr(out).startswith("UsageTestResult(")


def test_usage_test_guards(sc, mc, donors):
    res, _ = donors
    with pytest.raises(ValueError, match="more than one"):
        bvnmf.usage_test(sc, res, "donor", "mixed")
    with pytest.raises(ValueError, match="two groups"):
        bvnmf.usage_test(sc, res, "donor", "batch")
    with pytest.raises(ValueError, match="nope"):
        bvnmf.usage_test(sc, res, "donor", "condition", groups=("ctrl", "nope"))
    with pytest.raises(KeyError, match="nope"):
        bvnmf.usage_test(sc, res, "nope", "condition")
    with pytest.raises(ValueError, match="fitted on SingleCells"):
        bvnmf.usage_test(mc, res, "donor", "condition")
    renamed = replace(res, cell_ids=("nobody", *res.cell_ids[1:]))
    with pytest.raises(ValueError, match="not the cells"):
        bvnmf.usage_test(sc, renamed, "donor", "condition")
    scores = bvnmf.spectra_score(sc, res, refit_usage=False)
    with pytest.raises(ValueError, match="refit_usage"):
        bvnmf.usage_test(sc, scores, "donor", "condition")


def test_usage_test_paired_matches_scipy_wilcoxon(sc, donors):
    from scipy.stats import wilcoxon

    res, _ = donors
    cells = sc.cells_to_keep
    # donors 0 to 5 are seen in both conditions, donor 6 only in "a"
    slot = np.arange(len(cells)) % 13
    donor = np.where(slot == 12, 6, slot % 6)
    second = (slot >= 6) & (slot < 12)
    sc.add_obs(
        pl.DataFrame(
            {
                "cell_idx": cells.astype(np.uint32),
                "person": [f"d{d}" for d in donor],
                "arm": np.where(second, "b", "a"),
            }
        )
    )
    with pytest.warns(UserWarning, match="one group only: d6"):
        out = bvnmf.usage_test(sc, res, "person", "arm", paired=True)
    assert out.sample_usage.height == 12
    share = res.h * res.w.sum(axis=0)[:, None]
    share = share / share.sum(axis=0)
    a, b = (
        np.array(
            [share[:, (donor == d) & (second == s)].mean(axis=1) for d in range(6)]
        )
        for s in (False, True)
    )
    pval = [wilcoxon(b[:, j], a[:, j], method="exact").pvalue for j in range(3)]
    np.testing.assert_allclose(out.table["p_value"], pval, rtol=1e-12)
    np.testing.assert_allclose(out.table["difference"], (b - a).mean(axis=0))
    with pytest.raises(ValueError, match="paired=True"):
        bvnmf.usage_test(sc, res, "person", "arm")


def test_usage_test_boolean_groups_and_too_few_samples(sc, donors):
    res, sample = donors
    sc.add_obs(
        pl.DataFrame(
            {
                "cell_idx": sc.cells_to_keep.astype(np.uint32),
                "treated": sample >= 4,
                "six": [f"s{min(s, 5)}" for s in sample],
                "half": ["x" if s < 3 else "y" for s in np.minimum(sample, 5)],
            }
        )
    )
    out = bvnmf.usage_test(sc, res, "donor", "treated")
    assert out.groups == ("false", "true")
    named = bvnmf.usage_test(sc, res, "donor", "condition")
    np.testing.assert_array_equal(out.table["p_value"], named.table["p_value"])
    with pytest.raises(bv.BixverseError, match="four samples"):
        bvnmf.usage_test(sc, res, "six", "half")


def test_usage_test_on_subsets_meta_cells_and_refitted_usages(sc, mc, donors):
    res, sample = donors
    clr = bvnmf.usage_test(sc, res, "donor", "condition", clr=True).sample_usage
    share = res.h * res.w.sum(axis=0)[:, None]
    share = share / share.sum(axis=0)
    mean = np.array([share[:, sample == s].mean(axis=1) for s in range(8)])
    logs = np.log(mean + 1e-6)
    np.testing.assert_allclose(
        clr[:, 2:].to_numpy(), logs - logs.mean(axis=1, keepdims=True), rtol=1e-9
    )

    scores = bvnmf.spectra_score(sc, res)
    refit = bvnmf.usage_test(sc, scores, "donor", "condition").sample_usage
    assert scores.usage is not None
    share = scores.usage / scores.usage.sum(axis=0)
    mean = [np.nanmean(share[:, sample == s], axis=1) for s in range(8)]
    np.testing.assert_allclose(refit[:, 2:].to_numpy(), mean, rtol=1e-9)

    # the usages of the subset's cells, out of store order
    n = len(sample)
    sc.add_obs(
        pl.DataFrame(
            {
                "cell_idx": res.cell_indices.astype(np.uint32),
                "part": ["x" if i < n - 30 else "y" for i in range(n)],
            }
        )
    )
    sub = bv.SingleCellsSubset(sc, "part", "x")
    order = np.arange(n - 30)[::-1]
    part = replace(
        res,
        h=res.h[:, order],
        cell_ids=tuple(res.cell_ids[i] for i in order),
        cell_indices=res.cell_indices[order],
    )
    out = bvnmf.usage_test(sub, part, "donor", "condition")
    same = bvnmf.usage_test(sc, part, "donor", "condition")
    assert out.table.equals(same.table)
    with pytest.raises(ValueError, match="not in the obs table"):
        bvnmf.usage_test(sub, res, "donor", "condition")

    fit = bvnmf.nmf(mc, 2, nmf_hals_params=HALS)
    unit = np.arange(mc.n_cells) % 8
    mc.add_obs(
        pl.DataFrame(
            {
                "meta_cell_idx": np.arange(mc.n_cells, dtype=np.uint32),
                "donor": [f"s{s}" for s in unit],
                "condition": np.where(unit < 4, "a", "b"),
            }
        )
    )
    out = bvnmf.usage_test(mc, fit, "donor", "condition").sample_usage
    share = fit.h * fit.w.sum(axis=0)[:, None]
    share = share / share.sum(axis=0)
    mean = [share[:, unit == s].mean(axis=1) for s in range(8)]
    np.testing.assert_allclose(out[:, 2:].to_numpy(), mean, rtol=1e-9)


def test_spectra_score_refuses_to_refit_on_an_ambiguous_gene(tmp_path):
    data = bv.io.generate_single_cell_test_data(
        SyntheticDataParams(n_cells=300, n_genes=60), seed=5
    )
    ids = data.var["gene_id"].to_list()
    var = data.var.with_columns(pl.Series("gene_id", [ids[1], *ids[1:]]))
    sc = bv.io.load_csr(tmp_path / "sc", data.counts, data.obs, var, qc=QC)
    copies = np.flatnonzero(sc.gene_ids() == ids[1])
    assert copies.size == 2
    # both copies fitted, then one of them; such genes only come in as HVGs
    for genes in ([*copies, 5, 6], [copies[0], 5, 6]):
        sc.map.hvg = np.asarray(genes, dtype=np.uint32)
        res = bvnmf.nmf(sc, 2, nmf_hals_params=HALS)
        with pytest.raises(ValueError, match="share their id"):
            bvnmf.spectra_score(sc, res)
        assert bvnmf.spectra_score(sc, res, refit_usage=False).usage is None
    res = bvnmf.nmf(sc, 2, gene_ids=ids[2:6], nmf_hals_params=HALS)
    assert bvnmf.spectra_score(sc, res).usage is not None


def test_top_genes_leave_out_a_programme_no_cell_uses():
    scored = _scored(GENES, [GENES[:3], []])
    scored = replace(scored, top_genes=np.array([[0, 1], [0, 1]]))
    assert bvnmf.get_top_genes(scored)["component"].to_list() == ["comp_01"] * 2


def _scored(genes, tops):
    """A SpectraScoreResult whose programmes score high on the genes of `tops`."""
    score = np.zeros((len(genes), len(tops)))
    for j, top in enumerate(tops):
        for rank, g in enumerate(top):
            score[list(genes).index(g), j] = 100.0 - rank
    return bvnmf.SpectraScoreResult(
        score=score,
        tpm=score,
        gene_ids=tuple(genes),
        gene_mean=np.zeros(len(genes)),
        gene_sd=np.ones(len(genes)),
        top_genes=np.zeros((len(tops), 1), dtype=np.int64),
        usage=None,
        cell_ids=(),
        cell_indices=np.zeros(0, dtype=np.int64),
        n_low_sd_genes=0,
        usage_rank=len(tops),
        source_class="SingleCells",
        params={},
    )


GENES = [f"g{i:02d}" for i in range(60)]
SET_A, SET_B = GENES[:10], GENES[20:30]


def test_match_programmes_on_shared_genes():
    rng = np.random.default_rng(3)
    a = _scored(GENES, [SET_A, SET_B])
    a = replace(a, score=a.score + rng.uniform(0, 1, a.score.shape))
    # the same programmes, swapped, on reordered genes with five missing
    order = rng.permutation(55)
    b = replace(
        a,
        score=a.score[:55][order][:, ::-1],
        gene_ids=tuple(GENES[i] for i in order),
    )
    out = bvnmf.match_programmes(a, b)
    assert out.n_shared_genes == 55
    assert out.pairs.columns == ["component_a", "component_b", "similarity"]
    assert out.pairs["component_a"].to_list() == ["comp_01", "comp_02"]
    assert out.pairs["component_b"].to_list() == ["comp_02", "comp_01"]
    np.testing.assert_allclose(out.pairs["similarity"], 1.0)
    ref = np.corrcoef(a.score[:55].T, a.score[:55][:, ::-1].T)[:2, 2:]
    np.testing.assert_allclose(out.similarity, ref, atol=1e-12)
    other = _scored([f"x{i}" for i in range(60)], [["x1"]])
    with pytest.raises(ValueError, match="share"):
        bvnmf.match_programmes(a, other)


def test_meta_programmes_across_samples():
    params = {
        "n_top_genes": 10,
        "intra_min": 7,
        "intra_max": 4,
        "inter_min": 4,
        "min_overlap": 4,
        "min_group_size": 1,
    }
    reordered = GENES[::-1][1:]
    results = {
        "s1": [_scored(GENES, [SET_A, SET_B]), _scored(GENES, [SET_A, SET_B])],
        "s2": [_scored(reordered, [SET_B, SET_A]), _scored(GENES, [SET_A, SET_B])],
        "s3": [_scored(GENES, [SET_A, SET_B]), _scored(GENES, [SET_B, SET_A])],
    }
    out = bvnmf.meta_programmes(results, **params)
    assert out.genes.columns == ["meta_programme", "rank", "gene_id"]
    found = {
        frozenset(frame["gene_id"].to_list())
        for _, frame in out.genes.group_by("meta_programme")
    }
    assert found == {frozenset(SET_A), frozenset(SET_B)}
    programmes = out.programmes
    assert programmes.columns == [
        "sample",
        "k",
        "component",
        "selected",
        "meta_programme",
    ]
    assert programmes.height == 12
    assert programmes["selected"].sum() == 6
    assert programmes["meta_programme"].drop_nulls().n_unique() == 2
    assert (
        programmes.filter(~programmes["selected"])["meta_programme"].null_count() == 6
    )
    assert repr(out).startswith("MetaProgrammesResult(")
    with pytest.raises(ValueError, match="two samples"):
        bvnmf.meta_programmes({"s1": results["s1"]}, **params)
    # one fit per sample has nothing to recur in, unless intra_min is 0
    single = {name: fits[0] for name, fits in results.items()}
    with pytest.warns(UserWarning, match="0 programmes of 3 samples"):
        assert bvnmf.meta_programmes(single, **params).programmes["selected"].sum() == 0
    out = bvnmf.meta_programmes(single, **{**params, "intra_min": 0})
    assert out.programmes["selected"].sum() == 6
    # three samples cannot give a seed its five links
    few = {**params, "intra_min": 0, "min_group_size": 5}
    with pytest.warns(UserWarning, match="min_group_size"):
        assert bvnmf.meta_programmes(single, **few).genes.height == 0


def test_nmf_on_a_subset_keeps_the_right_cells(sc):
    cells = sc.cells_to_keep.astype(np.uint32)
    half = ["a" if i % 2 else "b" for i in range(len(cells))]
    sc.add_obs(pl.DataFrame({"cell_idx": cells, "half": half}))
    sub = bv.SingleCellsSubset(sc, "half", "a")
    pp.find_hvg(sub, hvg_no=30)
    res = bvnmf.consensus_nmf(sub, 2, n_runs=4, nmf_hals_params=HALS)
    assert res.cell_indices.tolist() == sub.cells_to_keep.tolist()
    assert list(res.cell_ids) == sc.cell_ids()[res.cell_indices].tolist()
    assert bvnmf.spectra_score(sub, res, n_top_genes=5).cell_ids == res.cell_ids


def test_usage_test_skips_cells_with_a_nan_group(sc, donors):
    res, sample = donors
    flag = (sample >= 4).astype(np.float64)
    flag[:3] = np.nan
    cells = sc.cells_to_keep.astype(np.uint32)
    sc.add_obs(pl.DataFrame({"cell_idx": cells, "flag": flag}))
    assert bvnmf.usage_test(sc, res, "donor", "flag").groups == ("0", "1")
