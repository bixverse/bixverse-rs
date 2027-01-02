"""Differential expression, markers and differential abundance.

Wilcoxon and logistic regression markers (also on ATAC peaks), pseudobulk
edgeR, NEBULA, Milo neighbourhoods with MiloDE and neighbourhood groups,
population proportions and MELD. The work runs in Rust.

Marker tests return polars frames; the specific markers, NEBULA, Milo and
MELD return frozen records. Nothing is written to obs.

    >>> markers = find_all_markers(sc, "leiden")
    >>> milo = get_milor_abundances(sc, "sample_id")
    >>> milo = test_nhoods(milo, "~ condition", design_df)

Designs are formulas over a frame, `"~ condition + age"`: additive main
effects, an intercept first, numeric columns as they are
and every other column treatment coded against its first (sorted) level,
named `<column><level>`. Interactions and transformations are not parsed.

Every index is 0-based, Milo's neighbourhoods (`Nhood`) and coefficients
(`coef`) included.
"""

from __future__ import annotations

import dataclasses
import logging
import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Literal

import numpy as np
import polars as pl
from beartype import BeartypeConf, beartype

from bixverse import _bixverse
from bixverse._core.doublets import _as_character
from bixverse._core.graph import _embedding, _first_dims
from bixverse._core.integrate import _hard_state
from bixverse._core.multimodal import feature_store, resolve_modality
from bixverse._core.pp import _factor_codes, _obs_aligned
from bixverse._core.repr import compact_repr
from bixverse._core.single_cells import Selection, SingleCells
from bixverse._core.state import CsrMatrix
from bixverse._core.subset import ScOrScSubset
from bixverse._validate import Verbose
from bixverse.params import EdgerQlParams, MeldParams, NebulaParams, to_rust
from bixverse.params._checks import check_range

###########
# Globals #
###########

# NEBULA's own "this likely failed" marker: a convergence code at or below.
NEBULA_FAILED_CONVERGENCE: int = -20

# Machine epsilon, the floor on a NEBULA offset.
DOUBLE_EPS: float = float(np.finfo(np.float64).eps)

INTERCEPT: str = "(Intercept)"

Alternative = Literal["twosided", "greater", "less"]
Method = Literal["wilcox", "lr"]
Coef = int | str | Sequence[int] | Sequence[str]
MiloNorm = Literal["TMM", "TMMwsp", "RLE", "upperquartile", "logMS"]
FdrWeighting = Literal["k-distance", "graph-overlap", "none"]
NhoodOrder = Literal["first", "second"]

_CONF = BeartypeConf(is_pep484_tower=True)

logger = logging.getLogger(__name__)


##########
# Params #
##########


@beartype(conf=_CONF)
@dataclass(frozen=True, kw_only=True, slots=True)
class MiloRParams:
    """Parameters for the Milo neighbourhoods.

    It carries the kNN keys the neighbourhood refinement reads.

    Attributes:
        prop: Share of cells sampled as neighbourhood indices.
        k_refine: Neighbours whose median position an index is moved towards.
        refinement_strategy: `"index"` queries a kNN index for the cell nearest
            the median, `"approximate"` searches the `k_refine` neighbours,
            `"bruteforce"` every cell.
        index_type: The kNN index `"index"` builds. `"exhaustive"` returns the
            true nearest cell.
        ann_dist: Distance metric of the refinement.
        n_trees: Annoy: number of trees.
        search_budget: Annoy: search budget per query.
        m: HNSW: connections per layer.
        ef_construction: HNSW: construction budget.
        ef_search: HNSW: search budget.
        delta: NNDescent: early termination criterium.
        diversify_prob: NNDescent: diversification probability.
    """

    prop: float = 0.2
    k_refine: int = 20
    refinement_strategy: Literal["index", "approximate", "bruteforce"] = "index"
    index_type: Literal["nndescent", "hnsw", "annoy", "exhaustive"] = "nndescent"
    ann_dist: Literal["euclidean", "cosine"] = "euclidean"
    n_trees: int = 50
    search_budget: int | None = None
    m: int = 16
    ef_construction: int = 200
    ef_search: int = 100
    delta: float = 0.001
    diversify_prob: float = 0.0

    def __post_init__(self) -> None:
        check_range("prop", self.prop, 0, 1, True, True)
        check_range("k_refine", self.k_refine, 1, None, False, True)
        check_range("n_trees", self.n_trees, 1, None, False, True)
        check_range("search_budget", self.search_budget, 1, None, False, True)
        check_range("m", self.m, 1, None, False, True)
        check_range("ef_construction", self.ef_construction, 1, None, False, True)
        check_range("ef_search", self.ef_search, 1, None, False, True)
        check_range("delta", self.delta, 0, 1, False, False)
        check_range("diversify_prob", self.diversify_prob, 0, 1, False, False)


###########
# Records #
###########


@beartype
@dataclass(frozen=True, repr=False)
class ScSpecificMarkers:
    """One-vs-many specific markers.

    Attributes:
        summary: Per reference group and gene, the summaries across every
            rival: `prop_ref`, `mean_ref`, `median_auroc`, `min_auroc`, `mean_auroc`,
            `max_auroc`, `worst_rival`, `min_rank`, `simes_p`, `simes_fdr`,
            `max_p` and `max_p_fdr`.
        per_comparison: Per reference, rival and gene, `auroc`, `lfc`,
            `prop_ref`, `prop_rival`, `mean_ref`, `mean_rival`, `z_scores`,
            `p_values` and `fdr`. Means are of the normalised values, zeros
            included.
        params: The parameters of the run.
    """

    summary: pl.DataFrame
    per_comparison: pl.DataFrame
    params: dict[str, object]

    def __repr__(self) -> str:
        """Summary of the reference groups and their markers."""
        refs = self.summary["ref_grp"].unique(maintain_order=True).to_list()
        return compact_repr(
            "ScSpecificMarkers",
            n_references=len(refs),
            n_genes=self.summary[
                "feature_id" if "feature_id" in self.summary.columns else "gene_id"
            ].n_unique(),
            column=self.params["column_of_interest"],
            references=refs,
            alternative=self.params["alternative"],
            min_prop=self.params["min_prop"],
        )


@beartype
@dataclass(frozen=True, repr=False)
class ScNebula:
    """NEBULA fits.

    Attributes:
        results: One row per gene that survived NEBULA's expression filter:
            `gene_id`, `log_fc` (natural log), `effect_se`, `z`, `p_value`,
            `fdr`, `subject_overdispersion`, `cell_overdispersion`,
            `convergence`, `sigma_at_bound` and, with shrinkage,
            `cell_overdispersion_shrunk`.
        coefficients: `gene_id` and one column per design column, the fixed
            effects.
        se: The matching standard errors.
        params: The parameters of the run.
    """

    results: pl.DataFrame
    coefficients: pl.DataFrame
    se: pl.DataFrame
    params: dict[str, object]

    def __repr__(self) -> str:
        """Summary of the fit and its convergence."""
        res, p = self.results, self.params
        # the CPU or the GPU bundle
        method = to_rust(p["nebula_params"])["nebula_method"]
        failed = int((res["convergence"] <= NEBULA_FAILED_CONVERGENCE).sum())
        collapsed = int(res["sigma_at_bound"].sum())
        return compact_repr(
            "ScNebula",
            n_genes=res.height,
            n_coefficients=self.coefficients.width - 1,
            method=method,
            subject_col=p["subject_col"],
            tested=p["tested"],
            n_subjects=p["n_subjects"],
            n_cells=p["n_cells"],
            n_failed=failed,
            n_collapsed=collapsed,
        )


@beartype
@dataclass(frozen=True, repr=False)
class MiloR:
    """Milo neighbourhoods and their test.

    Attributes:
        nhoods: Membership, `(n_cells, n_nhoods)`; rows are the kept cells in
            `cells_to_keep` order.
        sample_counts: `(n_nhoods, n_samples)` cells per neighbourhood and
            sample.
        samples: The sample names, the columns of `sample_counts`.
        spatial_dist: Squared distance of each index cell to its last kNN
            neighbour, the `"k-distance"` weighting.
        nhood_overlap: Cells each neighbourhood shares with all the others,
            the `"graph-overlap"` weighting.
        params: The parameters, plus `used_emb`, `no_embd_to_use`, `order`,
            `index_cell` (the 0-based positions among the kept cells),
            `cell_idx` (the store cell of each kept cell) and `sample_codes`
            (the 0-based sample of each kept cell). `group_nhoods` adds
            `nhood_groups`, the settings that reproduce its groups.
        nhoods_info: The differential abundance table once `test_nhoods` ran,
            plus `NhoodGroup` once `group_nhoods` ran.
    """

    nhoods: CsrMatrix
    sample_counts: np.ndarray
    samples: tuple[str, ...]
    spatial_dist: np.ndarray
    nhood_overlap: np.ndarray
    params: dict[str, object]
    nhoods_info: pl.DataFrame | None = None

    def __repr__(self) -> str:
        return compact_repr(
            "MiloR",
            n_cells=self.nhoods.shape[0],
            n_nhoods=self.nhoods.shape[1],
            n_samples=len(self.samples),
            tested=self.nhoods_info is not None,
        )


@beartype
@dataclass(frozen=True, repr=False)
class MiloDe:
    """MiloDE: differential expression within each neighbourhood.

    Attributes:
        results: One row per tested neighbourhood and gene: `Nhood`,
            `gene_id`, `logFC`, `F`, `PValue`, `FDR` (BH across the genes of
            the neighbourhood) and `SpatialFDR` (overlap-weighted across the
            neighbourhoods testing the gene).
        nhoods: One row per requested neighbourhood: `Nhood`, `status`
            (`"tested"`, `"empty"`, `"insufficient_samples"`,
            `"rank_deficient"`, `"zero_library"` or `"no_genes"`) and
            `n_samples`, the samples left in the fit.
    """

    results: pl.DataFrame
    nhoods: pl.DataFrame

    def __repr__(self) -> str:
        return compact_repr(
            "MiloDe",
            n_nhoods=self.nhoods.height,
            n_tested=int((self.nhoods["status"] == "tested").sum()),
            n_tests=self.results.height,
        )


@beartype
@dataclass(frozen=True, repr=False)
class MeldRes:
    """MELD densities.

    Attributes:
        raw_scores: `cell_id` and one column per sample, the filtered
            indicators.
        norm_scores: The same with negatives clamped to 0 and every row L1
            normalised, so probability-like.
    """

    raw_scores: pl.DataFrame
    norm_scores: pl.DataFrame

    def __repr__(self) -> str:
        return compact_repr(
            "MeldRes",
            n_cells=self.raw_scores.height,
            n_samples=self.raw_scores.width - 1,
        )


@beartype
@dataclass(frozen=True, repr=False)
class PseudoBulked:
    """Pseudobulked counts.

    Attributes:
        counts: `(n_samples, n_genes)`, a dense `float64` array or a CSR,
            whose values are `float32` as every `CsrMatrix`'s.
        samples: The pseudobulk sample names, the rows.
        gene_ids: The gene ids, the columns.
    """

    counts: np.ndarray | CsrMatrix
    samples: tuple[str, ...]
    gene_ids: np.ndarray

    def __repr__(self) -> str:
        return compact_repr(
            "PseudoBulked",
            n_samples=len(self.samples),
            n_genes=len(self.gene_ids),
            sparse=isinstance(self.counts, CsrMatrix),
        )


###########
# Helpers #
###########


@beartype(conf=_CONF)
def _require_columns(sc: ScOrScSubset, cols: Sequence[str]) -> None:
    """Check that every column is in obs.

    Raises:
        ValueError: If one is not in obs.
    """
    present = sc.obs_columns()
    missing = [c for c in cols if c not in present]
    if missing:
        raise ValueError(f"Not found in the obs table: {', '.join(missing)}.")


@beartype(conf=_CONF)
def _formula_terms(formula: str) -> list[str]:
    """The main effects of an additive formula, `"~ a + b"`.

    Raises:
        ValueError: On anything but `~` and `+`-separated column names.
    """
    lhs, sep, rhs = formula.partition("~")
    if not sep or lhs.strip():
        raise ValueError(f"The design must be a one-sided formula, got {formula!r}.")
    terms = [t.strip() for t in rhs.split("+")]
    terms = [t for t in terms if t != "1"]
    bad = [t for t in terms if not re.fullmatch(r"[A-Za-z_.][A-Za-z0-9_.]*", t)]
    if bad or not terms:
        raise ValueError(
            f"Only additive main effects of obs columns are supported, got {formula!r}."
        )
    return terms


@beartype(conf=_CONF)
def _model_matrix(
    frame: pl.DataFrame, formula: str, *, tests_last: bool = False
) -> tuple[np.ndarray, list[str]]:
    """The design matrix for additive main effects with an intercept.

    Numeric columns enter as they are; any other column is treatment coded
    against its first level (Enum order, else sorted), one `<col><level>`
    column per other level present.

    `tests_last` says the caller will test the last column.

    Returns:
        The `(n_rows, n_coef)` `float64` design and its column names.

    Raises:
        ValueError: If `tests_last` and the last term has one level: it adds no
            column, so another term's would be tested instead.
    """
    cols = [np.ones(frame.height)]
    names = [INTERCEPT]
    terms = _formula_terms(formula)
    for term in terms:
        values = frame[term]
        if values.dtype.is_numeric():
            col = values.cast(pl.Float64).to_numpy()
            if not np.isfinite(col).all():
                raise ValueError(f"'{term}' holds missing or non-finite values.")
            cols.append(col)
            names.append(term)
            continue
        if values.dtype == pl.Boolean:
            values = values.cast(pl.String).str.to_uppercase()
        codes, levels = _factor_codes(values, term)
        if tests_last and term == terms[-1] and len(levels) < 2:
            raise ValueError(
                f"'{term}' has one level ({levels[0]}) here, so there is nothing to "
                "compare. Pass `coef` to test another column."
            )
        for k, level in enumerate(levels[1:], start=1):
            cols.append((codes == k).astype(np.float64))
            names.append(f"{term}{level}")
    # the coefficient tables are keyed by these names, next to `gene_id`
    if len({*names, "gene_id"}) != len(names) + 1:
        raise ValueError(f"Design columns share a name: {names}. Rename an obs column.")
    return np.ascontiguousarray(np.column_stack(cols)), names


@beartype(conf=_CONF)
def _design_array(design: np.ndarray | pl.DataFrame) -> tuple[np.ndarray, list[str]]:
    """A numeric design as a contiguous `float64` matrix and its names.

    An array has no names, so coefficients can only be picked by position.
    """
    if isinstance(design, pl.DataFrame):
        return np.ascontiguousarray(design.to_numpy(), dtype=np.float64), design.columns
    if design.ndim != 2:
        raise ValueError("The design must be a 2-D matrix.")
    return np.ascontiguousarray(design, dtype=np.float64), []


@beartype(conf=_CONF)
def _coef_positions(coef: Coef, names: Sequence[str], n_coef: int) -> list[int]:
    """0-based design columns from positions or names.

    Raises:
        ValueError: On an unknown name or a position outside the design.
    """
    wanted = [coef] if isinstance(coef, int | str) else list(coef)
    out = []
    for c in wanted:
        if isinstance(c, str):
            if c not in names:
                raise ValueError(f"Coefficient {c!r} is not a design column.")
            out.append(list(names).index(c))
        elif not 0 <= c < n_coef:
            raise ValueError(f"Coefficient {c} is outside 0..{n_coef - 1}.")
        else:
            out.append(c)
    return out


@beartype(conf=_CONF)
def _tested(
    names: Sequence[str],
    n_coef: int,
    coef: Coef | None,
    contrast: np.ndarray | Sequence[float] | None,
) -> tuple[list[int] | None, np.ndarray | None]:
    """The tested `(coef, contrast)`, `coef` defaulting to the
    last design column.

    Raises:
        ValueError: If both are given, or the contrast does not have one row
            per design column.
    """
    if coef is not None and contrast is not None:
        raise ValueError("Supply either `coef` or `contrast`, not both.")
    if contrast is not None:
        c = np.asarray(contrast, dtype=np.float64)
        c = c.reshape(-1, 1) if c.ndim == 1 else c
        if c.shape[0] != n_coef:
            raise ValueError(
                f"The contrast has {c.shape[0]} rows against {n_coef} design columns."
            )
        if not np.isfinite(c).all():
            raise ValueError("The contrast weights must be finite.")
        return None, c
    return _coef_positions(n_coef - 1 if coef is None else coef, names, n_coef), None


DeModality = Literal["rna", "atac"]


@beartype(conf=_CONF)
def _de_store(sc: ScOrScSubset, modality: DeModality) -> tuple[str, str, np.ndarray]:
    """Cell file, feature file and feature ids of the store a test reads.

    Raises:
        ValueError: If the object has no such store.
    """
    cells, features, ids = feature_store(sc, modality)
    # `str`, not object: polars types an empty object array as `Object`
    return str(cells), str(features), ids.astype(str)


@beartype(conf=_CONF)
def _id_col(sc: object, modality: DeModality) -> str:
    """The id column of a marker table: `feature_id` for peaks and tiles."""
    return "feature_id" if resolve_modality(sc, modality) == "atac" else "gene_id"


@beartype(conf=_CONF)
def _marker_method(
    sc: object, method: Method | None, modality: DeModality, tie_correct: bool
) -> Method:
    """The marker test, `None` resolving to `"lr"` on ATAC, `"wilcox"` on RNA.

    An ATAC-only experiment's default modality is ATAC.

    Raises:
        ValueError: If `tie_correct=False` meets the logistic regression test.
    """
    if method is None:
        method = "lr" if resolve_modality(sc, modality) == "atac" else "wilcox"
    if method == "lr" and not tie_correct:
        raise ValueError('tie_correct=False needs method="wilcox"; "lr" has no ties.')
    return method


@beartype(conf=_CONF)
def _groups_to_cells(
    obs: pl.DataFrame, col: str, groups: Sequence[object]
) -> list[np.ndarray]:
    """0-based cells per group value, ascending."""
    idx = obs["cell_idx"].to_numpy()
    values = obs[col]
    return [
        np.ascontiguousarray(idx[(values == g).to_numpy()], dtype=np.uint32)
        for g in groups
    ]


###########
# Markers #
###########


@beartype(conf=_CONF)
def find_markers(
    sc: ScOrScSubset,
    cells_1: Selection,
    cells_2: Selection,
    *,
    method: Method | None = None,
    alternative: Alternative = "twosided",
    min_prop: float = 0.05,
    tie_correct: bool = True,
    modality: DeModality = "rna",
    verbose: Verbose = True,
) -> pl.DataFrame:
    """Wilcoxon or logistic regression DGE between two groups of cells.

    Args:
        sc: The experiment.
        cells_1: 0-based cell indices or ids of group 1.
        cells_2: 0-based cell indices or ids of group 2.
        method: `"wilcox"`, or `"lr"` for Seurat's logistic regression test
            (`group ~ feature + library size` against `group ~ library size`,
            a likelihood ratio test), which corrects for the depth difference
            between the groups. `None` picks `"lr"` for `modality="atac"`,
            `"wilcox"` otherwise. With `"lr"`, `z_scores` are the signed roots
            of the likelihood ratio statistics. Neither test accounts for cells
            being pseudoreplicates of their sample.
        alternative: The test alternative.
        min_prop: A gene is tested if this share of either group expresses it.
        tie_correct: Correct the Wilcoxon variance for ties. `False` gives
            scanpy's default, with smaller absolute `z_scores`. `"lr"` refuses it.
        modality: `"rna"`, or `"atac"` for the peaks or tiles of a
            `SingleCellsMultiModal`; the ids are then in `feature_id`.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail where the
            method has it.

    Returns:
        `gene_id`, `lfc`, `prop1`, `prop2`, `mean1`, `mean2`, `z_scores`,
        `p_values` and `fdr`, one row per tested gene in gene order. `mean1`
        and `mean2` are the mean normalised values, zeros included, and `lfc`
        is their difference.

    Raises:
        ValueError: If `tie_correct=False` meets the logistic regression test.

    Examples:
        >>> obs = sc.obs(filtered=True)
        >>> ct1 = obs.filter(obs["cell_grp"] == "cell_type_1")["cell_id"].to_list()
        >>> ct2 = obs.filter(obs["cell_grp"] == "cell_type_2")["cell_id"].to_list()
        >>> res = bv.de.find_markers(sc, ct1, ct2, alternative="greater")
    """
    check_range("min_prop", min_prop, 0, 1, False, False)
    cells_path, genes_path, ids = _de_store(sc, modality)
    c1, c2 = sc._resolve_cells(cells_1), sc._resolve_cells(cells_2)
    if not (len(c1) and len(c2)):
        raise ValueError("`cells_1` or `cells_2` holds no cells.")
    if _marker_method(sc, method, modality, tie_correct) == "lr":
        res = _bixverse.dge_lr(
            cells_path, genes_path, c1, c2, min_prop, alternative, verbose
        )
    else:
        res = _bixverse.dge_mann_whitney(
            cells_path, c1, c2, min_prop, alternative, tie_correct, verbose
        )
    return pl.DataFrame(
        {
            _id_col(sc, modality): ids[res["genes_to_keep"]],
            **{
                k: res[k]
                for k in ("lfc", "prop1", "prop2", "mean1", "mean2", "z_scores")
            },
            "p_values": res["p_values"],
            "fdr": res["fdr"],
        }
    )


@beartype(conf=_CONF)
def find_all_markers(
    sc: ScOrScSubset,
    column_of_interest: str,
    *,
    method: Method | None = None,
    alternative: Alternative = "greater",
    min_prop: float = 0.05,
    tie_correct: bool = True,
    modality: DeModality = "rna",
    verbose: Verbose = True,
) -> pl.DataFrame:
    """One-vs-rest Wilcoxon or logistic regression DGE for every group.

    All groups are tested in one pass over the genes. Cells without a label
    are left out of every group and of every rest.

    Args:
        sc: The experiment.
        column_of_interest: The obs column holding the groups.
        method: `"wilcox"`, or `"lr"` for Seurat's logistic regression test
            (`group ~ feature + library size` against `group ~ library size`,
            a likelihood ratio test), which corrects for the depth difference
            between the groups. `None` picks `"lr"` for `modality="atac"`,
            `"wilcox"` otherwise. With `"lr"`, `z_scores` are the signed roots
            of the likelihood ratio statistics. Neither test accounts for cells
            being pseudoreplicates of their sample.
        alternative: The test alternative; `"greater"` asks for genes up in
            the group.
        min_prop: A gene is tested for a group if this share of the group or
            of the rest expresses it.
        tie_correct: Correct the Wilcoxon variance for ties. `False` gives
            scanpy's default, with smaller absolute `z_scores`. `"lr"` refuses it.
        modality: `"rna"`, or `"atac"` for the peaks or tiles of a
            `SingleCellsMultiModal`; the ids are then in `feature_id`.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail where the
            method has it.

    Returns:
        `grp`, `gene_id`, `lfc`, `prop1`, `prop2`, `mean1`, `mean2`,
        `z_scores`, `p_values` and `fdr`, with group 1 the group and group 2
        the rest; groups in order of first appearance, genes in gene order.

    Raises:
        ValueError: If the column is missing, or `tie_correct=False` meets the
            logistic regression test.

    Examples:
        >>> markers = bv.de.find_all_markers(sc, "cell_grp")
        >>> top = markers.filter(markers["fdr"] < 0.05)
    """
    check_range("min_prop", min_prop, 0, 1, False, False)
    _require_columns(sc, [column_of_interest])
    obs = (
        sc.obs(cols=["cell_idx", column_of_interest], filtered=True)
        .with_columns(pl.col(pl.Float32, pl.Float64).fill_nan(None))
        .drop_nulls(column_of_interest)
    )
    groups = obs[column_of_interest].unique(maintain_order=True)
    cells_path, genes_path, gene_ids = _de_store(sc, modality)
    cell_groups = _groups_to_cells(obs, column_of_interest, groups.to_list())
    if _marker_method(sc, method, modality, tie_correct) == "lr":
        arms = _bixverse.dge_one_vs_rest_lr(
            cells_path, genes_path, cell_groups, min_prop, alternative, verbose
        )
    else:
        arms = _bixverse.dge_one_vs_rest(
            genes_path, cell_groups, min_prop, alternative, tie_correct, verbose
        )
    frames = [
        pl.DataFrame(
            {
                "grp": groups.gather([g] * int(arm["genes_to_keep"].sum())),
                _id_col(sc, modality): gene_ids[arm["genes_to_keep"]],
                **{
                    k: arm[k]
                    for k in (
                        "lfc",
                        "prop1",
                        "prop2",
                        "mean1",
                        "mean2",
                        "z_scores",
                        "p_values",
                        "fdr",
                    )
                },
            }
        )
        for g, arm in enumerate(arms)
    ]
    return pl.concat(frames)


@beartype(conf=_CONF)
def find_specific_markers(
    sc: ScOrScSubset,
    column_of_interest: str,
    *,
    reference_group: str | None = None,
    method: Method | None = None,
    alternative: Alternative = "greater",
    min_prop: float = 0.05,
    tie_correct: bool = True,
    modality: DeModality = "rna",
    verbose: Verbose = True,
) -> ScSpecificMarkers | None:
    """Markers that hold up against every rival group separately.

    Each reference is tested against each other group of the column on its
    own, then summarised per gene across the rivals: a gene marks the
    reference only if `min_auroc` stays high against all of them. Every arm
    comes out of one pass over the genes, and the genes are filtered once,
    globally, so every comparison's FDR covers the same gene set.

    Args:
        sc: The experiment.
        column_of_interest: The obs column holding the groups.
        reference_group: The one reference to report. `None` runs every group
            in turn.
        method: `"wilcox"`, or `"lr"` for Seurat's logistic regression test with
            the library size as the covariate, reference against each rival.
            Only the per-comparison `z_scores`, `p_values` and `fdr` and the
            `simes_*` and `max_p*` summaries change; the AUROCs are the
            Wilcoxon ones either way. `None` picks `"lr"` for
            `modality="atac"`, `"wilcox"` otherwise.
        alternative: The test alternative; `"greater"` asks for genes up in
            the reference.
        min_prop: A gene is tested if this share of any group expresses it.
        tie_correct: Correct the Wilcoxon variance for ties. `False` gives
            scanpy's default, with smaller absolute `z_scores`. `"lr"` refuses it.
        modality: `"rna"`, or `"atac"` for the peaks or tiles of a
            `SingleCellsMultiModal`; the ids are then in `feature_id`.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail where the
            method has it.

    Returns:
        The `ScSpecificMarkers`, or `None` with a warning if no gene passed
        `min_prop`.

    Raises:
        ValueError: If the column is missing, has fewer than two groups, or
            `reference_group` is not one of them, or if `tie_correct=False`
            meets the logistic regression test.

    References:
        Soneson and Robinson, Nat Methods, 2018; Lun, et al., F1000Research,
        2016.

    Examples:
        >>> res = bv.de.find_specific_markers(sc, "cell_grp")
        >>> summary = bv.de.get_marker_summary(res)
        >>> ranked = summary.sort("min_auroc", descending=True)
    """
    check_range("min_prop", min_prop, 0, 1, False, False)
    _require_columns(sc, [column_of_interest])
    obs = sc.obs(cols=["cell_idx", column_of_interest], filtered=True)
    labels = _as_character(obs[column_of_interest])
    n_missing = labels.null_count()
    if n_missing:
        warnings.warn(
            f"Dropping {n_missing} cell(s) with no '{column_of_interest}' annotation.",
            stacklevel=2,
        )
    obs = pl.DataFrame({"cell_idx": obs["cell_idx"], "grp": labels}).drop_nulls("grp")
    grp_names = sorted(obs["grp"].unique().to_list())
    if len(grp_names) < 2:
        raise ValueError(
            f"Column '{column_of_interest}' has fewer than two groups. Nothing to "
            "compare against."
        )
    if len(grp_names) == 2:
        warnings.warn(
            "Only two groups found. With a single rival this collapses to the "
            "pairwise case, see find_markers().",
            stacklevel=2,
        )
    if reference_group is not None and reference_group not in grp_names:
        raise ValueError(
            f"reference_group {reference_group!r} is not one of: {', '.join(grp_names)}"
        )
    refs = grp_names if reference_group is None else [reference_group]
    ref_idx = [grp_names.index(r) for r in refs]
    cells_path, genes_path, gene_ids = _de_store(sc, modality)
    cell_groups = _groups_to_cells(obs, "grp", grp_names)
    references = np.asarray(ref_idx, dtype=np.uint32)
    method = _marker_method(sc, method, modality, tie_correct)
    if method == "lr":
        arms = _bixverse.dge_one_vs_many_lr(
            cells_path,
            genes_path,
            cell_groups,
            references,
            min_prop,
            alternative,
            verbose,
        )
    else:
        arms = _bixverse.dge_one_vs_many(
            genes_path,
            cell_groups,
            references,
            min_prop,
            alternative,
            tie_correct,
            verbose,
        )
    keep = arms[0]["genes_to_keep"]
    if not keep.any():
        warnings.warn(
            "No gene passed the proportion filter for any group. Consider "
            "lowering min_prop. Returning None.",
            stacklevel=2,
        )
        return None

    # one polars Series each, then gather: numpy strings are converted per row
    genes = pl.Series(gene_ids[keep], dtype=pl.String)
    names = pl.Series(grp_names, dtype=pl.String)
    gene_row = np.arange(len(genes))
    summaries, comparisons = [], []
    for r, arm in zip(ref_idx, arms, strict=True):
        rivals = np.asarray([k for k in range(len(grp_names)) if k != r], dtype=np.intp)
        summaries.append(
            pl.DataFrame(
                {
                    "ref_grp": names.gather(np.full(len(genes), r)),
                    _id_col(sc, modality): genes,
                    **{
                        k: arm[k]
                        for k in (
                            "prop_ref",
                            "mean_ref",
                            "median_auroc",
                            "min_auroc",
                            "mean_auroc",
                            "max_auroc",
                        )
                    },
                    "worst_rival": names.gather(rivals[arm["worst_comparison"]]),
                    "min_rank": arm["min_rank"].astype(np.int32),
                    **{
                        k: arm[k]
                        for k in ("simes_p", "simes_fdr", "max_p", "max_p_fdr")
                    },
                }
            )
        )
        n_rivals = len(rivals)
        comparisons.append(
            pl.DataFrame(
                {
                    "ref_grp": names.gather(np.full(n_rivals * len(genes), r)),
                    "rival_grp": names.gather(np.repeat(rivals, len(genes))),
                    _id_col(sc, modality): genes.gather(np.tile(gene_row, n_rivals)),
                    "auroc": arm["auroc"].ravel(),
                    "lfc": arm["lfc"].ravel(),
                    "prop_ref": np.tile(arm["prop_ref"], n_rivals),
                    "prop_rival": arm["prop_other"].ravel(),
                    "mean_ref": np.tile(arm["mean_ref"], n_rivals),
                    "mean_rival": arm["mean_other"].ravel(),
                    "z_scores": arm["z_scores"].ravel(),
                    "p_values": arm["p_values"].ravel(),
                    "fdr": arm["fdr"].ravel(),
                }
            )
        )
    return ScSpecificMarkers(
        summary=pl.concat(summaries),
        per_comparison=pl.concat(comparisons),
        params={
            "method": method,
            "alternative": alternative,
            "min_prop": min_prop,
            "tie_correct": tie_correct,
            "column_of_interest": column_of_interest,
            "reference_group": reference_group,
        },
    )


@beartype(conf=_CONF)
def get_marker_summary(x: ScSpecificMarkers) -> pl.DataFrame:
    """The per-gene summaries across every rival.

    Args:
        x: The marker result.

    Returns:
        A copy of the summary table.
    """
    return x.summary.clone()


@beartype(conf=_CONF)
def get_marker_comparisons(x: ScSpecificMarkers) -> pl.DataFrame:
    """The per-rival statistics.

    Args:
        x: The marker result.

    Returns:
        A copy of the per-comparison table.
    """
    return x.per_comparison.clone()


##############
# Pseudobulk #
##############


@beartype(conf=_CONF)
def get_pseudobulked(
    sc: ScOrScSubset,
    cell_list: Mapping[str, Selection],
    *,
    return_format: Literal["dense", "sparse"] = "dense",
    assay: Literal["raw", "norm"] = "raw",
    modality: DeModality = "rna",
    verbose: Verbose = True,
) -> PseudoBulked:
    """Pseudobulk groups of cells.

    Args:
        sc: The experiment.
        cell_list: Pseudobulk sample name to its 0-based cell indices or ids.
        return_format: A dense array or a CSR matrix.
        assay: `"raw"` sums the raw counts, `"norm"` averages the normalised
            counts over the group, zeros included.
        modality: `"rna"`, or `"atac"` for the peaks or tiles of a
            `SingleCellsMultiModal`; `gene_ids` then holds peak ids.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail where the
            method has it.

    Returns:
        The `PseudoBulked`, samples in `cell_list` order.

    Raises:
        ValueError: If a group matches no cell.

    Examples:
        >>> obs = sc.obs(filtered=True)
        >>> cell_list = {
        ...     s: obs.filter(obs["sample_id"] == s)["cell_id"].to_list()
        ...     for s in obs["sample_id"].unique().sort()
        ... }
        >>> pb = bv.de.get_pseudobulked(sc, cell_list, return_format="sparse")
    """
    groups = [sc._resolve_cells(cells) for cells in cell_list.values()]
    if any(len(g) == 0 for g in groups):
        raise ValueError(
            "Some of the elements in your cell_list could not be matched to any "
            "cell index. Please check your inputs!"
        )
    cells_path, _, ids = _de_store(sc, modality)
    res = _bixverse.pseudobulk(
        cells_path, groups, assay, return_format == "sparse", verbose
    )
    if return_format == "sparse":
        data, indices, indptr = res
        counts: np.ndarray | CsrMatrix = CsrMatrix(
            data.astype(np.float32), indices, indptr, (len(groups), len(ids))
        )
    else:
        counts = res
    return PseudoBulked(counts=counts, samples=tuple(cell_list), gene_ids=ids)


@beartype(conf=_CONF)
def run_edger_ql(
    counts: np.ndarray,
    design: np.ndarray | pl.DataFrame,
    feature_ids: Sequence[str] | np.ndarray,
    *,
    coef: Coef | None = None,
    contrast: np.ndarray | Sequence[float] | None = None,
    edger_params: EdgerQlParams | None = None,
) -> pl.DataFrame:
    """edgeR's quasi-likelihood chain.

    `filterByExpr`, `calcNormFactors`, `glmQLFit` and `glmQLFTest`, via
    `edge-rs`. The rows do not have to be genes: Milo tests neighbourhoods
    through here with `filter=False`.

    Args:
        counts: `(n_features, n_samples)` raw counts.
        design: `(n_samples, n_coef)` design with an intercept, at least two
            columns. A frame's column names can be used in `coef`.
        feature_ids: One id per row of `counts`.
        coef: 0-based design column(s) or names to drop from the null model.
            `None` tests the last column.
        contrast: Weights over the design columns, a vector or an
            `(n_coef, n_contrasts)` matrix. Exclusive with `coef`.
        edger_params: The parameters. `None` uses the defaults.

    Returns:
        `feature_id`, `log_fc` (log2), `log_cpm`, `f_stat`, `p_value` and
        `fdr`, one row per feature that survived the filters.

    Raises:
        ValueError: On a design with fewer than two columns or a row count
            that does not match, negative counts, or both `coef` and
            `contrast`.

    References:
        Chen, Lun and Smyth, F1000Research, 2016.

    Examples:
        >>> pb = bv.de.get_pseudobulked(sc, cell_list)
        >>> res = bv.de.run_edger_ql(pb.counts.T, design, pb.gene_ids, coef="stim")
    """
    params = edger_params or EdgerQlParams()
    mm, names = _design_array(design)
    counts = np.ascontiguousarray(counts, dtype=np.float64)
    if mm.shape[1] < 2:
        raise ValueError(
            "The design needs at least two columns: the null model has to retain one."
        )
    if mm.shape[0] != counts.shape[1]:
        raise ValueError(
            f"The design has {mm.shape[0]} rows against {counts.shape[1]} samples "
            "in the counts."
        )
    if len(feature_ids) != counts.shape[0]:
        raise ValueError("feature_ids needs one id per row of the counts.")
    if (counts < 0).any():
        raise ValueError("`counts` holds negative values. This wants raw counts.")
    coefs, c = _tested(names, mm.shape[1], coef, contrast)
    res = _bixverse.edger_ql(
        counts,
        mm,
        to_rust(params),
        coefs,
        None if c is None else c.ravel(order="F").tolist(),
        1 if c is None else c.shape[1],
    )
    return pl.DataFrame(
        {
            "feature_id": np.asarray(feature_ids, dtype=object)[
                res["features_to_keep"]
            ].astype(str),
            "log_fc": res["log_fc"],
            "log_cpm": res["log_cpm"],
            "f_stat": res["f_stat"],
            "p_value": res["p_values"],
            "fdr": res["fdr"],
        }
    )


@beartype(conf=_CONF)
def pseudobulk_dge(
    sc: ScOrScSubset,
    cell_list: Mapping[str, Selection],
    design: np.ndarray | pl.DataFrame,
    *,
    coef: Coef | None = None,
    contrast: np.ndarray | Sequence[float] | None = None,
    edger_params: EdgerQlParams | None = None,
    modality: DeModality = "rna",
    verbose: Verbose = True,
) -> pl.DataFrame:
    """edgeR quasi-likelihood DGE on pseudobulked cells.

    Sums the raw counts per sample and runs `run_edger_ql` on the result.

    Args:
        sc: The experiment.
        cell_list: Pseudobulk sample name to its 0-based cell indices or ids.
            The rows of `design` follow this order.
        design: `(n_samples, n_coef)` design with an intercept.
        coef: See `run_edger_ql`.
        contrast: See `run_edger_ql`.
        edger_params: See `run_edger_ql`.
        modality: `"rna"`, or `"atac"` for differential accessibility on the
            peaks or tiles of a `SingleCellsMultiModal`.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail where the
            method has it.

    Returns:
        See `run_edger_ql`; `feature_id` holds the gene (or peak) ids.

    Raises:
        ValueError: If the design rows do not match the samples.

    References:
        Squair, et al., Nat Commun, 2021; Chen, Lun and Smyth, F1000Research,
        2016.

    Examples:
        >>> res = bv.de.pseudobulk_dge(sc, cell_list, design, coef="stim")
        >>> sig = res.filter(res["fdr"] < 0.05)
    """
    n_rows = design.height if isinstance(design, pl.DataFrame) else design.shape[0]
    if n_rows != len(cell_list):
        raise ValueError(
            f"The design has {n_rows} rows against {len(cell_list)} pseudo-bulk "
            "samples."
        )
    agg = get_pseudobulked(
        sc, cell_list, assay="raw", modality=modality, verbose=verbose
    )
    assert isinstance(agg.counts, np.ndarray)
    return run_edger_ql(
        agg.counts.T,
        design,
        agg.gene_ids,
        coef=coef,
        contrast=contrast,
        edger_params=edger_params,
    )


##########
# NEBULA #
##########


@beartype(conf=_CONF)
def nebula(
    sc: ScOrScSubset,
    subject_col: str,
    design: str,
    *,
    coef: int | str | None = None,
    contrast: np.ndarray | Sequence[float] | None = None,
    genes_to_use: Selection | None = None,
    cells_to_use: Selection | None = None,
    offset: np.ndarray | Sequence[float] | None = None,
    nebula_params: NebulaParams | None = None,
    verbose: Verbose = True,
) -> ScNebula:
    """NEBULA's negative binomial gamma mixed model.

    The variance splits into a subject-level random effect and a cell-level
    overdispersion, so the donor structure is modelled rather than ignored.
    Genes stream through in batches, which is exact. A fit takes milliseconds
    to seconds per gene, so restrict `genes_to_use` to the HVGs or a
    candidate set.

    Args:
        sc: The experiment.
        subject_col: obs column with the subject (donor), the random effect.
        design: Formula over obs, e.g. `"~ condition + age"`.
        coef: The coefficient the Wald test reports, a 0-based design column
            or its name. `None` takes the last column.
        contrast: One weight per design column. Exclusive with `coef`.
        genes_to_use: 0-based gene indices or ids. `None` fits every gene.
        cells_to_use: 0-based cell indices or ids to fit. `None` takes the kept
            cells; cells that are not kept warn and drop.
        offset: Strictly positive scaling per cell, aligned to the cells that
            survive the design. `None` uses the library sizes, scaled per subject
            when `nebula_params.norm_method` asks for it; the two cannot be
            combined.
        nebula_params: The parameters. `None` uses the defaults.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail where the
            method has it.

    Returns:
        The `ScNebula`.

    Raises:
        ValueError: On missing columns, no cells left, an id in `cells_to_use`
            that occurs more than once, both `coef` and `contrast`, a bad offset,
            or a last design term with one level and neither `coef` nor
            `contrast`.

    References:
        He, et al., Commun Biol, 2021.

    Examples:
        >>> bv.pp.find_hvg(sc, hvg_no=200)
        >>> hvgs = sc.gene_ids(sc.map.hvg)
        >>> res = bv.de.nebula(sc, "sample_id", "~ condition", genes_to_use=hvgs)
        >>> top = res.results.sort("p_value").head()
    """
    return _nebula(
        sc,
        subject_col,
        design,
        coef=coef,
        contrast=contrast,
        genes_to_use=genes_to_use,
        cells_to_use=cells_to_use,
        offset=offset,
        nebula_params=nebula_params,
        verbose=verbose,
        ext=_bixverse,
    )


@beartype(conf=_CONF)
def _nebula(
    sc: ScOrScSubset,
    subject_col: str,
    design: str,
    *,
    coef: int | str | None = None,
    contrast: np.ndarray | Sequence[float] | None = None,
    genes_to_use: Selection | None = None,
    cells_to_use: Selection | None = None,
    offset: np.ndarray | Sequence[float] | None = None,
    nebula_params: object = None,
    verbose: Verbose = True,
    ext: ModuleType,
) -> ScNebula:
    """The body of `nebula`, with the extension module `ext` supplied, so
    the GPU twin shares it. `nebula_params` is the CPU or the GPU bundle."""
    params = nebula_params or NebulaParams()
    terms = _formula_terms(design)
    needed = list(dict.fromkeys([*terms, subject_col]))
    _require_columns(sc, needed)
    obs = sc.obs(
        cols=list(dict.fromkeys(["cell_idx", "cell_id", *needed])), filtered=True
    )

    if cells_to_use is not None:
        wanted = np.unique(sc._resolve_cells(cells_to_use))
        keep = pl.Series(np.isin(obs["cell_idx"].to_numpy(), wanted))
        if not keep.any():
            raise ValueError("None of the cells_to_use are kept cells.")
        n_dropped = len(wanted) - int(keep.sum())
        if n_dropped > 0:
            warnings.warn(
                f"{n_dropped} of the cells_to_use are not kept and are ignored.",
                stacklevel=2,
            )
        obs = obs.filter(keep)

    # NaN is a missing value: the null checks then see it
    obs = obs.with_columns(pl.col(pl.Float32, pl.Float64).fill_nan(None))
    complete = obs.select(pl.all_horizontal(pl.col(needed).is_not_null())).to_series()
    if not complete.all():
        warnings.warn(
            f"Dropping {int((~complete).sum())} cell(s) with a missing design or "
            "subject value.",
            stacklevel=2,
        )
        obs = obs.filter(complete)
    if obs.height == 0:
        raise ValueError(
            "No cells left after dropping missing design or subject values."
        )

    mm, names = _model_matrix(obs, design, tests_last=coef is None and contrast is None)
    subject_codes, subjects = _factor_codes(
        _as_character(obs[subject_col]), subject_col
    )
    if coef is not None and contrast is not None:
        raise ValueError("Supply either `coef` or `contrast`, not both.")
    tested: dict[str, object]
    if contrast is not None:
        c = np.asarray(contrast, dtype=np.float64)
        if c.shape != (mm.shape[1],) or not np.isfinite(c).all():
            raise ValueError(f"The contrast needs {mm.shape[1]} finite weights.")
        tested = {"contrast": c.tolist()}
        label = "contrast"
    else:
        pos = _coef_positions(
            mm.shape[1] - 1 if coef is None else coef, names, mm.shape[1]
        )[0]
        tested = {"coef": pos}
        label = names[pos]

    cells = np.ascontiguousarray(obs["cell_idx"].to_numpy(), dtype=np.uint32)
    off = None
    if offset is not None:
        off = np.ascontiguousarray(offset, dtype=np.float64)
        if off.shape != (len(cells),) or not (off >= DOUBLE_EPS).all():
            raise ValueError(
                f"offset needs {len(cells)} values, each at least {DOUBLE_EPS}."
            )
    subject_ids = np.zeros(sc.dims[0], dtype=np.uint32)
    subject_ids[cells] = subject_codes
    genes = (
        np.arange(sc.n_genes, dtype=np.uint32)
        if genes_to_use is None
        else sc._resolve_genes(genes_to_use)
    )

    res = ext.nebula(
        str(sc.genes_path),
        str(sc.cells_path),
        cells,
        genes,
        subject_ids,
        mm,
        {**to_rust(params), **tested},
        off,
        verbose,
    )
    gene_ids = sc.gene_ids(res["gene_idx"]).astype(str)
    results = pl.DataFrame(
        {
            "gene_id": gene_ids,
            "log_fc": res["log_fc"],
            "effect_se": res["effect_se"],
            "z": res["z"],
            "p_value": res["p_values"],
            "fdr": res["fdr"],
            "subject_overdispersion": res["subject_overdispersion"],
            "cell_overdispersion": res["cell_overdispersion"],
            "convergence": res["convergence"],
            "sigma_at_bound": res["sigma_at_bound"],
        }
    )
    if res["cell_overdispersion_shrunk"] is not None:
        results = results.with_columns(
            cell_overdispersion_shrunk=pl.Series(res["cell_overdispersion_shrunk"])
        )

    def by_gene(mat: np.ndarray) -> pl.DataFrame:
        return pl.DataFrame(
            {"gene_id": gene_ids, **{n: mat[:, j] for j, n in enumerate(names)}}
        )

    return ScNebula(
        results=results,
        coefficients=by_gene(res["coefficients"]),
        se=by_gene(res["se"]),
        params={
            "subject_col": subject_col,
            "design": design,
            "tested": label,
            "n_cells": len(cells),
            "n_subjects": len(subjects),
            "n_genes_requested": len(genes),
            "nebula_params": params,
        },
    )


########
# Milo #
########


@beartype(conf=_CONF)
def _nhood_csr(i: np.ndarray, j: np.ndarray, n_cells: int, n_nhoods: int) -> CsrMatrix:
    """The membership COO as a cells x neighbourhoods CSR, entries sorted."""
    order = np.lexsort((j, i))
    indptr = np.zeros(n_cells + 1, dtype=np.int64)
    np.cumsum(np.bincount(i, minlength=n_cells), out=indptr[1:])
    return CsrMatrix(
        np.ones(len(i), dtype=np.float32),
        np.ascontiguousarray(j[order], dtype=np.uint32),
        indptr,
        (n_cells, n_nhoods),
    )


@beartype(conf=_CONF)
def _sample_design(
    x: MiloR,
    design: str,
    design_df: pl.DataFrame,
    sample_col: str,
    tests_last: bool,
) -> tuple[np.ndarray, list[str]]:
    """The design over the samples of `x`, rows in `x.samples` order.

    Raises:
        ValueError: If the design rows and the samples do not match.
    """
    rows = _as_character(design_df[sample_col]).to_list()
    if len(rows) != len(x.samples):
        raise ValueError(
            f"Design matrix ({len(rows)}) and sample counts ({len(x.samples)}) "
            "dimensions don't match."
        )
    if rows != list(x.samples) and not set(x.samples) <= set(rows):
        raise ValueError("Sample names in counts and design matrix don't match.")
    mm, names = _model_matrix(design_df, design, tests_last=tests_last)
    if rows != list(x.samples):
        warnings.warn("Reordering design matrix to match sample counts.", stacklevel=2)
        mm = mm[[rows.index(s) for s in x.samples]]
    return np.ascontiguousarray(mm), names


@beartype(conf=_CONF)
def _milo_arrays(x: MiloR) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The membership as COO rows and columns, neighbourhood-major as Rust
    builds it, and the index cells, all `uint32`."""
    rows = np.repeat(
        np.arange(x.nhoods.shape[0], dtype=np.uint32),
        np.diff(x.nhoods.indptr).astype(np.int64),
    )
    cols = np.asarray(x.nhoods.indices, dtype=np.uint32)
    order = np.lexsort((rows, cols))
    return (
        np.ascontiguousarray(rows[order]),
        np.ascontiguousarray(cols[order]),
        np.ascontiguousarray(get_index_cells(x), dtype=np.uint32),
    )


@beartype(conf=_CONF)
def _milo_store_axis(x: MiloR) -> tuple[np.ndarray, np.ndarray]:
    """The store cell and the sample code of each membership row.

    Raises:
        ValueError: If `x` predates the fields, i.e. was not built by this
            version.
    """
    cells, codes = x.params.get("cell_idx"), x.params.get("sample_codes")
    if not isinstance(cells, np.ndarray) or not isinstance(codes, np.ndarray):
        raise ValueError("Rebuild the MiloR with get_milor_abundances().")
    return cells, np.ascontiguousarray(codes, dtype=np.uint32)


@beartype(conf=_CONF)
def get_milor_abundances(
    sc: SingleCells,
    sample_id_col: str,
    *,
    embd_to_use: str = "pca",
    no_embd_to_use: int | None = None,
    milor_params: MiloRParams | None = None,
    order: NhoodOrder = "first",
    seed: int = 42,
    verbose: Verbose = True,
) -> MiloR | None:
    """Milo neighbourhoods and their cell counts per sample.

    Samples a share of the cells, moves each towards the median of its kNN
    neighbourhood, and counts the cells of every sample in the neighbourhood
    of each refined index. Test them with `test_nhoods`, or their expression
    with `de_nhoods`.

    `order="second"` grows each neighbourhood to every cell within two edges
    of its index on the symmetrised kNN graph, as MiloDE does: bigger and more
    overlapping neighbourhoods, so more cells per sample for the expression
    tests. The index cells and their k-distances are the same under either
    order.

    Args:
        sc: The experiment, with an embedding and the kNN built on it.
        sample_id_col: obs column with the sample per cell.
        embd_to_use: The embedding the kNN was built on.
        no_embd_to_use: Leading embedding dimensions to use. `None` for all.
        milor_params: The parameters. `None` uses the defaults; a `k_refine`
            above the embedding width is lowered to it with a warning.
        order: `"first"` (Milo) or `"second"` (MiloDE) order neighbourhoods.
        seed: Seed.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail where the
            method has it.

    Returns:
        The `MiloR`, or `None` with a warning if there is no kNN.

    Raises:
        ValueError: If the embedding is missing, it or the kNN is stale, or a
            kept cell has no sample.

    References:
        Dann, et al., Nat Biotechnol, 2022; Missarova, et al., Genome Biol,
        2024.

    Examples:
        >>> params = bv.de.MiloRParams(prop=0.1)
        >>> milo = bv.de.get_milor_abundances(sc, "sample_id", milor_params=params)
        >>> milo_de = bv.de.get_milor_abundances(sc, "sample_id", order="second")
    """
    params = milor_params or MiloRParams()
    _hard_state(sc, [embd_to_use, "knn"])
    obs = _obs_aligned(sc, [sample_id_col])
    if sample_id_col not in obs.columns:
        raise ValueError(f"Column '{sample_id_col}' not found in the obs table.")
    n_missing = obs[sample_id_col].null_count()
    if n_missing:
        raise ValueError(
            f"Column '{sample_id_col}' holds {n_missing} missing value(s). Every "
            "cell needs a sample."
        )
    codes, samples = _factor_codes(obs[sample_id_col], sample_id_col)

    embd = _embedding(sc, embd_to_use)
    if embd is None:
        raise ValueError(f"No embedding '{embd_to_use}' found.")
    embd = _first_dims(embd, no_embd_to_use)
    knn = sc.cache.knn
    if knn is None:
        warnings.warn(
            "No kNN data could be found on the object. Please run "
            "find_neighbours(). Returning None.",
            stacklevel=2,
        )
        return None
    if params.k_refine > embd.shape[1]:
        warnings.warn(
            "You chose a k refinement larger than the number of features in the "
            "embedding. Will change to the embedding width.",
            stacklevel=2,
        )
        params = dataclasses.replace(params, k_refine=embd.shape[1])

    res = _bixverse.milor_nhoods(
        embd, knn.indices, codes, len(samples), to_rust(params), order, seed, verbose
    )
    n_nhoods = len(res["index_cell"])
    return MiloR(
        nhoods=_nhood_csr(res["nhoods_i"], res["nhoods_j"], res["n_cells"], n_nhoods),
        sample_counts=res["sample_counts"],
        samples=tuple(samples),
        spatial_dist=res["kth_distances"],
        nhood_overlap=res["nhood_overlap"],
        params={
            **to_rust(params),
            "used_emb": embd_to_use,
            "no_embd_to_use": no_embd_to_use,
            "order": order,
            "index_cell": res["index_cell"],
            "cell_idx": np.ascontiguousarray(obs["cell_idx"], dtype=np.uint32),
            "sample_codes": codes,
        },
    )


@beartype(conf=_CONF)
def test_nhoods(
    x: MiloR,
    design: str,
    design_df: pl.DataFrame,
    *,
    sample_col: str = "sample_id",
    coef: Coef | None = None,
    contrast: np.ndarray | Sequence[float] | None = None,
    norm_method: MiloNorm = "TMM",
    min_mean: float = 0.0,
    robust: bool = True,
    legacy: bool = True,
    fdr_weighting: FdrWeighting = "k-distance",
    lfc: float = 0.0,
    upshot: bool = True,
) -> MiloR:
    """Differential abundance of the neighbourhoods.

    edgeR's quasi-likelihood test on the neighbourhood counts, with Milo's
    spatial FDR on top. `filterByExpr` stays off, it means nothing for a
    neighbourhood; use `min_mean` to drop sparse ones.

    Args:
        x: The `MiloR`.
        design: Formula over `design_df`, e.g. `"~ condition"`.
        design_df: One row per sample.
        sample_col: The `design_df` column with the sample names.
        coef: See `run_edger_ql`.
        contrast: See `run_edger_ql`.
        norm_method: Library size normalisation; Milo's `"logMS"` leaves every
            factor at one.
        min_mean: Neighbourhoods with a lower mean count are dropped.
        robust: Robust estimation of the quasi-likelihood dispersion.
        legacy: edgeR's pre-4.0 pipeline, which is what Milo itself runs.
        fdr_weighting: Spatial FDR weights: the k-th neighbour distance, the
            overlap with other neighbourhoods, or none.
        lfc: Log2 fold-change threshold of the test, see `EdgerQlParams`.
        upshot: Under a threshold, UPSHOT rather than TREAT.

    Returns:
        A new `MiloR` with `nhoods_info`: `Nhood` (0-based), `logFC`,
        `logCPM`, `F`, `PValue`, `FDR` and `SpatialFDR`.

    Raises:
        ValueError: If the design rows and the samples do not match, or the last
            design term has one level and neither `coef` nor `contrast` is given.

    References:
        Dann, et al., Nat Biotechnol, 2022; Chen, Lun and Smyth,
        F1000Research, 2016.

    Examples:
        >>> cols = sc.obs().select("sample_id", "condition")
        >>> design_df = cols.unique().sort("sample_id")
        >>> milo = bv.de.test_nhoods(milo, "~ condition", design_df)
    """
    check_range("min_mean", min_mean, 0, None, False, True)
    mm, names = _sample_design(
        x, design, design_df, sample_col, coef is None and contrast is None
    )
    params = EdgerQlParams(
        norm_method="none" if norm_method == "logMS" else norm_method,
        filter=False,
        min_mean=min_mean,
        robust=robust,
        legacy=legacy,
        lfc=lfc,
        upshot=upshot,
    )
    n_nhoods = x.sample_counts.shape[0]
    res = run_edger_ql(
        x.sample_counts,
        pl.DataFrame(mm, schema=names, orient="row"),
        [str(i) for i in range(n_nhoods)],
        coef=coef,
        contrast=contrast,
        edger_params=params,
    )
    nhood = res["feature_id"].cast(pl.Int64)
    match fdr_weighting:
        case "k-distance":
            connectivity: np.ndarray | None = x.spatial_dist[nhood.to_numpy()]
        case "graph-overlap":
            connectivity = x.nhood_overlap[nhood.to_numpy()]
        case "none":
            connectivity = None
        case _:
            raise ValueError(f"Unknown fdr_weighting {fdr_weighting!r}.")
    p_values = res["p_value"].to_numpy()
    spatial = (
        pl.Series("SpatialFDR", [None] * res.height, dtype=pl.Float64)
        if connectivity is None
        else pl.Series(
            "SpatialFDR",
            _bixverse.spatial_fdr(
                np.ascontiguousarray(p_values, dtype=np.float64),
                np.ascontiguousarray(connectivity, dtype=np.float64),
            ),
        )
    )
    info = pl.DataFrame(
        {
            "Nhood": nhood,
            "logFC": res["log_fc"],
            "logCPM": res["log_cpm"],
            "F": res["f_stat"],
            "PValue": res["p_value"],
            "FDR": res["fdr"],
            "SpatialFDR": spatial,
        }
    )
    # a new test invalidates any grouping built on the previous statistics
    params = {k: v for k, v in x.params.items() if k != "nhood_groups"}
    return dataclasses.replace(x, nhoods_info=info, params=params)


@beartype(conf=_CONF)
def add_nhoods_info(
    x: MiloR, cell_info: Sequence[str] | np.ndarray | pl.Series
) -> MiloR:
    """The majority cell type of each neighbourhood.

    Adds `majority_celltype` (ties go to the first label in sorted order) and
    `majority_prop` to `nhoods_info`.

    Args:
        x: A tested `MiloR`.
        cell_info: One label per row of `nhoods`, i.e. per kept cell.

    Returns:
        A new `MiloR`, or `x` with a warning if it was not tested yet.

    Raises:
        ValueError: If `cell_info` does not have one label per cell.

    Examples:
        >>> milo = bv.de.add_nhoods_info(milo, sc.obs(filtered=True)["cell_grp"])
    """
    if x.nhoods_info is None:
        warnings.warn(
            "No neighbourhood information found. Did you run test_nhoods() on the "
            "object? Returning object as is.",
            stacklevel=2,
        )
        return x
    labels = pl.Series(cell_info, dtype=pl.String)
    n_cells = x.nhoods.shape[0]
    if len(labels) != n_cells:
        raise ValueError(
            f"Length of cell_info ({len(labels)}) doesn't match number of cells in "
            f"nhoods ({n_cells})"
        )
    rows = np.repeat(np.arange(n_cells), np.diff(x.nhoods.indptr).astype(np.int64))
    counts = (
        pl.DataFrame({"Nhood": x.nhoods.indices.astype(np.int64), "ct": labels[rows]})
        .group_by("Nhood", "ct")
        .len()
    )
    majority = (
        counts.sort(["Nhood", "len", "ct"], descending=[False, True, False])
        .group_by("Nhood", maintain_order=True)
        .agg(
            majority_celltype=pl.col("ct").first(),
            majority_prop=pl.col("len").first() / pl.col("len").sum(),
        )
    )
    info = x.nhoods_info.drop(
        [
            c
            for c in ("majority_celltype", "majority_prop")
            if c in x.nhoods_info.columns
        ]
    ).join(majority, on="Nhood", how="left", maintain_order="left")
    return dataclasses.replace(x, nhoods_info=info)


@beartype(conf=_CONF)
def get_differential_abundance_res(x: MiloR) -> pl.DataFrame | None:
    """The differential abundance table; warns and returns `None` if untested.

    Args:
        x: The Milo result.

    Returns:
        The neighbourhood table, or `None` before `test_nhoods()`.
    """
    if x.nhoods_info is None:
        warnings.warn(
            "No differential abundance results found in x. Did you run "
            "test_nhoods()? Returning None.",
            stacklevel=2,
        )
    return x.nhoods_info


@beartype(conf=_CONF)
def get_index_cells(x: MiloR) -> np.ndarray:
    """The neighbourhood index cells, 0-based positions among the kept cells.

    Args:
        x: The Milo result.

    Returns:
        The index cell positions.
    """
    index_cell = x.params["index_cell"]
    assert isinstance(index_cell, np.ndarray)
    return index_cell


@beartype(conf=_CONF)
def get_params(x: MiloR | ScNebula) -> dict[str, object]:
    """The parameters of the run.

    Args:
        x: The Milo or NEBULA result.

    Returns:
        A copy of the parameters.
    """
    return dict(x.params)


@beartype(conf=_CONF)
def filter_nhoods(x: MiloR) -> np.ndarray:
    """A redundancy-free subset of the neighbourhoods.

    A greedy set cover: each round keeps the neighbourhood covering the most
    still uncovered cells, ties to the lowest index, until every cell in a
    neighbourhood is covered. MiloDE runs this before `de_nhoods` to spend its
    fits on neighbourhoods that add cells. The tie handling differs from
    RcppGreedySetCover, so tied inputs can keep a different cover.

    Args:
        x: The `MiloR`.

    Returns:
        The kept `Nhood` indices, ascending.

    References:
        Missarova, et al., Genome Biol, 2024.

    Examples:
        >>> keep = bv.de.filter_nhoods(milo)
        >>> res = bv.de.de_nhoods(sc, milo, "~ condition", design_df, nhoods=keep)
    """
    rows, cols, index_cell = _milo_arrays(x)
    return _bixverse.milo_filter_nhoods(rows, cols, index_cell, x.nhoods.shape[0])


@beartype(conf=_CONF)
def _da_stats(x: MiloR) -> tuple[np.ndarray, np.ndarray]:
    """`logFC` and `SpatialFDR` in neighbourhood order, NaN where untested.

    Raises:
        ValueError: If `x` was not tested or its spatial FDR is off.
    """
    info = x.nhoods_info
    if info is None:
        raise ValueError("Run test_nhoods() first.")
    if info["SpatialFDR"].null_count() == info.height:
        raise ValueError(
            "The neighbourhoods have no spatial FDR; run test_nhoods() with a "
            "`fdr_weighting` other than 'none'."
        )
    n_nhoods = x.nhoods.shape[1]
    nhood = info["Nhood"].to_numpy()
    log_fc = np.full(n_nhoods, np.nan)
    spatial = np.full(n_nhoods, np.nan)
    log_fc[nhood] = info["logFC"].to_numpy()
    spatial[nhood] = info["SpatialFDR"].fill_null(np.nan).to_numpy()
    return log_fc, spatial


@beartype(conf=_CONF)
def group_nhoods(
    x: MiloR,
    *,
    da_fdr: float = 0.1,
    min_overlap: int = 1,
    max_lfc_delta: float | None = None,
    seed: int = 42,
) -> MiloR:
    """Group differentially abundant neighbourhoods into communities.

    miloR's `groupNhoods`: neighbourhoods with a spatial FDR below `da_fdr`
    and a non-zero fold change are linked when they share at least
    `min_overlap` cells and change in the same direction, and seeded Louvain
    splits that graph. A significant neighbourhood with no such link is a
    group of its own; the rest stay unassigned and cannot bridge two groups.

    Args:
        x: A tested `MiloR`.
        da_fdr: Spatial FDR cut-off, exclusive.
        min_overlap: Cells two neighbourhoods have to share for a link.
        max_lfc_delta: Largest absolute log fold change difference along a
            link. `None` for no limit.
        seed: Louvain seed.

    Returns:
        A new `MiloR` whose `nhoods_info` gains `NhoodGroup` (0-based, null
        where unassigned) and whose `params` record the settings, so the group
        tests rebuild the same groups.

    Raises:
        ValueError: If `x` was not tested or has no spatial FDR.

    References:
        Dann, et al., Nat Biotechnol, 2022.

    Examples:
        >>> milo = bv.de.test_nhoods(milo, "~ condition", design_df)
        >>> milo = bv.de.group_nhoods(milo, da_fdr=0.1)
        >>> milo.nhoods_info.group_by("NhoodGroup").len()
    """
    check_range("da_fdr", da_fdr, 0, 1, False, False)
    check_range("min_overlap", min_overlap, 1, None, False, True)
    check_range("max_lfc_delta", max_lfc_delta, 0, None, False, True)
    log_fc, spatial = _da_stats(x)
    rows, cols, index_cell = _milo_arrays(x)
    groups = _bixverse.milo_group_nhoods(
        rows,
        cols,
        index_cell,
        x.nhoods.shape[0],
        log_fc,
        spatial,
        da_fdr,
        min_overlap,
        max_lfc_delta,
        seed,
    )
    assert x.nhoods_info is not None
    labels = groups[x.nhoods_info["Nhood"].to_numpy()]
    info = x.nhoods_info.drop("NhoodGroup", strict=False).with_columns(
        pl.Series("NhoodGroup", labels).scatter(np.flatnonzero(labels < 0), None)
    )
    grouping = {
        "da_fdr": da_fdr,
        "min_overlap": min_overlap,
        "max_lfc_delta": max_lfc_delta,
        "seed": seed,
    }
    return dataclasses.replace(
        x, nhoods_info=info, params={**x.params, "nhood_groups": grouping}
    )


@beartype(conf=_CONF)
def _group_dge(
    sc: SingleCells,
    x: MiloR,
    group: int,
    *,
    baseline: int | None,
    design: np.ndarray | None,
    tested: tuple[list[int] | None, np.ndarray | None],
    genes_to_use: Selection | None,
    edger_params: EdgerQlParams | None,
    verbose: Verbose,
) -> pl.DataFrame:
    """The body of the two neighbourhood group tests.

    Raises:
        ValueError: If `group_nhoods` has not run on `x`.
    """
    grouping = x.params.get("nhood_groups")
    if not isinstance(grouping, dict):
        raise ValueError("Run group_nhoods() first.")
    log_fc, spatial = _da_stats(x)
    rows, cols, index_cell = _milo_arrays(x)
    cells, codes = _milo_store_axis(x)
    genes = (
        np.arange(sc.n_genes, dtype=np.uint32)
        if genes_to_use is None
        else sc._resolve_genes(genes_to_use)
    )
    coefs, c = tested
    res = _bixverse.milo_group_dge(
        str(sc.genes_path),
        cells,
        rows,
        cols,
        index_cell,
        log_fc,
        spatial,
        grouping["da_fdr"],
        grouping["min_overlap"],
        grouping["max_lfc_delta"],
        grouping["seed"],
        genes,
        group,
        codes,
        to_rust(edger_params or EdgerQlParams()),
        baseline,
        design,
        coefs,
        None if c is None else c.ravel(order="F").tolist(),
        1 if c is None else c.shape[1],
        verbose,
    )
    return pl.DataFrame(
        {
            "gene_id": sc.gene_ids(genes[res["features_to_keep"]]).astype(str),
            "log_fc": res["log_fc"],
            "log_cpm": res["log_cpm"],
            "f_stat": res["f_stat"],
            "p_value": res["p_values"],
            "fdr": res["fdr"],
        }
    )


@beartype(conf=_CONF)
def find_nhood_group_markers(
    sc: SingleCells,
    x: MiloR,
    group: int,
    *,
    baseline: int | None = None,
    genes_to_use: Selection | None = None,
    edger_params: EdgerQlParams | None = None,
    verbose: Verbose = True,
) -> pl.DataFrame:
    """Marker genes of one neighbourhood group, replicated by sample.

    miloR's `findNhoodGroupMarkers`. Within each sample the group's exclusive
    cells are summed against those of `baseline`, or of every other group,
    and edgeR's QL test runs with a fixed effect per sample, so sample-level
    covariates are absorbed. Cells in more than one group sit on neither
    side, and only samples with cells on both sides count. Positive fold
    changes favour `group`. The groups came from DA on the same data, so read
    the p-values as exploratory.

    Args:
        sc: The experiment `x` was built on.
        x: A `MiloR` after `group_nhoods`.
        group: The `NhoodGroup` to test.
        baseline: The reference `NhoodGroup`. `None` pools the other groups.
        genes_to_use: Genes to test. `None` for all.
        edger_params: See `run_edger_ql`. `None` uses the defaults.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail
            where the method has it.

    Returns:
        See `run_edger_ql`, with `gene_id`.

    Raises:
        ValueError: If `group_nhoods` has not run.
        BixverseError: If the group does not exist or fewer than two samples
            have cells on both sides.

    References:
        Dann, et al., Nat Biotechnol, 2022.

    Examples:
        >>> markers = bv.de.find_nhood_group_markers(sc, milo, 0)
    """
    return _group_dge(
        sc,
        x,
        group,
        baseline=baseline,
        design=None,
        tested=(None, None),
        genes_to_use=genes_to_use,
        edger_params=edger_params,
        verbose=verbose,
    )


@beartype(conf=_CONF)
def test_nhood_group_dge(
    sc: SingleCells,
    x: MiloR,
    group: int,
    design: str,
    design_df: pl.DataFrame,
    *,
    sample_col: str = "sample_id",
    coef: Coef | None = None,
    contrast: np.ndarray | Sequence[float] | None = None,
    genes_to_use: Selection | None = None,
    edger_params: EdgerQlParams | None = None,
    verbose: Verbose = True,
) -> pl.DataFrame:
    """Differential expression between samples within one neighbourhood group.

    The cells of the group are pseudobulked per sample and edgeR's QL test
    runs on the design, samples without cells in the group dropped. Put
    blocking terms in the design. The groups came from DA on the same data,
    so read the p-values as exploratory.

    Args:
        sc: The experiment `x` was built on.
        x: A `MiloR` after `group_nhoods`.
        group: The `NhoodGroup` to test.
        design: Formula over `design_df`, e.g. `"~ condition"`.
        design_df: One row per sample.
        sample_col: The `design_df` column with the sample names.
        coef: See `run_edger_ql`.
        contrast: See `run_edger_ql`.
        genes_to_use: Genes to test. `None` for all.
        edger_params: See `run_edger_ql`. `None` uses the defaults.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail
            where the method has it.

    Returns:
        See `run_edger_ql`, with `gene_id`.

    Raises:
        ValueError: If `group_nhoods` has not run, the design rows and the
            samples do not match, or the last design term has one level and
            neither `coef` nor `contrast` is given.
        BixverseError: If the group does not exist or too few samples are
            left for residual degrees of freedom.

    References:
        Dann, et al., Nat Biotechnol, 2022.

    Examples:
        >>> res = bv.de.test_nhood_group_dge(sc, milo, 0, "~ condition", design_df)
    """
    mm, names = _sample_design(
        x, design, design_df, sample_col, coef is None and contrast is None
    )
    return _group_dge(
        sc,
        x,
        group,
        baseline=None,
        design=mm,
        tested=_tested(names, mm.shape[1], coef, contrast),
        genes_to_use=genes_to_use,
        edger_params=edger_params,
        verbose=verbose,
    )


@beartype(conf=_CONF)
def de_nhoods(
    sc: SingleCells,
    x: MiloR,
    design: str,
    design_df: pl.DataFrame,
    *,
    sample_col: str = "sample_id",
    nhoods: np.ndarray | Sequence[int] | None = None,
    coef: Coef | None = None,
    contrast: np.ndarray | Sequence[float] | None = None,
    genes_to_use: Selection | None = None,
    min_cells_per_sample: int = 3,
    min_count: float = 3.0,
    edger_params: EdgerQlParams | None = None,
) -> MiloDe:
    """MiloDE: differential expression within each neighbourhood.

    For every neighbourhood the cells are pseudobulked per sample, samples
    with fewer than `min_cells_per_sample` cells dropped, and edgeR's QL test
    runs on what is left (after `estimateDisp`, as MiloDE's reference call
    does). `filterByExpr` treats each sample as its own group. Every gene gets
    a BH correction within its neighbourhood and a spatial FDR across the
    neighbourhoods that tested it, weighted by their overlap. Build `x` with
    `order="second"` and thin it with `filter_nhoods` first, as MiloDE does.
    Fits run one neighbourhood at a time: hand `genes_to_use` a gene set on
    large data.

    Args:
        sc: The experiment `x` was built on.
        x: The `MiloR`.
        design: Formula over `design_df`, e.g. `"~ condition"`. Paired designs
            put the donor in here.
        design_df: One row per sample.
        sample_col: The `design_df` column with the sample names.
        nhoods: `Nhood` indices to test, e.g. from `filter_nhoods`. `None`
            for all.
        coef: See `run_edger_ql`.
        contrast: See `run_edger_ql`.
        genes_to_use: The genes, which are also the library sizes. `None` for
            all.
        min_cells_per_sample: Cells a sample needs in a neighbourhood to stay
            in its fit.
        min_count: `filterByExpr` minimum count. `0.0` turns the filter off.
        edger_params: The QL settings; `filter` and `min_mean` apply on top of
            `min_count`. `None` is `EdgerQlParams(robust=True)`, MiloDE's call.

    Returns:
        The `MiloDe`.

    Raises:
        ValueError: If the design rows and the samples do not match, the design
            is invalid, or the last design term has one level and neither `coef`
            nor `contrast` is given.

    References:
        Missarova, et al., Genome Biol, 2024.

    Examples:
        >>> milo = bv.de.get_milor_abundances(sc, "sample_id", order="second")
        >>> keep = bv.de.filter_nhoods(milo)
        >>> res = bv.de.de_nhoods(sc, milo, "~ condition", design_df, nhoods=keep)
        >>> res.results.filter(pl.col("SpatialFDR") < 0.1)
    """
    check_range("min_cells_per_sample", min_cells_per_sample, 1, None, False, True)
    check_range("min_count", min_count, 0, None, False, True)
    mm, names = _sample_design(
        x, design, design_df, sample_col, coef is None and contrast is None
    )
    coefs, c = _tested(names, mm.shape[1], coef, contrast)
    rows, cols, index_cell = _milo_arrays(x)
    cells, codes = _milo_store_axis(x)
    genes = (
        np.arange(sc.n_genes, dtype=np.uint32)
        if genes_to_use is None
        else sc._resolve_genes(genes_to_use)
    )
    res = _bixverse.milo_de(
        str(sc.cells_path),
        cells,
        rows,
        cols,
        index_cell,
        None if nhoods is None else np.ascontiguousarray(nhoods, dtype=np.uint32),
        genes,
        codes,
        mm,
        to_rust(edger_params or EdgerQlParams(robust=True)),
        min_cells_per_sample,
        min_count,
        coefs,
        None if c is None else c.ravel(order="F").tolist(),
        1 if c is None else c.shape[1],
    )
    results = pl.DataFrame(
        {
            "Nhood": res["gene_nhood"].astype(np.int64),
            "gene_id": sc.gene_ids(res["gene"]).astype(str),
            "logFC": res["log_fc"],
            "F": res["f_stat"],
            "PValue": res["p_values"],
            "FDR": res["fdr"],
            "SpatialFDR": res["spatial_fdr"],
        }
    )
    status = pl.DataFrame(
        {
            "Nhood": res["nhood"].astype(np.int64),
            "status": pl.Series(res["status"], dtype=pl.String),
            "n_samples": res["n_samples"].astype(np.int64),
        }
    )
    return MiloDe(results=results, nhoods=status)


###############
# Proportions #
###############


@beartype(conf=_CONF)
def test_proportions(
    sc: ScOrScSubset,
    sample_col: str,
    group_col: str,
    design: str,
    design_df: pl.DataFrame | None = None,
    *,
    denominator_col: str | None = None,
    coef: Coef | None = None,
    contrast: np.ndarray | Sequence[float] | None = None,
    lor: float = 0.0,
    upshot: bool = True,
    robust: bool = True,
    prior_count: float = 1.0,
) -> pl.DataFrame:
    """Differential abundance of cell populations between samples.

    edgeR's quasi-binomial test (`binQLFit`, `binQLFTest`): per sample, the
    cells of each `group_col` population out of the sample's total, with the
    samples as replicates. No normalisation, the totals are the binomial
    weights. The proportions are compositional: when one population grows
    the others shrink, so a hit is relative to the sample total.

    Args:
        sc: The experiment.
        sample_col: obs column with the sample per cell.
        group_col: obs column with the population per cell.
        design: Formula, e.g. `"~ condition"`.
        design_df: One row per sample with `sample_col`. `None` takes the
            design columns from obs, which then have to be constant within a
            sample.
        denominator_col: Column with the total per sample, e.g. every cell
            before QC. In `design_df` if given, else in obs (constant within a
            sample). `None` is the sum over the populations.
        coef: See `run_edger_ql`.
        contrast: See `run_edger_ql`.
        lor: Log2 odds-ratio threshold. `0.0` tests the point null.
        upshot: Under a threshold, UPSHOT (edgeR's default) rather than TREAT.
        robust: Robust empirical Bayes.
        prior_count: Shrinks the reported `log_or`; the test does not see it.

    Returns:
        One row per population: `group`, `log_or` (log2 odds ratio; one
        `log_or_<k>` per tested coefficient or contrast column when several),
        `prop` (cells of the population over all totals), `f_stat`,
        `p_value` and `fdr`.

    Raises:
        ValueError: On missing columns or values, design columns or a
            denominator that vary within a sample, a denominator below the
            cells counted, design rows that do not match the samples, or a last
            design term with one level and neither `coef` nor `contrast`.

    References:
        Chen and Smyth, edgeR 5.0 (`binQLFit`); McCarthy and Smyth,
        Bioinformatics, 2009.

    Examples:
        >>> res = bv.de.test_proportions(sc, "sample_id", "cell_type", "~ condition")
        >>> res.filter(pl.col("fdr") < 0.05)
    """
    check_range("lor", lor, 0, None, False, True)
    check_range("prior_count", prior_count, 0, None, False, True)
    from_obs = [] if design_df is not None else _formula_terms(design)
    if denominator_col is not None and (
        design_df is None or denominator_col not in design_df.columns
    ):
        from_obs.append(denominator_col)
    from_obs = list(dict.fromkeys(from_obs))
    _require_columns(sc, [sample_col, group_col, *from_obs])
    obs = _obs_aligned(sc, [sample_col, group_col, *from_obs])
    for col in (sample_col, group_col):
        if obs[col].null_count():
            raise ValueError(f"Column '{col}' holds missing values.")
    sample_codes, samples = _factor_codes(_as_character(obs[sample_col]), sample_col)
    group_codes, groups = _factor_codes(_as_character(obs[group_col]), group_col)
    table = (
        np.bincount(
            group_codes * len(samples) + sample_codes,
            minlength=len(groups) * len(samples),
        )
        .reshape(len(groups), len(samples))
        .astype(np.float64)
    )

    obs = obs.with_columns(_as_character(obs[sample_col]))
    if from_obs:
        varying = [
            c
            for c in from_obs
            if (obs.group_by(sample_col).agg(pl.col(c).n_unique())[c] > 1).any()
        ]
        if varying:
            raise ValueError(
                f"{varying} vary within a sample; the design and the denominator "
                "are per sample."
            )
    sample_frame = (
        obs.unique(sample_col, keep="first")
        .select(sample_col, *from_obs)
        .sort(pl.col(sample_col).replace_strict(samples, range(len(samples))))
    )
    if design_df is not None:
        design_df = design_df.with_columns(_as_character(design_df[sample_col]))
        missing = set(samples) - set(design_df[sample_col].to_list())
        if missing:
            raise ValueError(f"Samples missing from design_df: {sorted(missing)}.")
        sample_frame = sample_frame.join(
            design_df.drop(from_obs, strict=False),
            on=sample_col,
            how="left",
            maintain_order="left",
        )
    mm, names = _model_matrix(
        sample_frame, design, tests_last=coef is None and contrast is None
    )

    if denominator_col is None:
        total = table.sum(axis=0)
    else:
        total = sample_frame[denominator_col].cast(pl.Float64).to_numpy()
        if np.isnan(total).any() or (total < table.sum(axis=0)).any():
            raise ValueError(
                "The denominator is missing or below the cells counted for a sample."
            )
    coefs, c = _tested(names, mm.shape[1], coef, contrast)
    res = _bixverse.edger_binomial(
        np.ascontiguousarray(table),
        np.ascontiguousarray(total[None, :] - table),
        mm,
        coefs,
        None if c is None else c.ravel(order="F").tolist(),
        1 if c is None else c.shape[1],
        False,
        robust,
        prior_count,
        lor,
        upshot,
    )
    log_or = res["log_or"]
    lor_cols = (
        {"log_or": log_or[:, 0]}
        if log_or.shape[1] == 1
        else {f"log_or_{k}": log_or[:, k] for k in range(log_or.shape[1])}
    )
    return pl.DataFrame(
        {
            "group": groups,
            **lor_cols,
            "prop": res["prop"],
            "f_stat": res["f_stat"],
            "p_value": res["p_values"],
            "fdr": res["fdr"],
        }
    )


########
# MELD #
########


@beartype(conf=_CONF)
def meld(
    sc: SingleCells,
    sample_id_col: str,
    *,
    embd_to_use: str = "pca",
    meld_params: MeldParams | None = None,
    seed: int = 42,
    verbose: Verbose = True,
) -> MeldRes | None:
    """MELD sample densities over the kNN graph.

    Smooths the one-hot sample indicators over the kNN graph with a
    Chebyshev-approximated spectral filter, giving a per-cell likelihood for
    each sample.

    Args:
        sc: The experiment, with the kNN.
        sample_id_col: obs column with the sample per cell.
        embd_to_use: The embedding the kNN was built on; only checked for
            staleness, as the kNN is what MELD reads.
        meld_params: The parameters. `None` uses the defaults; the kNN keys
            are unused, the cached kNN is taken as is.
        seed: Seed for the largest eigenvalue estimate.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail where the
            method has it.

    Returns:
        The `MeldRes` over the kept cells, or `None` with a warning if there
        is no kNN.

    Raises:
        ValueError: If the embedding or the kNN is stale, or a kept cell has
            no sample.

    References:
        Burkhardt, et al., Nat Biotechnol, 2021.

    Examples:
        >>> meld_res = bv.de.meld(sc, "condition")
        >>> scores = meld_res.norm_scores
    """
    params = meld_params or MeldParams()
    _hard_state(sc, [embd_to_use, "knn"])
    obs = _obs_aligned(sc, [sample_id_col])
    if sample_id_col not in obs.columns:
        raise ValueError(f"Column '{sample_id_col}' not found in the obs table.")
    codes, samples = _factor_codes(obs[sample_id_col], sample_id_col)
    knn = sc.cache.knn
    if knn is None:
        warnings.warn(
            "No kNN data could be found on the object. Please run "
            "find_neighbours(). Returning None.",
            stacklevel=2,
        )
        return None
    res = _bixverse.meld(
        knn.indices, knn.distances, codes, len(samples), to_rust(params), seed, verbose
    )
    cell_ids = sc.cell_ids(sc.cells_to_keep)

    def frame(mat: np.ndarray) -> pl.DataFrame:
        return pl.DataFrame(
            {"cell_id": cell_ids, **{s: mat[:, j] for j, s in enumerate(samples)}}
        )

    return MeldRes(
        raw_scores=frame(res["raw_scores"]), norm_scores=frame(res["norm_scores"])
    )
