"""HALS NMF over single cells and meta cells: one run, stabilised restarts,
consensus NMF and the consensus k sweep, then the gene scores of the programmes
and their comparison across samples and fits.

The work runs in Rust.

    >>> sweep = nmf_k_sweep(sc, k_range=range(3, 9))
    >>> res = consensus_nmf(sc, k=5)
    >>> sc.add_obs(get_data(res))

The factorisation is genes x cells: `w` holds the gene loadings (genes x k),
`h` the cell usages (k x cells). Genes default to the HVGs. Every
index is 0-based, the run and component numbers of the consensus clusters
included; the `component_id` strings are 1-based (`run_01.comp_01`).
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Literal

import numpy as np
import polars as pl
from beartype import beartype

from bixverse import _bixverse
from bixverse._core.doublets import _as_character
from bixverse._core.metacells import MetaCells, csr_args, mc_args
from bixverse._core.pp import _factor_codes
from bixverse._core.repr import compact_repr
from bixverse._core.single_cells import check_rna_counts
from bixverse._core.subset import ScOrMc
from bixverse._validate import Verbose
from bixverse.params import NmfConsensusParams, NmfHalsParams, to_rust

###########
# Globals #
###########

Preprocessing = Literal["none", "sd", "sqrt_sd"]

# above this many cells `consensus_target = "w"` clusters a dense
# `(k * n_runs) x n_cells` matrix, so it warns
CELL_SPACE_CUTOFF: int = 20000

CONSENSUS_ADVICE: str = (
    "\nOptions: raise `density_threshold` in NmfConsensusParams (2 switches the "
    "filter off entirely), increase `n_runs`, or run the k sweep first to find a "
    "k the restarts actually agree on."
)

logger = logging.getLogger(__name__)


###########
# Records #
###########


@beartype
@dataclass(frozen=True, repr=False)
class NmfResult:
    """A single HALS NMF run.

    Attributes:
        w: `(n_genes, k)` gene loadings.
        h: `(k, n_cells)` cell usages.
        gene_ids: The genes, the rows of `w`.
        cell_ids: The cells (meta cells), the columns of `h`.
        cell_indices: 0-based store index (meta cell row) of each cell.
        final_loss: The final reconstruction loss.
        n_iter: Iterations run; `None` for a run taken from a stabilised fit.
        converged: Whether the tolerance was met.
        source_class: `"SingleCells"` or `"MetaCells"`.
        params: The parameters of the run.
    """

    w: np.ndarray
    h: np.ndarray
    gene_ids: tuple[str, ...]
    cell_ids: tuple[str, ...]
    cell_indices: np.ndarray
    final_loss: float
    n_iter: int | None
    converged: bool
    source_class: str
    params: dict[str, object]

    @property
    def shape(self) -> tuple[int, int, int]:
        """`(n_genes, n_cells, k)`."""
        return (self.w.shape[0], self.h.shape[1], self.w.shape[1])

    def __repr__(self) -> str:
        """A summary of the run."""
        return compact_repr(
            "NmfResult",
            source_class=self.source_class,
            n_genes=self.w.shape[0],
            n_cells=self.h.shape[1],
            k=self.w.shape[1],
            final_loss=round(self.final_loss, 4),
            n_iter=self.n_iter,
            converged=self.converged,
            preprocessing=self.params.get("preprocessing"),
        )


@beartype
@dataclass(frozen=True, repr=False)
class StabilisedNmfResult:
    """Randomly initialised HALS NMF restarts.

    Attributes:
        w_all: `(n_genes, k * n_runs)` gene loadings, run blocks side by side,
            columns named in `w_all_columns`.
        w_all_columns: `run_01.comp_01`, ...
        h_per_run: One `(k, n_cells)` usage matrix per run.
        gene_ids: The genes.
        cell_ids: The cells (meta cells).
        cell_indices: 0-based store index (meta cell row) of each cell.
        losses: Final loss per run.
        converged: Convergence per run.
        best_idx: 0-based run with the lowest loss.
        source_class: `"SingleCells"` or `"MetaCells"`.
        params: The parameters of the run.
    """

    w_all: np.ndarray
    w_all_columns: tuple[str, ...]
    h_per_run: tuple[np.ndarray, ...]
    gene_ids: tuple[str, ...]
    cell_ids: tuple[str, ...]
    cell_indices: np.ndarray
    losses: np.ndarray
    converged: tuple[bool, ...]
    best_idx: int
    source_class: str
    params: dict[str, object]

    def __repr__(self) -> str:
        """A summary of the restarts, the best run 0-based."""
        has_runs = len(self.losses) > 0
        return compact_repr(
            "StabilisedNmfResult",
            source_class=self.source_class,
            n_genes=self.w_all.shape[0],
            n_cells=self.h_per_run[0].shape[1] if self.h_per_run else 0,
            k=self.params.get("k"),
            n_runs=len(self.h_per_run),
            n_converged=sum(self.converged),
            best_run=self.best_idx,
            best_loss=round(float(self.losses[self.best_idx]), 4) if has_runs else None,
            preprocessing=self.params.get("preprocessing"),
        )


@beartype
@dataclass(frozen=True, repr=False)
class ConsensusNmfResult:
    """Consensus HALS NMF.

    Attributes:
        w: `(n_genes, k)` consensus gene loadings.
        h: `(k, n_cells)` cell usages refit against them.
        gene_ids: The genes.
        cell_ids: The cells (meta cells).
        cell_indices: 0-based store index (meta cell row) of each cell.
        stability: Mean silhouette of the consensus clustering.
        rel_error: Relative reconstruction error of the consensus fit.
        rel_run_errors: Relative error per restart.
        clusters: One row per pooled component: `component_id`, `run`,
            `component`, `pooled_idx`, `cluster` (null when dropped),
            `local_density`, `silhouette` (null when dropped) and `kept`.
        cluster_sizes: `cluster` and `n`.
        n_dropped: Components the density filter dropped.
        n_empty_clusters: Clusters left empty.
        source_class: `"SingleCells"` or `"MetaCells"`.
        params: The parameters of the run.
    """

    w: np.ndarray
    h: np.ndarray
    gene_ids: tuple[str, ...]
    cell_ids: tuple[str, ...]
    cell_indices: np.ndarray
    stability: float
    rel_error: float
    rel_run_errors: np.ndarray
    clusters: pl.DataFrame
    cluster_sizes: pl.DataFrame
    n_dropped: int
    n_empty_clusters: int
    source_class: str
    params: dict[str, object]

    @property
    def shape(self) -> tuple[int, int, int]:
        """`(n_genes, n_cells, k)`."""
        return (self.w.shape[0], self.h.shape[1], self.w.shape[1])

    def __repr__(self) -> str:
        """A summary of the consensus fit."""
        return compact_repr(
            "ConsensusNmfResult",
            source_class=self.source_class,
            n_genes=self.w.shape[0],
            n_cells=self.h.shape[1],
            k=self.w.shape[1],
            n_runs=len(self.rel_run_errors),
            stability=round(self.stability, 4),
            rel_error=round(self.rel_error, 4),
            n_dropped=self.n_dropped,
            n_components=self.clusters.height,
            preprocessing=self.params.get("preprocessing"),
        )


@beartype
@dataclass(frozen=True, repr=False)
class NmfKSweepResult:
    """A consensus NMF k sweep.

    Attributes:
        frame: One row per k: `k`, `stability` (null where the consensus step
            failed), `best_error`, `median_error`, `consensus_failed`,
            `n_dropped`, `n_empty_clusters` and `n_converged`.
        source_class: `"SingleCells"` or `"MetaCells"`.
        params: The parameters of the sweep.
    """

    frame: pl.DataFrame
    source_class: str
    params: dict[str, object]

    def __repr__(self) -> str:
        """A summary of the sweep."""
        f = self.frame
        usable = f.filter(pl.col("stability").is_not_null())
        best = (
            usable.sort("stability", descending=True, maintain_order=True).row(
                0, named=True
            )
            if usable.height
            else None
        )
        return compact_repr(
            "NmfKSweepResult",
            source_class=self.source_class,
            k_range=[f["k"].min(), f["k"].max()],
            n_runs=self.params.get("n_runs"),
            best_k=None if best is None else best["k"],
            best_stability=None if best is None else round(best["stability"], 4),
        )


@beartype
@dataclass(frozen=True, repr=False)
class SpectraScoreResult:
    """Gene scores and TPM spectra of the programmes of one NMF fit.

    Attributes:
        score: `(n_genes, k)` gene scores over every gene of the store: the
            OLS coefficient of the gene's z-scored TPM on the usages (no
            intercept), 0 for genes below the standard deviation floor.
        tpm: `(n_genes, k)` TPM spectra, the exact NNLS of the TPM on the
            row-normalised usages.
        gene_ids: The genes, the rows of `score` and `tpm`.
        gene_mean: `(n_genes,)` mean TPM over the cells.
        gene_sd: `(n_genes,)` population standard deviation of the TPM.
        top_genes: `(k, n_top)` 0-based positions in `gene_ids` of the top
            scoring genes of each programme, best first.
        usage: `(k, n_cells)` usages refitted on the standardised TPM of the
            NMF genes, or `None` without `refit_usage`.
        cell_ids: The cells, the columns of `usage`.
        cell_indices: 0-based store index (meta cell row) of each cell.
        n_low_sd_genes: Genes below the standard deviation floor.
        usage_rank: Rank of the usage Gram matrix, below `k` when a programme
            is unused or two are collinear.
        source_class: `"SingleCells"` or `"MetaCells"`.
        params: The parameters of the call.
    """

    score: np.ndarray
    tpm: np.ndarray
    gene_ids: tuple[str, ...]
    gene_mean: np.ndarray
    gene_sd: np.ndarray
    top_genes: np.ndarray
    usage: np.ndarray | None
    cell_ids: tuple[str, ...]
    cell_indices: np.ndarray
    n_low_sd_genes: int
    usage_rank: int
    source_class: str
    params: dict[str, object]

    @property
    def shape(self) -> tuple[int, int, int]:
        """`(n_genes, n_cells, k)`."""
        return (self.score.shape[0], len(self.cell_ids), self.score.shape[1])

    def __repr__(self) -> str:
        """A summary of the scores."""
        return compact_repr(
            "SpectraScoreResult",
            source_class=self.source_class,
            n_genes=self.score.shape[0],
            n_cells=len(self.cell_ids),
            k=self.score.shape[1],
            usage_rank=self.usage_rank,
            n_low_sd_genes=self.n_low_sd_genes,
            refitted=self.usage is not None,
        )


@beartype
@dataclass(frozen=True, repr=False)
class UsageTestResult:
    """Programme usage compared between two groups of samples.

    Attributes:
        table: One row per programme: `component`, `mean_a`, `mean_b`,
            `difference` (`mean_b - mean_a`), the rank test's `p_value` and its
            Benjamini-Hochberg `fdr`, and `p_value_perm` and `fdr_perm` for the
            permutation test of the difference of the means.
        sample_usage: The values tested: `sample`, `group` and one `comp_XX`
            column per programme.
        groups: `(a, b)`, the two groups compared.
    """

    table: pl.DataFrame
    sample_usage: pl.DataFrame
    groups: tuple[str, str]

    def __repr__(self) -> str:
        """A summary of the test."""
        return compact_repr(
            "UsageTestResult",
            groups=self.groups,
            n_samples=self.sample_usage.height,
            k=self.table.height,
            n_fdr_below_0_05=int((self.table["fdr"] < 0.05).sum()),
        )


@beartype
@dataclass(frozen=True, repr=False)
class ProgrammeMatchResult:
    """The programmes of two fits matched to each other.

    Attributes:
        pairs: Reciprocal best hits with a positive correlation:
            `component_a`, `component_b` and `similarity`.
        similarity: `(k_a, k_b)` Pearson correlation of the gene scores.
        n_shared_genes: Genes the correlation is computed on.
    """

    pairs: pl.DataFrame
    similarity: np.ndarray
    n_shared_genes: int

    def __repr__(self) -> str:
        """A summary of the matching."""
        return compact_repr(
            "ProgrammeMatchResult",
            k_a=self.similarity.shape[0],
            k_b=self.similarity.shape[1],
            n_pairs=self.pairs.height,
            n_shared_genes=self.n_shared_genes,
        )


@beartype
@dataclass(frozen=True, repr=False)
class MetaProgrammesResult:
    """Gene programmes that recur across samples.

    Attributes:
        genes: One row per gene of a meta-programme: `meta_programme`
            (`mp_XX`), 1-based `rank` and `gene_id`.
        programmes: One row per input programme: `sample`, `k`, `component`,
            whether it passed the filters (`selected`) and its `meta_programme`,
            null if it joined none.
    """

    genes: pl.DataFrame
    programmes: pl.DataFrame

    def __repr__(self) -> str:
        """A summary of the meta-programmes."""
        return compact_repr(
            "MetaProgrammesResult",
            n_meta_programmes=self.genes["meta_programme"].n_unique(),
            n_samples=self.programmes["sample"].n_unique(),
            n_programmes=self.programmes.height,
            n_selected=int(self.programmes["selected"].sum()),
        )


###########
# Helpers #
###########


@beartype
def _selection(
    sc: ScOrMc, cell_ids: Sequence[str] | None, gene_ids: Sequence[str] | None
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], tuple[str, ...]]:
    """The cells (kept ones by default) and the genes (the HVGs by default).

    Returns:
        `(cell_indices, gene_indices, cell_ids, gene_ids)`, 0-based store
        indices (meta cell rows).

    Raises:
        ValueError: Without genes and without HVGs.
    """
    if isinstance(sc, MetaCells):
        cells = (
            np.arange(sc.n_cells, dtype=np.uint32)
            if cell_ids is None
            else sc.cell_indices(list(cell_ids))
        )
        hvg = sc.hvg
        all_cells = sc.cell_ids()
    else:
        cells = (
            np.asarray(sc.cells_to_keep, dtype=np.uint32)
            if cell_ids is None
            else sc.cell_indices(list(cell_ids))
        )
        hvg = sc.map.hvg
        all_cells = sc.map.cell_ids  # the whole store: `cells` index into it
    if gene_ids is not None:
        genes = sc.gene_indices(list(gene_ids))
    elif hvg is not None:
        genes = np.asarray(hvg, dtype=np.uint32)
    else:
        raise ValueError("No HVGs found. Run find_hvg() first or pass gene_ids.")
    cells = np.asarray(cells, dtype=np.uint32)
    genes = np.asarray(genes, dtype=np.uint32)
    return (
        cells,
        genes,
        tuple(all_cells[cells.astype(np.int64)].tolist()),
        tuple(sc.gene_ids(genes).tolist()),
    )


@beartype
def _mc_matrix(
    sc: MetaCells, cells: np.ndarray, genes: np.ndarray, use_second_layer: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    """The selected meta cell counts as CSR parts: the normalised layer with
    `use_second_layer`, else the raw counts."""
    layer = "norm" if use_second_layer else "raw"
    return csr_args(sc.counts(cells=cells, genes=genes, layer=layer))


@beartype
def _source(sc: ScOrMc) -> str:
    """The class name of `sc`, as stored on the result."""
    return "MetaCells" if isinstance(sc, MetaCells) else "SingleCells"


@beartype
def _check_fitted_on(
    sc: ScOrMc, res: NmfResult | ConsensusNmfResult | SpectraScoreResult
) -> None:
    """Raises:
    ValueError: If `res` came from another kind of counts, or its cells are
        not those of `sc`.
    """
    if res.source_class != _source(sc):
        raise ValueError(
            f"The result was fitted on {res.source_class}, not on {_source(sc)}."
        )
    ids = sc.cell_ids() if isinstance(sc, MetaCells) else sc.map.cell_ids
    rows = np.asarray(res.cell_indices, dtype=np.int64)
    if (rows >= len(ids)).any() or ids[rows].tolist() != list(res.cell_ids):
        raise ValueError("The cells of the NMF result are not the cells of `sc`.")


@beartype
def _comp_names(k: int) -> list[str]:
    """`comp_01`, ..., the names of `k` components."""
    return [f"comp_{j + 1:02d}" for j in range(k)]


@beartype
def _unit_usage(res: NmfResult | ConsensusNmfResult) -> np.ndarray:
    """The usages on cNMF's scale, where every spectrum sums to one."""
    return res.h * res.w.sum(axis=0)[:, None]


@beartype
def _refitted_usage(x: SpectraScoreResult) -> np.ndarray:
    """The usages refitted on the standardised TPM.

    Raises:
        ValueError: If the refit did not run.
    """
    if x.usage is None:
        raise ValueError("No refitted usages: run spectra_score with refit_usage=True.")
    return x.usage


@beartype
def _check_k(k: int, lo: int) -> None:
    """Raises:
    ValueError: If `k` is below `lo`."""
    if k < lo:
        raise ValueError(f"k must be at least {lo}.")


@beartype
def _warn_target_w(
    params: NmfConsensusParams, n_samples: int, k: int, n_runs: int
) -> None:
    """Warn when `consensus_target = "w"` runs over many cells."""
    if params.consensus_target == "w" and n_samples > CELL_SPACE_CUTOFF:
        warnings.warn(
            f"consensus_target = 'w' clusters in cell space over {n_samples} cells, "
            f"which means a dense {k * n_runs} x {n_samples} matrix and an "
            "exhaustive cosine search across it. Use consensus_target = 'h' unless "
            "you specifically want the cell-side consensus.",
            stacklevel=3,
        )


@beartype
def _base_params(
    hals: NmfHalsParams,
    k: int,
    preprocessing: str,
    use_second_layer: bool,
    seed: int,
) -> dict[str, object]:
    """The `params` stored on a result: the HALS keys plus the call arguments."""
    return {
        **to_rust(hals),
        "k": k,
        "preprocessing": preprocessing,
        "use_second_layer": use_second_layer,
        "seed": seed,
    }


#######
# NMF #
#######


@beartype
def nmf(
    sc: ScOrMc,
    k: int,
    *,
    cell_ids: Sequence[str] | None = None,
    gene_ids: Sequence[str] | None = None,
    preprocessing: Preprocessing = "none",
    use_second_layer: bool = True,
    nmf_hals_params: NmfHalsParams | None = None,
    seed: int = 42,
    verbose: Verbose = True,
) -> NmfResult:
    """One HALS NMF run.

    Args:
        sc: The experiment, a subset or meta cells.
        k: Number of components.
        cell_ids: Cell (meta cell) ids. `None` for the kept cells.
        gene_ids: Gene ids. `None` for the HVGs.
        preprocessing: `"none"`, per gene `"sd"` or `"sqrt_sd"` scaling.
        use_second_layer: Factorise the normalised rather than the raw counts.
        nmf_hals_params: The solver. `None` uses the defaults (NNDSVD).
        seed: Seed for a random initialisation.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail where the
            method has it.

    Returns:
        The `NmfResult`.

    Raises:
        ValueError: On `k` below 1 or without genes.

    Examples:
        >>> res = bv.nmf.nmf(sc, k=5)
        >>> res = bv.nmf.nmf(sc, k=5, preprocessing="sd")
        >>> sc.add_obs(bv.nmf.get_data(res))
    """
    return _nmf(
        sc,
        k,
        cell_ids=cell_ids,
        gene_ids=gene_ids,
        preprocessing=preprocessing,
        use_second_layer=use_second_layer,
        nmf_hals_params=nmf_hals_params,
        seed=seed,
        verbose=verbose,
        ext=_bixverse,
    )


@beartype
def _nmf(
    sc: ScOrMc,
    k: int,
    *,
    cell_ids: Sequence[str] | None = None,
    gene_ids: Sequence[str] | None = None,
    preprocessing: Preprocessing = "none",
    use_second_layer: bool = True,
    nmf_hals_params: NmfHalsParams | None = None,
    seed: int = 42,
    verbose: Verbose = True,
    ext: ModuleType,
) -> NmfResult:
    """The body of `nmf`, with the extension module `ext` supplied, so
    the GPU twin shares it."""
    check_rna_counts(sc, "nmf", refuse=False)
    _check_k(k, 1)
    hals = nmf_hals_params or NmfHalsParams()
    cells, genes, c_ids, g_ids = _selection(sc, cell_ids, gene_ids)
    if isinstance(sc, MetaCells):
        res = ext.nmf_single_mc(
            *_mc_matrix(sc, cells, genes, use_second_layer),
            k,
            preprocessing,
            use_second_layer,
            to_rust(hals),
            seed,
            verbose,
        )
    else:
        res = ext.nmf_single_sc(
            str(sc.genes_path),
            genes,
            cells,
            k,
            preprocessing,
            use_second_layer,
            to_rust(hals),
            seed,
            verbose,
        )
    return NmfResult(
        w=np.ascontiguousarray(res["h"].T),
        h=np.ascontiguousarray(res["w"].T),
        gene_ids=g_ids,
        cell_ids=c_ids,
        cell_indices=cells,
        final_loss=res["final_loss"],
        n_iter=res["n_iter"],
        converged=res["converged"],
        source_class=_source(sc),
        params=_base_params(hals, k, preprocessing, use_second_layer, seed),
    )


@beartype
def stabilised_nmf(
    sc: ScOrMc,
    k: int,
    *,
    cell_ids: Sequence[str] | None = None,
    gene_ids: Sequence[str] | None = None,
    preprocessing: Preprocessing = "none",
    use_second_layer: bool = True,
    nmf_hals_params: NmfHalsParams | None = None,
    n_runs: int = 30,
    seed: int = 42,
    verbose: Verbose = True,
) -> StabilisedNmfResult:
    """Randomly initialised HALS NMF restarts.

    Args:
        sc: The experiment, a subset or meta cells.
        k: Number of components.
        cell_ids: Cell (meta cell) ids. `None` for the kept cells.
        gene_ids: Gene ids. `None` for the HVGs.
        preprocessing: `"none"`, per gene `"sd"` or `"sqrt_sd"` scaling.
        use_second_layer: Factorise the normalised rather than the raw counts.
        nmf_hals_params: The solver; `nmf_init` is ignored, the restarts are
            random.
        n_runs: Number of restarts.
        seed: Base seed of the restarts.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail where the
            method has it.

    Returns:
        The `StabilisedNmfResult`.

    Raises:
        ValueError: On `k` or `n_runs` below 1, or without genes.

    Examples:
        >>> stab = bv.nmf.stabilised_nmf(sc, k=5, n_runs=10)
        >>> best = bv.nmf.get_best_run(stab)
    """
    return _stabilised_nmf(
        sc,
        k,
        cell_ids=cell_ids,
        gene_ids=gene_ids,
        preprocessing=preprocessing,
        use_second_layer=use_second_layer,
        nmf_hals_params=nmf_hals_params,
        n_runs=n_runs,
        seed=seed,
        verbose=verbose,
        ext=_bixverse,
    )


@beartype
def _stabilised_nmf(
    sc: ScOrMc,
    k: int,
    *,
    cell_ids: Sequence[str] | None = None,
    gene_ids: Sequence[str] | None = None,
    preprocessing: Preprocessing = "none",
    use_second_layer: bool = True,
    nmf_hals_params: NmfHalsParams | None = None,
    n_runs: int = 30,
    seed: int = 42,
    verbose: Verbose = True,
    ext: ModuleType,
) -> StabilisedNmfResult:
    """The body of `stabilised_nmf`, with the extension module `ext` supplied, so
    the GPU twin shares it."""
    check_rna_counts(sc, "stabilised_nmf", refuse=False)
    _check_k(k, 1)
    if n_runs < 1:
        raise ValueError("n_runs must be at least 1.")
    hals = nmf_hals_params or NmfHalsParams()
    cells, genes, c_ids, g_ids = _selection(sc, cell_ids, gene_ids)
    if isinstance(sc, MetaCells):
        res = ext.nmf_multi_mc(
            *_mc_matrix(sc, cells, genes, use_second_layer),
            k,
            preprocessing,
            use_second_layer,
            to_rust(hals),
            n_runs,
            seed,
            verbose,
        )
    else:
        res = ext.nmf_multi_sc(
            str(sc.genes_path),
            genes,
            cells,
            k,
            preprocessing,
            use_second_layer,
            to_rust(hals),
            n_runs,
            seed,
            verbose,
        )
    runs = len(res["h_per_run"])
    w_all = np.hstack([h.T for h in res["h_per_run"]])
    h_per_run = tuple(
        np.ascontiguousarray(res["w_all"][:, i * k : (i + 1) * k].T)
        for i in range(runs)
    )
    params = _base_params(hals, k, preprocessing, use_second_layer, seed)
    params["n_runs"] = n_runs
    return StabilisedNmfResult(
        w_all=w_all,
        w_all_columns=tuple(
            f"run_{r + 1:02d}.comp_{c + 1:02d}" for r in range(runs) for c in range(k)
        ),
        h_per_run=h_per_run,
        gene_ids=g_ids,
        cell_ids=c_ids,
        cell_indices=cells,
        losses=res["losses"],
        converged=tuple(res["converged"]),
        best_idx=res["best_idx"],
        source_class=_source(sc),
        params=params,
    )


@beartype
def _clusters_frame(res: dict, k: int, n_runs: int) -> pl.DataFrame:
    """The pooled components with their cluster labels, 0-based."""
    n = k * n_runs
    run = np.repeat(np.arange(n_runs), k)
    comp = np.tile(np.arange(k), n_runs)
    kept = np.zeros(n, dtype=bool)
    kept[res["kept"].astype(np.int64)] = True
    sil = np.full(n, np.nan)
    sil[res["kept"].astype(np.int64)] = res["silhouette"]
    labels = res["labels"]
    return pl.DataFrame(
        {
            "component_id": [
                f"run_{r + 1:02d}.comp_{c + 1:02d}"
                for r, c in zip(run, comp, strict=True)
            ],
            "run": run.astype(np.int64),
            "component": comp.astype(np.int64),
            "pooled_idx": np.arange(n, dtype=np.int64),
            "cluster": pl.Series(labels).replace(-1, None),
            "local_density": res["local_density"],
            "silhouette": pl.Series(sil).fill_nan(None),
            "kept": kept,
        }
    )


@beartype
def consensus_nmf(
    sc: ScOrMc,
    k: int,
    *,
    cell_ids: Sequence[str] | None = None,
    gene_ids: Sequence[str] | None = None,
    preprocessing: Preprocessing = "none",
    use_second_layer: bool = True,
    nmf_hals_params: NmfHalsParams | None = None,
    nmf_consensus_params: NmfConsensusParams | None = None,
    n_runs: int = 30,
    seed: int = 42,
    verbose: Verbose = True,
) -> ConsensusNmfResult:
    """Consensus HALS NMF (cNMF).

    Pools the components of `n_runs` random restarts, drops the ones in
    sparse neighbourhoods, clusters the rest into `k` programmes and takes
    each cluster's median; the usages are refit against it. The k-means of
    the consensus step is seeded from `seed`.

    Args:
        sc: The experiment, a subset or meta cells.
        k: Number of components, at least 2.
        cell_ids: Cell (meta cell) ids. `None` for the kept cells.
        gene_ids: Gene ids. `None` for the HVGs.
        preprocessing: `"none"`, per gene `"sd"` or `"sqrt_sd"` scaling.
        use_second_layer: Factorise the normalised rather than the raw counts.
        nmf_hals_params: The solver.
        nmf_consensus_params: The consensus step. `None` uses the defaults.
        n_runs: Number of restarts, at least 2.
        seed: Base seed of the restarts and the consensus k-means.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail where the
            method has it.

    Returns:
        The `ConsensusNmfResult`.

    Raises:
        ValueError: On `k` or `n_runs` below 2, without genes, or when the
            consensus step fails (the message says what to try).

    References:
        Kotliar, et al., eLife, 2019.

    Examples:
        >>> res = bv.nmf.consensus_nmf(sc, k=5, n_runs=10)
        >>> sc.add_obs(bv.nmf.get_data(res))
        >>> stability = bv.nmf.get_stability(res)
    """
    return _consensus_nmf(
        sc,
        k,
        cell_ids=cell_ids,
        gene_ids=gene_ids,
        preprocessing=preprocessing,
        use_second_layer=use_second_layer,
        nmf_hals_params=nmf_hals_params,
        nmf_consensus_params=nmf_consensus_params,
        n_runs=n_runs,
        seed=seed,
        verbose=verbose,
        ext=_bixverse,
    )


@beartype
def _consensus_nmf(
    sc: ScOrMc,
    k: int,
    *,
    cell_ids: Sequence[str] | None = None,
    gene_ids: Sequence[str] | None = None,
    preprocessing: Preprocessing = "none",
    use_second_layer: bool = True,
    nmf_hals_params: NmfHalsParams | None = None,
    nmf_consensus_params: NmfConsensusParams | None = None,
    n_runs: int = 30,
    seed: int = 42,
    verbose: Verbose = True,
    ext: ModuleType,
) -> ConsensusNmfResult:
    """The body of `consensus_nmf`, with the extension module `ext` supplied, so
    the GPU twin shares it."""
    check_rna_counts(sc, "consensus_nmf", refuse=False)
    _check_k(k, 2)
    if n_runs < 2:
        raise ValueError("n_runs must be at least 2.")
    hals = nmf_hals_params or NmfHalsParams()
    cons = nmf_consensus_params or NmfConsensusParams()
    cells, genes, c_ids, g_ids = _selection(sc, cell_ids, gene_ids)
    _warn_target_w(cons, cells.size, k, n_runs)
    try:
        if isinstance(sc, MetaCells):
            res = ext.nmf_consensus_mc(
                *_mc_matrix(sc, cells, genes, use_second_layer),
                k,
                preprocessing,
                use_second_layer,
                to_rust(hals),
                to_rust(cons),
                n_runs,
                seed,
                verbose,
            )
        else:
            res = ext.nmf_consensus_sc(
                str(sc.genes_path),
                genes,
                cells,
                k,
                preprocessing,
                use_second_layer,
                to_rust(hals),
                to_rust(cons),
                n_runs,
                seed,
                verbose,
            )
    except _bixverse.BixverseError as e:
        # only the consensus failures want the advice; IO or device errors pass
        if not str(e).startswith("Consensus NMF"):
            raise
        raise ValueError(f"{e}{CONSENSUS_ADVICE}") from e
    params = _base_params(hals, k, preprocessing, use_second_layer, seed)
    params.update({"nmf_consensus_params": cons, "n_runs": n_runs})
    return ConsensusNmfResult(
        w=np.ascontiguousarray(res["h"].T),
        h=np.ascontiguousarray(res["w"].T),
        gene_ids=g_ids,
        cell_ids=c_ids,
        cell_indices=cells,
        stability=res["stability"],
        rel_error=res["rel_error"],
        rel_run_errors=res["rel_run_errors"],
        clusters=_clusters_frame(res, k, len(res["rel_run_errors"])),
        cluster_sizes=pl.DataFrame(
            {
                "cluster": np.arange(k, dtype=np.int64),
                "n": res["cluster_sizes"].astype(np.int64),
            }
        ),
        n_dropped=res["n_dropped"],
        n_empty_clusters=res["n_empty_clusters"],
        source_class=_source(sc),
        params=params,
    )


@beartype
def nmf_k_sweep(
    sc: ScOrMc,
    k_range: Sequence[int] | range,
    *,
    cell_ids: Sequence[str] | None = None,
    gene_ids: Sequence[str] | None = None,
    preprocessing: Preprocessing = "none",
    use_second_layer: bool = True,
    nmf_hals_params: NmfHalsParams | None = None,
    nmf_consensus_params: NmfConsensusParams | None = None,
    n_runs: int = 30,
    seed: int = 42,
    verbose: Verbose = True,
) -> NmfKSweepResult:
    """Consensus NMF over a range of k.

    High stability while the error is still falling is the sweet spot. A k
    whose consensus step fails gets a null stability and a warning.

    Args:
        sc: The experiment, a subset or meta cells.
        k_range: The ranks, unique and at least 2.
        cell_ids: Cell (meta cell) ids. `None` for the kept cells.
        gene_ids: Gene ids. `None` for the HVGs.
        preprocessing: `"none"`, per gene `"sd"` or `"sqrt_sd"` scaling.
        use_second_layer: Factorise the normalised rather than the raw counts.
        nmf_hals_params: The solver.
        nmf_consensus_params: The consensus step. `None` uses the defaults.
        n_runs: Restarts per k, at least 2.
        seed: Base seed of the restarts and the consensus k-means.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail where the
            method has it.

    Returns:
        The `NmfKSweepResult`.

    Raises:
        ValueError: On an invalid `k_range` or `n_runs`, or without genes.

    References:
        Kotliar, et al., eLife, 2019.

    Examples:
        >>> sweep = bv.nmf.nmf_k_sweep(sc, k_range=range(3, 8), n_runs=10)
        >>> sweep.frame
    """
    return _nmf_k_sweep(
        sc,
        k_range,
        cell_ids=cell_ids,
        gene_ids=gene_ids,
        preprocessing=preprocessing,
        use_second_layer=use_second_layer,
        nmf_hals_params=nmf_hals_params,
        nmf_consensus_params=nmf_consensus_params,
        n_runs=n_runs,
        seed=seed,
        verbose=verbose,
        ext=_bixverse,
    )


@beartype
def _nmf_k_sweep(
    sc: ScOrMc,
    k_range: Sequence[int] | range,
    *,
    cell_ids: Sequence[str] | None = None,
    gene_ids: Sequence[str] | None = None,
    preprocessing: Preprocessing = "none",
    use_second_layer: bool = True,
    nmf_hals_params: NmfHalsParams | None = None,
    nmf_consensus_params: NmfConsensusParams | None = None,
    n_runs: int = 30,
    seed: int = 42,
    verbose: Verbose = True,
    ext: ModuleType,
) -> NmfKSweepResult:
    """The body of `nmf_k_sweep`, with the extension module `ext` supplied, so
    the GPU twin shares it."""
    check_rna_counts(sc, "nmf_k_sweep", refuse=False)
    ks = [int(k) for k in k_range]
    if not ks or len(set(ks)) != len(ks) or min(ks) < 2:
        raise ValueError("k_range must hold unique integers of at least 2.")
    if n_runs < 2:
        raise ValueError("n_runs must be at least 2.")
    hals = nmf_hals_params or NmfHalsParams()
    cons = nmf_consensus_params or NmfConsensusParams()
    cells, genes, _, _ = _selection(sc, cell_ids, gene_ids)
    _warn_target_w(cons, cells.size, max(ks), n_runs)
    if isinstance(sc, MetaCells):
        res = ext.nmf_k_sweep_mc(
            *_mc_matrix(sc, cells, genes, use_second_layer),
            ks,
            preprocessing,
            use_second_layer,
            to_rust(hals),
            to_rust(cons),
            n_runs,
            seed,
            verbose,
        )
    else:
        res = ext.nmf_k_sweep_sc(
            str(sc.genes_path),
            genes,
            cells,
            ks,
            preprocessing,
            use_second_layer,
            to_rust(hals),
            to_rust(cons),
            n_runs,
            seed,
            verbose,
        )
    failed = np.asarray(res["consensus_failed"], dtype=bool)
    frame = pl.DataFrame(
        {
            "k": res["k"].astype(np.int64),
            "stability": pl.Series(np.where(failed, np.nan, res["stability"])).fill_nan(
                None
            ),
            "best_error": res["best_error"],
            "median_error": res["median_error"],
            "consensus_failed": failed,
            "n_dropped": res["n_dropped"].astype(np.int64),
            "n_empty_clusters": res["n_empty_clusters"].astype(np.int64),
            "n_converged": res["n_converged"].astype(np.int64),
        }
    )
    if failed.any():
        warnings.warn(
            f"The consensus step failed for {int(failed.sum())} of {len(ks)} values "
            "of k (too few components survived the density filter). Their stability "
            "is null. Raise `density_threshold` in NmfConsensusParams or add "
            "restarts.",
            stacklevel=2,
        )
    n_empty = int((frame["n_empty_clusters"] > 0).sum())
    if n_empty:
        warnings.warn(
            f"{n_empty} of {len(ks)} values of k left at least one cluster empty. "
            "Stability is reported as 0 when fewer than two clusters are "
            "populated, so treat those rows as uninformative rather than as "
            "genuinely unstable.",
            stacklevel=2,
        )
    params: dict[str, object] = {
        **to_rust(hals),
        "k_range": ks,
        "preprocessing": preprocessing,
        "use_second_layer": use_second_layer,
        "nmf_consensus_params": cons,
        "n_runs": n_runs,
        "seed": seed,
    }
    return NmfKSweepResult(frame=frame, source_class=_source(sc), params=params)


###########
# Getters #
###########


@beartype
def get_w(x: NmfResult | StabilisedNmfResult | ConsensusNmfResult) -> pl.DataFrame:
    """The gene loadings: `gene_id` and one column per
    component (`comp_01`, ..., or `run_01.comp_01`, ... for restarts).

    Args:
        x: A single, stabilised or consensus NMF result.
    """
    if isinstance(x, StabilisedNmfResult):
        w, cols = x.w_all, list(x.w_all_columns)
    else:
        w, cols = x.w, _comp_names(x.w.shape[1])
    return pl.DataFrame(
        {"gene_id": list(x.gene_ids), **dict(zip(cols, w.T, strict=True))}
    )


@beartype
def get_h(
    x: NmfResult | StabilisedNmfResult | ConsensusNmfResult,
) -> np.ndarray | tuple[np.ndarray, ...]:
    """The cell usages: `(k, n_cells)`, one per run for
    restarts.

    Args:
        x: A single, stabilised or consensus NMF result.
    """
    if isinstance(x, StabilisedNmfResult):
        return x.h_per_run
    return x.h


@beartype
def get_best_run(x: StabilisedNmfResult) -> NmfResult:
    """The lowest loss run as an `NmfResult`.

    Args:
        x: The stabilised NMF result.
    """
    k = x.params["k"]
    assert isinstance(k, int)
    b = x.best_idx
    return NmfResult(
        w=np.ascontiguousarray(x.w_all[:, b * k : (b + 1) * k]),
        h=x.h_per_run[b],
        gene_ids=x.gene_ids,
        cell_ids=x.cell_ids,
        cell_indices=x.cell_indices,
        final_loss=float(x.losses[b]),
        n_iter=None,
        converged=x.converged[b],
        source_class=x.source_class,
        params=x.params,
    )


@beartype
def get_stability(x: ConsensusNmfResult) -> dict[str, object]:
    """The consensus diagnostics.

    Args:
        x: The consensus NMF result.
    """
    return {
        "stability": x.stability,
        "rel_error": x.rel_error,
        "rel_run_errors": x.rel_run_errors,
        "clusters": x.clusters,
        "cluster_sizes": x.cluster_sizes,
        "n_dropped": x.n_dropped,
        "n_empty_clusters": x.n_empty_clusters,
    }


@beartype
def get_params(
    x: NmfResult
    | StabilisedNmfResult
    | ConsensusNmfResult
    | NmfKSweepResult
    | SpectraScoreResult,
) -> dict[str, object]:
    """The parameters of the run.

    Args:
        x: Any NMF result, including a k sweep, or the result of
            `spectra_score`.
    """
    return dict(x.params)


@beartype
def get_data(x: NmfResult | ConsensusNmfResult | SpectraScoreResult) -> pl.DataFrame:
    """The cell usages as an obs frame for `add_obs`: one
    `comp_XX` column per component and the 0-based `cell_idx`
    (`meta_cell_idx` for meta cells). For a `SpectraScoreResult` these are the
    usages refitted on the standardised TPM.

    Args:
        x: A single or consensus NMF result, or the result of `spectra_score`
            that ran with `refit_usage`.

    Raises:
        ValueError: For a `SpectraScoreResult` without refitted usages.
    """
    idx_col = "meta_cell_idx" if x.source_class == "MetaCells" else "cell_idx"
    h = _refitted_usage(x) if isinstance(x, SpectraScoreResult) else x.h
    return pl.DataFrame(
        {
            **dict(zip(_comp_names(h.shape[0]), h, strict=True)),
            idx_col: x.cell_indices.astype(np.uint32),
        }
    )


@beartype
def spectra_score(
    sc: ScOrMc,
    res: NmfResult | ConsensusNmfResult,
    *,
    n_top_genes: int = 100,
    refit_usage: bool = True,
    gene_block: int = 1024,
) -> SpectraScoreResult:
    """Score every gene against the programmes of an NMF fit, as cNMF does.

    The NMF only sees the genes it was fitted on. This reads the TPM of all
    genes, a block at a time and without densifying, and gives each programme
    a gene score (OLS of the z-scored TPM on the usages, all programmes
    jointly) and a TPM spectrum (exact NNLS of the TPM on the row-normalised
    usages), cNMF's `gene_spectra_score` and `gene_spectra_tpm`. `refit_usage`
    finishes as cNMF does, refitting the usages on the standardised TPM of the
    NMF genes. Use `get_scores` and `get_top_genes` to read the result and
    `get_data` for the refitted usages.

    The usages are rescaled so that each programme's spectrum sums to one over
    the NMF genes, which is cNMF's convention and what the gene scores are
    relative to. Rankings within a programme do not depend on it.

    Args:
        sc: The counts the NMF was fitted on. The cell ids are compared, but
            meta cells are only numbered, so another set of as many meta cells
            passes.
        res: A single or consensus NMF result.
        n_top_genes: Top genes kept per programme.
        refit_usage: Refit the usages on the standardised TPM.
        gene_block: Genes read per block, which bounds the memory of the
            scoring pass. The usage refit holds all the NMF genes at once.

    Returns:
        The `SpectraScoreResult`.

    Raises:
        ValueError: If `res` came from another kind of counts, a gene or cell
            of `res` is not in `sc`, a gene to refit on shares its id with
            another one, or `n_top_genes` or `gene_block` is below 1.
        BixverseError: If `res` lists a cell twice.

    Examples:
        >>> res = bv.nmf.consensus_nmf(sc, k=5, n_runs=10)
        >>> scores = bv.nmf.spectra_score(sc, res)
        >>> bv.nmf.get_top_genes(scores, n=10)
    """
    check_rna_counts(sc, "spectra_score", refuse=False)
    _check_fitted_on(sc, res)
    if n_top_genes < 1 or gene_block < 1:
        raise ValueError("n_top_genes and gene_block must be at least 1.")
    gene_ids = sc.gene_ids()
    fitted = set(res.gene_ids)
    if not fitted.issubset(gene_ids):
        raise ValueError("Some genes of the NMF result are not in the counts.")
    if refit_usage and sum(g in fitted for g in gene_ids) != len(fitted):
        # the id does not say which copy was fitted
        raise ValueError(
            "Some genes of the NMF result share their id with another gene, so the "
            "usages cannot be refitted: use refit_usage=False."
        )
    usage = np.ascontiguousarray(_unit_usage(res), dtype=np.float64)
    cells = np.ascontiguousarray(res.cell_indices, dtype=np.uint32)
    # only the refit reads the fitted genes, and only there are the ids unique
    hvg = np.zeros(0, dtype=np.uint32)
    if refit_usage:
        hvg = np.ascontiguousarray(sc.gene_indices(list(res.gene_ids)), dtype=np.uint32)
    if isinstance(sc, MetaCells):
        out = _bixverse.spectra_score_mc(
            *mc_args(sc), cells, usage, hvg, n_top_genes, gene_block, refit_usage
        )
    else:
        out = _bixverse.spectra_score_sc(
            str(sc.genes_path),
            str(sc.cells_path),
            cells,
            usage,
            hvg,
            n_top_genes,
            gene_block,
            refit_usage,
        )
    return SpectraScoreResult(
        score=out["score"],
        tpm=out["tpm"],
        gene_ids=tuple(gene_ids.tolist()),
        gene_mean=out["gene_mean"],
        gene_sd=out["gene_sd"],
        top_genes=out["top_genes"],
        usage=out["usage"],
        cell_ids=res.cell_ids,
        cell_indices=res.cell_indices,
        n_low_sd_genes=out["n_low_sd_genes"],
        usage_rank=out["usage_rank"],
        source_class=res.source_class,
        params={"n_top_genes": n_top_genes, "refit_usage": refit_usage},
    )


@beartype
def get_scores(
    x: SpectraScoreResult, *, what: Literal["score", "tpm"] = "score"
) -> pl.DataFrame:
    """The gene scores or the TPM spectra, one column per programme.

    Args:
        x: The result of `spectra_score`.
        what: `"score"` for the gene scores, `"tpm"` for the TPM spectra.

    Returns:
        `gene_id` and one `comp_XX` column per programme, one row per gene.
    """
    m = x.score if what == "score" else x.tpm
    return pl.DataFrame(
        {
            "gene_id": list(x.gene_ids),
            **dict(zip(_comp_names(m.shape[1]), m.T, strict=True)),
        }
    )


@beartype
def get_top_genes(x: SpectraScoreResult, *, n: int | None = None) -> pl.DataFrame:
    """The top scoring genes of every programme, best first.

    Args:
        x: The result of `spectra_score`.
        n: Genes per programme, at most the `n_top_genes` the call kept. `None`
            for all of them.

    Returns:
        `component` (`comp_XX`), 1-based `rank`, `gene_id` and `score`, one row
        per programme and gene. A programme no cell uses scores zero
        everywhere and has no rows.

    Raises:
        ValueError: If `n` is below 1.
    """
    if n is not None and n < 1:
        raise ValueError("n must be at least 1.")
    top = x.top_genes[:, :n]
    k, n_top = top.shape
    return pl.DataFrame(
        {
            "component": np.repeat(_comp_names(k), n_top),
            "rank": np.tile(np.arange(1, n_top + 1), k),
            "gene_id": [x.gene_ids[g] for g in top.ravel()],
            "score": x.score[top.ravel(), np.repeat(np.arange(k), n_top)],
        }
    ).filter(pl.Series(np.repeat(x.score.any(axis=0), n_top)))


@beartype
def usage_test(
    sc: ScOrMc,
    res: NmfResult | ConsensusNmfResult | SpectraScoreResult,
    sample_col: str,
    group_col: str,
    *,
    groups: tuple[str, str] | None = None,
    paired: bool = False,
    n_perm: int = 20_000,
    clr: bool = False,
    seed: int = 42,
) -> UsageTestResult:
    """Test each programme for a usage difference between two groups of samples.

    The replicate is the sample, never the cell. Usages are turned into shares
    per cell, averaged per sample, and the two groups of samples are compared
    by relabelling the samples: the two-sided Mann-Whitney test on the ranks,
    and the difference of the means. All relabellings are enumerated when
    there are at most `n_perm`, otherwise `n_perm` are drawn at random. Both
    sets of p-values are Benjamini-Hochberg corrected over the programmes.

    With `paired`, each donor is compared with itself: the labels only swap
    within a donor, and the rank test is Wilcoxon's signed-rank test.

    Few samples limit what can pass: with four against four the smallest p is
    0.029, so one changed programme alone cannot reach an `fdr` of 0.05.

    The shares of a cell sum to one, so a programme going up pushes the others
    down; `clr` tests centred log-ratios, which eases this without removing it.

    Args:
        sc: The object the NMF was fitted on, with both columns in obs.
        res: An NMF result, or the result of `spectra_score` to test its
            refitted usages.
        sample_col: The obs column naming the sample (donor) of each cell.
        group_col: The obs column naming the condition, one per sample.
        groups: `(a, b)`, the two groups to compare; cells of other groups, or
            of none, are left out. Needed when `group_col` holds more than two.
        paired: `sample_col` names donors measured in both groups. Donors seen
            in one group only are left out with a warning.
        n_perm: Largest number of relabellings, 1 to 1,000,000.
        clr: Test centred log-ratios of the sample mean shares.
        seed: Seed of the random relabellings.

    Returns:
        The `UsageTestResult`.

    Raises:
        ValueError: If the cells of `res` are not those of `sc`, with a sample
            in both groups of an unpaired test, or a missing group or usage.
        KeyError: If a column is not in obs.
        BixverseError: With fewer than four samples in a group, fewer than six
            pairs, or `n_perm` outside 1 to 1,000,000.

    Examples:
        >>> res = bv.nmf.consensus_nmf(sc, k=5, n_runs=10)
        >>> test = bv.nmf.usage_test(sc, res, "donor", "condition")
        >>> test.table
    """
    _check_fitted_on(sc, res)
    usage = (
        _refitted_usage(res)
        if isinstance(res, SpectraScoreResult)
        else _unit_usage(res)
    )

    cols = [sample_col, group_col]
    if isinstance(sc, MetaCells):
        obs = sc.obs(indices=res.cell_indices, cols=cols)
    else:
        obs = sc.obs(cols=list(dict.fromkeys(["cell_idx", *cols])))
        keys = pl.DataFrame({"cell_idx": res.cell_indices}).cast(
            {"cell_idx": obs["cell_idx"].dtype}
        )
        obs = keys.join(obs, on="cell_idx", how="inner", maintain_order="left")
    if obs.height != usage.shape[1]:
        raise ValueError("Some cells of the NMF result are not in the obs table.")

    text = _as_character(obs[group_col])
    if groups is None:
        levels = _as_character(obs[group_col].unique().sort()).drop_nulls()
        if len(levels) != 2:
            raise ValueError(
                f"'{group_col}' holds {len(levels)} groups; name the two groups "
                "to compare with `groups`."
            )
        groups = (levels[0], levels[1])
    if groups[0] == groups[1] or any(g not in text for g in groups):
        raise ValueError(
            f"`groups` needs two different values of '{group_col}', got {groups}."
        )
    cells = np.flatnonzero(text.is_in(list(groups)).fill_null(False).to_numpy())
    donor, donors = _factor_codes(obs[sample_col][cells], sample_col)
    # one value is tested per (sample, group) seen
    seen = 2 * donor.astype(np.int64) + (text[cells] == groups[1]).to_numpy()
    n_groups = np.bincount(np.unique(seen) // 2, minlength=len(donors))
    if not paired and (n_groups > 1).any():
        raise ValueError(
            f"Some samples of '{sample_col}' are in more than one group; set "
            "paired=True if each was measured in both."
        )
    if paired:
        lone = [donors[d] for d in np.flatnonzero(n_groups == 1)]
        if lone:
            warnings.warn(
                f"Left out, seen in one group only: {', '.join(lone)}.", stacklevel=2
            )
        both = n_groups[donor] == 2
        cells, seen = cells[both], seen[both]
    units, codes = np.unique(seen, return_inverse=True)
    sample_group = (units % 2).astype(np.uint32)
    # sorted, and every donor left holds both groups
    pair = np.arange(len(units), dtype=np.uint32) // 2 if paired else None

    out = _bixverse.nmf_usage_test(
        np.ascontiguousarray(usage[:, cells], dtype=np.float64),
        codes.astype(np.uint32),
        sample_group,
        pair,
        n_perm,
        clr,
        seed,
    )
    names = _comp_names(usage.shape[0])
    table = pl.DataFrame(
        {
            "component": names,
            "mean_a": out["mean_a"],
            "mean_b": out["mean_b"],
            "difference": out["mean_b"] - out["mean_a"],
            "p_value": out["pval"],
            "fdr": out["qval"],
            "p_value_perm": out["pval_perm"],
            "fdr_perm": out["qval_perm"],
        }
    )
    sample_usage = pl.DataFrame(
        {
            "sample": [donors[u // 2] for u in units],
            "group": [groups[g] for g in sample_group],
            **dict(zip(names, out["sample_usage"].T, strict=True)),
        }
    )
    return UsageTestResult(table=table, sample_usage=sample_usage, groups=groups)


@beartype
def _shared_scores(
    fits: Sequence[SpectraScoreResult],
) -> tuple[list[str], list[np.ndarray]]:
    """The genes every fit holds, sorted by name, and each fit's gene scores on
    them.

    Raises:
        ValueError: With fewer than two shared genes.
    """
    # fits of one dataset hold the same genes, so look them up once per gene list
    distinct = dict.fromkeys(f.gene_ids for f in fits)
    genes = sorted(set(fits[0].gene_ids).intersection(*distinct))
    if len(genes) < 2:
        raise ValueError("The results share fewer than two genes.")
    rows = {}
    for gene_ids in distinct:
        row = {g: i for i, g in enumerate(gene_ids)}
        rows[gene_ids] = np.array([row[g] for g in genes])
    return genes, [f.score.take(rows[f.gene_ids], axis=0) for f in fits]


@beartype
def match_programmes(
    a: SpectraScoreResult, b: SpectraScoreResult
) -> ProgrammeMatchResult:
    """Match the programmes of two NMF fits by their gene scores.

    The fits can come from two datasets, two conditions or two values of k. The
    gene scores of the two results are correlated (Pearson) on the genes both
    hold, and a pair is reported when each programme is the other's best hit and
    the correlation is positive.

    A pair is the closest partner, not proof of a shared programme: two
    unrelated fits still pair some of their programmes, at a similarity near
    zero, so read `similarity`.

    Args:
        a: The result of `spectra_score` for the first fit.
        b: The result of `spectra_score` for the second fit.

    Returns:
        The `ProgrammeMatchResult`.

    Raises:
        ValueError: If the two share fewer than two genes.

    Examples:
        >>> a, b = (bv.nmf.spectra_score(sc, bv.nmf.nmf(sc, k)) for k in (5, 8))
        >>> match = bv.nmf.match_programmes(a, b)
        >>> match.pairs
    """
    genes, (score_a, score_b) = _shared_scores([a, b])
    out = _bixverse.nmf_match_programmes(score_a, score_b)
    names_a, names_b = _comp_names(a.score.shape[1]), _comp_names(b.score.shape[1])
    pairs = pl.DataFrame(
        [
            (names_a[i], names_b[j], float(out["similarity"][i, j]))
            for i, j in out["pairs"]
        ],
        schema={
            "component_a": pl.String,
            "component_b": pl.String,
            "similarity": pl.Float64,
        },
        orient="row",
    )
    return ProgrammeMatchResult(
        pairs=pairs, similarity=out["similarity"], n_shared_genes=len(genes)
    )


@beartype
def meta_programmes(
    results: Mapping[str, SpectraScoreResult | Sequence[SpectraScoreResult]],
    *,
    n_top_genes: int = 50,
    intra_min: int = 35,
    intra_max: int = 10,
    inter_min: int = 10,
    min_overlap: int = 10,
    min_group_size: int = 5,
) -> MetaProgrammesResult:
    """Build meta-programmes, the gene programmes that recur across samples.

    After Gavish et al. (2023). Factorise every sample on its own, ideally at
    several values of k, and score each fit with `spectra_score`. A programme
    is its `n_top_genes` highest scoring genes, and programmes are compared by
    how many genes they share. A programme is kept if it recurs within its
    sample, is not redundant there and resembles a programme of another sample;
    the kept ones are clustered greedily into meta-programmes.

    Genes are ranked by the gene scores of `spectra_score`, where the paper
    ranks NMF coefficients on centred counts, so the meta-programmes are not
    comparable with the published ones. Ribosomal or doublet-like ones are
    not removed.

    Args:
        results: Per sample, one `spectra_score` result or a list of them.
        n_top_genes: Genes that define a programme and a meta-programme.
        intra_min: Genes a programme shares with another one of its sample to
            be kept. With one fit per sample nothing recurs, so pass 0.
        intra_max: Within a sample, a programme sharing more than this with an
            already kept one is dropped.
        inter_min: Genes it shares with a programme of another sample.
        min_overlap: Shared genes that link two programmes when clustering.
        min_group_size: Links a programme needs to exceed to seed a cluster,
            so smaller studies need a smaller value.

    Returns:
        The `MetaProgrammesResult`.

    Raises:
        ValueError: With fewer than two samples, or a sample without results.
        BixverseError: With `n_top_genes` below 1 or above the number of shared
            genes.

    Examples:
        >>> fits = {}
        >>> for donor in sc.obs(cols=["donor"], filtered=True)["donor"].unique():
        ...     sub = bv.SingleCellsSubset(sc, "donor", donor)
        ...     bv.pp.find_hvg(sub)
        ...     runs = [bv.nmf.nmf(sub, k) for k in range(4, 10)]
        ...     fits[donor] = [bv.nmf.spectra_score(sub, r) for r in runs]
        >>> mps = bv.nmf.meta_programmes(fits)
        >>> mps.genes
    """
    if len(results) < 2:
        raise ValueError("meta_programmes needs at least two samples.")
    by_sample = {
        sample: [value] if isinstance(value, SpectraScoreResult) else list(value)
        for sample, value in results.items()
    }
    if not all(by_sample.values()):
        raise ValueError("Every sample needs at least one result.")
    fits = [(sample, fit) for sample, group in by_sample.items() for fit in group]
    genes, scores = _shared_scores([fit for _, fit in fits])
    ordered = iter(scores)
    per_sample = [
        np.hstack([next(ordered) for _ in group]) for group in by_sample.values()
    ]
    out = _bixverse.nmf_meta_programmes(
        per_sample,
        n_top_genes,
        intra_min,
        intra_max,
        inter_min,
        min_overlap,
        min_group_size,
    )
    if not out["genes"]:
        warnings.warn(
            f"No meta-programmes: {sum(out['selected'])} programmes of "
            f"{len(by_sample)} samples passed the filters, and a seed needs links to "
            f"more than min_group_size={min_group_size} of them.",
            stacklevel=2,
        )
    programmes = pl.DataFrame(
        [
            (sample, fit.score.shape[1], name)
            for sample, fit in fits
            for name in _comp_names(fit.score.shape[1])
        ],
        schema={"sample": pl.String, "k": pl.Int64, "component": pl.String},
        orient="row",
    ).with_columns(
        pl.Series("selected", out["selected"], dtype=pl.Boolean),
        pl.Series(
            "meta_programme",
            [f"mp_{m + 1:02d}" if m is not None else None for m in out["label"]],
            dtype=pl.String,
        ),
    )
    members = pl.DataFrame(
        [
            (f"mp_{m + 1:02d}", r + 1, genes[g])
            for m, rows in enumerate(out["genes"])
            for r, g in enumerate(rows)
        ],
        schema={"meta_programme": pl.String, "rank": pl.Int64, "gene_id": pl.String},
        orient="row",
    )
    return MetaProgrammesResult(genes=members, programmes=programmes)
