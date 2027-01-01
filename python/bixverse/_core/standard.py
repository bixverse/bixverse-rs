"""One-call workflow steps on top of the explicit functions."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import uuid4

import numpy as np
import polars as pl
from beartype import beartype

from bixverse._core import doublets
from bixverse._core.db import plain_text_delimiter
from bixverse._core.de import _require_columns, find_all_markers
from bixverse._core.graph import _embedding, find_clusters, find_neighbours
from bixverse._core.ingest import (
    get_cell_ranger_params,
    load_csr,
    load_h5ad,
    load_mtx,
    load_tenx_h5,
    read_mtx_csr,
)
from bixverse._core.pp import calculate_pca, find_hvg, find_hvg_batch_aware
from bixverse._core.qc import Direction, gene_set_proportions, run_cell_qc
from bixverse._core.single_cells import SingleCells
from bixverse._core.subset import ScOrScSubset
from bixverse._validate import Verbose
from bixverse.params import (
    HvgParams,
    MinQualityParams,
    NeighboursParams,
    PcaParams,
    ScdblfinderParams,
    ScrubletParams,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    import manifolds_rs as mf

logger = logging.getLogger(__name__)

# var columns that can hold gene symbols; a 10x MTX load calls them `column1`
SYMBOL_COLUMNS = ("gene_name", "gene_symbols", "symbol", "feature_name", "column1")

# the batch-corrected embeddings `bv.integrate`, `bv.annotate` and `bv.nn` write
# shortcut: a fixed list, an embedding under another name is not asked about
CORRECTED = (
    "harmony",
    "harmony_v1",
    "mnn",
    "cca",
    "rpca",
    "symphony",
    "scvi",
    "scanvi",
)

###############
# Load and QC #
###############


@beartype
def load(
    directory: Path | str,
    path: Path | str,
    *,
    qc_params: MinQualityParams | None = None,
    overwrite: bool = False,
    verbose: Verbose = True,
) -> SingleCells:
    """Load one h5ad, Zarr, 10x h5 or Cell Ranger directory by its format.

    Cells and genes below `qc_params` are dropped while loading, and the counts
    log-normalised. The raw counts stay available. Only gene expression is
    loaded from 10x output: antibodies, peaks and the like are left out with a
    warning, so they never count towards the library size.

    Args:
        directory: The experiment directory, created if missing.
        path: An `.h5ad` file, a `.zarr` store, a 10x `.h5` file, or a directory
            with the Cell Ranger matrix, barcodes and features.
        qc_params: Cell and gene thresholds and the target size. `None` uses the
            defaults.
        overwrite: Replace an experiment already in `directory`.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail where the
            method has it.

    Returns:
        The experiment.

    Raises:
        FileExistsError: If `directory` holds an experiment and `overwrite` is
            false. `bv.io.load_existing(directory)` reopens it.
        ValueError: On an unknown file type, or 10x output without gene expression.

    Examples:
        >>> sc = bv.st.load("experiments/pbmc", "filtered_feature_bc_matrix.h5")
    """
    path = Path(path).expanduser()
    kwargs: dict[str, Any] = {
        "qc": qc_params,
        "overwrite": overwrite,
        "verbose": verbose,
    }
    suffix = path.suffix.lower()
    if suffix in (".h5ad", ".zarr"):
        return load_h5ad(directory, path, **kwargs)
    if suffix == ".h5":
        return load_tenx_h5(directory, path, **kwargs)
    if not path.is_dir():
        raise ValueError(
            f"'{path}' is not an .h5ad, .zarr, 10x .h5 or Cell Ranger directory. "
            "See bv.io for the other loaders."
        )
    files = get_cell_ranger_params(path)
    var = pl.read_csv(
        files.path_var,
        has_header=False,
        separator=plain_text_delimiter(Path(files.path_var)),
        infer_schema=False,
    )
    var.columns = ["gene_id", *(f"column{i}" for i in range(1, var.width))]
    # Cell Ranger v2 has no feature type, and is gene expression alone
    kinds = var.get_column("column2", default=pl.Series(["Gene Expression"]))
    genes = kinds == "Gene Expression"
    if genes.all():
        return load_mtx(directory, files, **kwargs)
    if not genes.any():
        raise ValueError(
            f"'{path}' holds no 'Gene Expression' features. bv.io.load_mtx loads "
            "a folder as it is."
        )
    other = kinds.filter(~genes).value_counts(sort=True).rows()
    warnings.warn(
        f"Leaving out {', '.join(f'{n} {kind}' for kind, n in other)} features.",
        stacklevel=2,
    )
    # shortcut: the matrix is held in memory, until load_mtx can pick features
    counts = read_mtx_csr(files.path_mtx).scipy_csr()[:, genes.to_numpy()]
    cells = pl.read_csv(files.path_obs, has_header=False, new_columns=["cell_id"])
    return load_csr(directory, counts, cells, var.filter(genes), **kwargs)


@beartype
def _claim_obs(sc: ScOrScSubset, names: Sequence[str], overwrite: bool) -> pl.DataFrame:
    """The values of obs columns about to be written, for the cells not kept.

    Raises:
        ValueError: If a column exists and `overwrite` is false.
    """
    # DuckDB does not tell column names apart by case
    lower = [x.lower() for x in names]
    have = [c for c in sc.obs_columns() if c.lower() in lower]
    if have and not (overwrite and set(have) <= set(names)):
        raise ValueError(
            f"obs already holds {', '.join(have)}. Pass another key_added"
            + ("." if overwrite else ", or overwrite=True to replace the kept cells.")
        )
    kept = pl.Series(sc.cells_to_keep).implode()
    return sc.obs(cols=["cell_idx", *have]).filter(~pl.col("cell_idx").is_in(kept))


@beartype
def _mito_genes(sc: SingleCells, prefix: str, column: str | None) -> list[str]:
    """Ids of the genes whose symbol, or else id, starts with `prefix`, any case.

    Raises:
        ValueError: If the var column is missing or no gene matches.
    """
    var = sc.var()
    if column is not None and column not in var.columns:
        raise ValueError(f"No var column {column!r}; var has {var.columns}.")
    tried = [column] if column else [*SYMBOL_COLUMNS, "gene_id"]
    for c in (c for c in tried if c in var.columns):
        symbols = var[c].cast(pl.String).str.to_uppercase()
        hit = symbols.str.starts_with(prefix.upper()).fill_null(False)
        if hit.any():
            return var["gene_id"].filter(hit).to_list()
    raise ValueError(
        f"No gene symbol starts with {prefix!r}; var has {var.columns}. Pass "
        "gene_symbols=, or mito_prefix=None to leave the metric out."
    )


def _override(params, **given):
    """`params` with the arguments that were given."""
    cut = given.get("manual_threshold")
    if cut is not None and not 0 <= cut <= 1:
        raise ValueError("manual_threshold is a score from 0 to 1.")
    return replace(params, **{k: v for k, v in given.items() if v is not None})


@beartype
def _write_doublets(
    sc: SingleCells,
    res: doublets.ScrubletRes | doublets.ScDblFinderRes,
    call: str,
    key_added: str,
    rest: pl.DataFrame,
) -> None:
    calls = doublets.get_data(res).select(
        "cell_idx",
        pl.col(call).alias(key_added),
        pl.col("doublet_score").alias(f"{key_added}_score"),
    )
    sc.add_obs(pl.concat([calls, rest], how="diagonal_relaxed"))
    logger.info(
        "%s: %d of %d cells flagged.", key_added, calls[key_added].sum(), calls.height
    )


@beartype
def qc(
    sc: SingleCells,
    *,
    batch_key: str | None = None,
    mito_prefix: str | None = "MT-",
    gene_symbols: str | None = None,
    threshold: float | int = 3.0,
    max_mito: float | int | None = None,
    key_added: str = "qc_outlier",
    overwrite: bool = False,
) -> None:
    """Flag low-quality cells.

    Flags low library size, few detected genes and a high mitochondrial share.
    Writes the flag to obs column `key_added` and the share to
    `<key_added>_mito`. Only the kept cells are written, the others keep their
    values. To remove the flagged cells use `filter_cells`.

    A metric whose MAD is 0, such as the mitochondrial share in nuclei, flags no
    cell and warns: its threshold would be the median itself.

    Args:
        sc: The experiment.
        batch_key: obs column to run the MAD within, such as the sample.
        mito_prefix: Symbol prefix of the mitochondrial genes, any case. `None`
            leaves the metric out, for data without mitochondrial genes (some
            nuclei or pre-filtered data).
        gene_symbols: var column with the symbols. `None` looks in the usual ones
            and then the gene ids.
        threshold: MADs from the median beyond which a cell is flagged.
        max_mito: Fixed cutoff for the mitochondrial share, such as `0.15` for 15%.
            Only cells above it are flagged for their share, in every batch, and
            the other metrics keep the MADs. `None` uses the MADs here too.
        key_added: The obs column to write.
        overwrite: Replace the columns if they exist.

    Raises:
        ValueError: If `max_mito` is not between 0 and 1 or comes without
            `mito_prefix`, no gene matches `mito_prefix`, a column is missing,
            `batch_key` has NULLs, or the columns exist and `overwrite` is false.

    Examples:
        >>> bv.st.qc(sc, batch_key="sample_id", max_mito=0.15)
        >>> bv.st.filter_cells(sc, ~pl.col("qc_outlier"))
    """
    if max_mito is not None and (mito_prefix is None or not 0 <= max_mito <= 1):
        raise ValueError("max_mito is a share from 0 to 1 and needs mito_prefix.")
    if batch_key is not None:
        _require_columns(sc, [batch_key])
        if sc.obs(cols=[batch_key], filtered=True)[batch_key].null_count():
            raise ValueError(f"{batch_key!r} has missing values in kept cells.")
    mito = f"{key_added}_mito"
    genes = [] if mito_prefix is None else _mito_genes(sc, mito_prefix, gene_symbols)
    written = [key_added, mito] if genes else [key_added]
    rest = _claim_obs(sc, written, overwrite)
    directions: dict[str, Direction] = {"log10_lib_size": "below", "log10_nnz": "below"}
    if genes:
        if max_mito is None:
            directions[mito] = "above"
        # under another name first: it clears the values of the other cells
        temporary = f"_mito_{uuid4().hex}"
        try:
            gene_set_proportions(sc, {temporary: genes}, verbose=False)
            obs = sc.obs(filtered=True).with_columns(pl.col(temporary).alias(mito))
        finally:
            if temporary in sc.obs_columns():
                sc.drop_obs_cols([temporary])
    else:
        obs = sc.obs(filtered=True)
    obs = obs.with_columns(pl.col("lib_size", "nnz").log10().name.prefix("log10_"))
    res = run_cell_qc(
        {m: obs[m].to_numpy() for m in directions},
        obs["cell_idx"].to_numpy(),
        directions=directions,
        threshold=float(threshold),
        groups=obs[batch_key] if batch_key else None,
    )
    batch = pl.col(batch_key) if batch_key else pl.lit(0)
    flagged = np.zeros(obs.height, dtype=bool)
    for m in directions:
        spread = (pl.col(m) - pl.col(m).median().over(batch)).abs()
        flat = obs.select((spread.median().over(batch) == 0).alias("flat"))["flat"]
        if flat.any():
            where = obs[batch_key].filter(flat).unique().to_list() if batch_key else ""
            warnings.warn(
                f"The MAD of {m} is 0{f' in {where}' if where else ''}, so it flags "
                "no cell there.",
                stacklevel=2,
            )
        flagged |= res.outlier_mat[m] & ~flat.to_numpy()
    if max_mito is not None:
        flagged |= obs[mito].to_numpy() > max_mito
    calls = obs.select("cell_idx", *written[1:]).with_columns(
        pl.Series(key_added, flagged)
    )
    sc.add_obs(pl.concat([calls, rest], how="diagonal_relaxed"))
    logger.info("%s: %d of %d cells flagged.", key_added, flagged.sum(), obs.height)


@beartype
def scrublet(
    sc: SingleCells,
    *,
    batch_key: str | None = None,
    expected_doublet_rate: float | int | None = None,
    manual_threshold: float | int | None = None,
    scrublet_params: ScrubletParams | None = None,
    seed: int = 42,
    key_added: str = "predicted_doublet",
    overwrite: bool = False,
    verbose: Verbose = True,
) -> None:
    """Flag doublets with Scrublet.

    Writes the calls to obs column `key_added` and the scores to
    `<key_added>_score`. Only the kept cells are written, the others keep their
    values. To remove the doublets use `filter_cells`. For the full record,
    thresholds included, use `bv.doublets.scrublet`.

    Args:
        sc: The experiment.
        batch_key: obs column to run within. Doublets form within a capture, so
            this is the lane or library, not the donor when donors were pooled.
        expected_doublet_rate: Share of cells you expect to be doublets, from
            the cell loading. `None` keeps the value of `scrublet_params`, 0.1
            by default. The same rate applies to every batch.
        manual_threshold: Flag cells with a score above this, from 0 to 1, when
            the automatic threshold does not fit. `None` keeps the value of
            `scrublet_params`, unset by default.
        scrublet_params: Every other setting. The two arguments above override it.
        seed: Seed.
        key_added: The obs column to write. `scdblfinder` writes the same one, so
            give another name to keep both calls.
        overwrite: Replace the columns if they exist.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail where the
            method has it.

    Raises:
        ValueError: If the columns exist and `overwrite` is false, `batch_key` has
            missing values, a batch has fewer than 50 cells, or a value is out of
            range.

    Examples:
        >>> bv.st.scrublet(sc, batch_key="lane", expected_doublet_rate=0.08)
        >>> bv.st.filter_cells(sc, ~pl.col("predicted_doublet"))
    """
    params = _override(
        scrublet_params or ScrubletParams(),
        expected_doublet_rate=expected_doublet_rate,
        manual_threshold=manual_threshold,
    )
    score = f"{key_added}_score"
    rest = _claim_obs(sc, [key_added, score], overwrite)
    res = doublets.scrublet(
        sc, scrublet_params=params, seed=seed, group_by=batch_key, verbose=verbose
    )
    _write_doublets(sc, res, "doublet", key_added, rest)


@beartype
def scdblfinder(
    sc: SingleCells,
    *,
    batch_key: str | None = None,
    expected_doublet_rate: float | int | None = None,
    manual_threshold: float | int | None = None,
    scdblfinder_params: ScdblfinderParams | None = None,
    seed: int = 42,
    key_added: str = "predicted_doublet",
    overwrite: bool = False,
    verbose: Verbose = True,
) -> None:
    """Flag doublets with scDblFinder.

    Simulates doublets and trains a classifier to tell them from the cells.
    Writes the calls to obs column `key_added` and the scores to
    `<key_added>_score`. Only the kept cells are written, the others keep their
    values. To remove the doublets use `filter_cells`. For the full record,
    thresholds included, use `bv.doublets.scdblfinder`.

    Args:
        sc: The experiment.
        batch_key: obs column to run within. Doublets form within a capture, so
            this is the lane or library, not the donor when donors were pooled.
        expected_doublet_rate: Share of cells you expect to be doublets, from
            the cell loading. `None` keeps the value of `scdblfinder_params`,
            by default 0.8% per 1,000 cells of the batch,
            and at most 0.5.
        manual_threshold: Flag cells with a score above this, from 0 to 1, in
            place of the threshold set by the expected rate. `None` keeps the value
            of `scdblfinder_params`, unset by default.
        scdblfinder_params: Every other setting. The two arguments above override
            it.
        seed: Seed.
        key_added: The obs column to write. `scrublet` writes the same one, so
            give another name to keep both calls.
        overwrite: Replace the columns if they exist.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail where the
            method has it.

    Raises:
        ValueError: If the columns exist and `overwrite` is false, `batch_key` has
            missing values, a batch has fewer than 50 cells, or a value is out of
            range.

    Examples:
        >>> bv.st.scdblfinder(sc, batch_key="lane")
        >>> bv.st.filter_cells(sc, ~pl.col("predicted_doublet"))
    """
    params = _override(
        scdblfinder_params or ScdblfinderParams(),
        expected_doublet_rate=expected_doublet_rate,
        manual_threshold=manual_threshold,
    )
    score = f"{key_added}_score"
    rest = _claim_obs(sc, [key_added, score], overwrite)
    res = doublets.scdblfinder(
        sc, scdblfinder_params=params, seed=seed, group_by=batch_key, verbose=verbose
    )
    _write_doublets(sc, res, "predicted_doublets", key_added, rest)


@beartype
def filter_cells(sc: SingleCells, predicate: pl.Expr) -> None:
    """Keep only the cells for which an obs expression is true.

    Calls stack, and nothing leaves the store: `sc.reset_cells_to_keep()`
    restores every cell. The HVG selection is cleared, as it describes the
    cells before the filter.

    Args:
        sc: The experiment.
        predicate: A boolean polars expression over obs columns.

    Raises:
        TypeError: If the expression is not boolean.
        ValueError: If it is NULL for a kept cell, or no cell is left.

    Examples:
        >>> bv.st.filter_cells(sc, ~pl.col("qc_outlier"))
        >>> bv.st.filter_cells(sc, pl.col("lib_size") > 500)
    """
    obs = sc.obs(filtered=True)
    keep = obs.select(predicate.alias("keep"))["keep"]
    if keep.dtype != pl.Boolean:
        raise TypeError(f"The filter must be boolean, got {keep.dtype}.")
    if keep.null_count():
        raise ValueError(
            f"The filter is NULL for {keep.null_count()} kept cells; decide for "
            "them with .fill_null()."
        )
    if len(keep) != obs.height:
        raise ValueError("The filter must give one value per cell.")
    sc.set_cells_to_keep(obs["cell_idx"].filter(keep).to_numpy())
    if not keep.all():
        sc.map.hvg = None
    logger.info("filter_cells: kept %d of %d cells.", keep.sum(), obs.height)


#####################
# Embed and cluster #
#####################


@beartype
def hvg(
    sc: ScOrScSubset,
    *,
    n_top_genes: int = 2000,
    batch_key: str | None = None,
    hvg_params: HvgParams | None = None,
    verbose: Verbose = True,
) -> None:
    """Select highly variable genes into `sc.map.hvg`.

    With `batch_key` the genes are ranked by their average score over the
    batches, so the selection holds exactly `n_top_genes`. For the union or the
    intersection over batches use `bv.pp.find_hvg_batch_aware`.

    Args:
        sc: The experiment or a subset.
        n_top_genes: Number of genes to select.
        batch_key: obs column to score the genes within.
        hvg_params: The parameters. `None` uses the defaults.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail where the
            method has it.

    Examples:
        >>> bv.st.hvg(sc, batch_key="sample_id")
    """
    if not 1 <= n_top_genes <= sc.n_genes:
        raise ValueError(f"n_top_genes must be in [1, {sc.n_genes}].")
    if batch_key is None:
        find_hvg(sc, hvg_no=n_top_genes, hvg_params=hvg_params, verbose=verbose)
    else:
        sc.map.hvg = find_hvg_batch_aware(
            sc,
            batch_key,
            hvg_no=n_top_genes,
            gene_comb_method="average",
            hvg_params=hvg_params,
            verbose=verbose,
        ).hvg_gene_idx
    used = sc.cache.pca_genes
    if used is not None and not np.array_equal(np.sort(used), np.sort(sc.map.hvg)):
        warnings.warn(
            "The cached PCA was built on other genes. Run bv.st.pca(sc) again.",
            stacklevel=3,
        )


@beartype
def pca(
    sc: ScOrScSubset,
    *,
    n_comps: int = 30,
    pca_params: PcaParams | None = None,
    seed: int = 42,
    verbose: Verbose = True,
) -> None:
    """PCA over the kept cells and the selected genes.

    Args:
        sc: The experiment or a subset.
        n_comps: Number of components.
        pca_params: The parameters. `None` uses the defaults.
        seed: Seed.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail where the
            method has it.

    Raises:
        ValueError: If no highly variable genes are selected.

    Examples:
        >>> bv.st.hvg(sc)
        >>> bv.st.pca(sc)
    """
    if sc.map.hvg is None:
        raise ValueError("No highly variable genes selected. Run bv.st.hvg(sc) first.")
    calculate_pca(sc, n_comps, pca_params=pca_params, seed=seed, verbose=verbose)


@beartype
def neighbours(
    sc: ScOrScSubset,
    *,
    use_rep: str | None = None,
    n_neighbors: int | None = None,
    knn_method: Literal[
        "kmknn", "hnsw", "annoy", "nndescent", "pipnn", "ivf", "exhaustive"
    ]
    | None = None,
    neighbours_params: NeighboursParams | None = None,
    seed: int = 42,
    verbose: Verbose = True,
) -> None:
    """The kNN and the neighbour graph over an embedding.

    Args:
        sc: The experiment or a subset.
        use_rep: `"pca"` or the name of a cached embedding. `None` is the PCA,
            and an error when a batch-corrected embedding exists, so that you
            choose.
        n_neighbors: Neighbours per cell, the cell itself not counted. `None` is
            the `k` of `neighbours_params`, 15 by default.
        knn_method: How the neighbours are searched. `"kmknn"` (the default) and
            `"exhaustive"` are exact; `"hnsw"`, `"annoy"`, `"nndescent"`,
            `"pipnn"` and `"ivf"` are approximate, with their tuning in
            `neighbours_params`. `None` keeps the one of `neighbours_params`.
        neighbours_params: The parameters. `None` uses the defaults.
        seed: Seed.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail where the
            method has it.

    Raises:
        ValueError: If the embedding is absent or stale, `use_rep` is needed to choose
            one, or `n_neighbors` differs from the `k` of a given `neighbours_params`.

    Examples:
        >>> bv.integrate.harmony(sc, "sample_id")
        >>> bv.st.neighbours(sc, use_rep="harmony", knn_method="hnsw")
    """
    if n_neighbors is not None:
        if neighbours_params is None:
            neighbours_params = NeighboursParams(k=n_neighbors)
        elif neighbours_params.k != n_neighbors:
            raise ValueError(
                f"n_neighbors={n_neighbors} but neighbours_params has "
                f"k={neighbours_params.k}. Set one of the two."
            )
    neighbours_params = _override(
        neighbours_params or NeighboursParams(), knn_method=knn_method
    )
    corrected = [x for x in CORRECTED if x in sc.cache.embeddings]
    if use_rep is None and corrected:
        raise ValueError(
            f"{', '.join(corrected)} is cached next to the PCA. Pass "
            f"use_rep={corrected[0]!r} or use_rep='pca'."
        )
    rep = use_rep or "pca"
    embedding = _embedding(sc, rep)
    if embedding is None:
        raise ValueError(f"No embedding {rep!r} in the experiment.")
    if sc.cache.artefacts()[rep] is None:
        # set by hand: without a stamp the kNN forgets what it was built on
        if len(embedding) != sc.n_cells:
            raise ValueError(
                f"{rep!r} has {len(embedding)} rows for {sc.n_cells} kept cells."
            )
        sc.stamp(rep)
    find_neighbours(
        sc,
        embd_to_use=rep,
        neighbours_params=neighbours_params,
        seed=seed,
        verbose=verbose,
    )


@beartype
def cluster(
    sc: ScOrScSubset,
    *,
    resolution: float | int = 1.0,
    key_added: str = "leiden",
    seed: int = 42,
) -> None:
    """Leiden clusters of the neighbour graph, in obs column `key_added`.

    A rerun on the same cells replaces the column.

    Args:
        sc: The experiment or a subset.
        resolution: Higher gives more clusters.
        key_added: The obs column to write.
        seed: Seed.

    Raises:
        ValueError: If the graph is absent or stale, or `key_added` is a column
            that clustering did not write or holds values for cells outside the current
            selection.

    Examples:
        >>> bv.st.cluster(sc, resolution=0.5)
    """
    if sc.cache.connectivities is None:
        raise ValueError("No neighbour graph cached. Run bv.st.neighbours(sc) first.")
    if key_added in sc.obs_columns() and key_added not in sc._cluster_columns():
        raise ValueError(
            f"obs column {key_added!r} was not written by clustering. "
            "Pass another key_added."
        )
    rest = _claim_obs(sc, [key_added], overwrite=True)
    if key_added in rest.columns and rest[key_added].count():
        raise ValueError(
            f"obs column {key_added!r} holds values for {rest[key_added].count()} "
            "cells outside the current selection. Pass another key_added, or drop "
            "the column with sc.drop_obs_cols."
        )
    find_clusters(sc, res=float(resolution), name=key_added, seed=seed)


@beartype
def umap(
    sc: ScOrScSubset,
    *,
    key_added: str = "umap",
    umap_params: object | None = None,
) -> None:
    """UMAP of the cached neighbours, in `sc.cache.embeddings[key_added]`.

    Needs the `embed` extra.

    Args:
        sc: The experiment or a subset.
        key_added: The embedding name to write.
        umap_params: A `manifolds_rs.UMAP`, see `bv.embed.umap_defaults`. `None`
            uses the defaults.

    Raises:
        ValueError: If there are no neighbours or they are stale.

    Examples:
        >>> bv.st.neighbours(sc)
        >>> bv.st.umap(sc)
    """
    from bixverse.embed import umap as embed_umap

    if sc.cache.knn is None:
        raise ValueError("No neighbours cached. Run bv.st.neighbours(sc) first.")
    embed_umap(
        sc,
        embd_to_use=_knn_source(sc),
        slot_name=key_added,
        # `object` in the signature: manifolds_rs is an optional extra
        params=cast("mf.UMAP | None", umap_params),
    )


@beartype
def _knn_source(sc: ScOrScSubset) -> str:
    """The embedding the cached kNN was built on, `"pca"` if it is not known."""
    stamps = sc.cache.stamps
    parents = stamps["knn"].parents if "knn" in stamps else ()
    return next(
        (x for x in sc.cache.embeddings if x in stamps and stamps[x].id in parents),
        "pca",
    )


################
# Differential #
################


@beartype
def markers(
    sc: ScOrScSubset,
    groupby: str,
    *,
    min_prop: float | int = 0.05,
    verbose: Verbose = True,
) -> pl.DataFrame:
    """Marker genes of every group against the rest, by Wilcoxon test.

    Cells count as replicates here, so this describes clusters. To compare
    conditions use `pseudobulk_de`. The test is one-sided, for genes up in the
    group: genes that are down mostly get p-values near 1.

    Args:
        sc: The experiment or a subset.
        groupby: obs column with the groups, such as the clusters.
        min_prop: Least share of expressing cells in either group.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail where the
            method has it.

    Returns:
        The table of `bv.de.find_all_markers`: `grp`, `gene_id`, `lfc` (the
        difference of the mean log-normalised values, not log2), `prop1`, `prop2`,
        `mean1`, `mean2`, `z_scores`, `p_values` and `fdr`, with `gene_name` when var
        has the symbols.

    Examples:
        >>> res = bv.st.markers(sc, "leiden")
    """
    _require_columns(sc, [groupby])
    if sc.obs(cols=[groupby])[groupby].dtype.is_float():
        raise ValueError(f"{groupby!r} is a float column, not a grouping.")
    return _add_gene_names(
        sc, find_all_markers(sc, groupby, min_prop=float(min_prop), verbose=verbose)
    )


@beartype
def _add_gene_names(sc: ScOrScSubset, table: pl.DataFrame) -> pl.DataFrame:
    """`gene_name` after `gene_id`, from the first of `SYMBOL_COLUMNS` in var.

    NULL for a gene id that occurs more than once with different symbols.
    """
    var = sc.var()
    symbols = next((c for c in SYMBOL_COLUMNS if c in var.columns), None)
    if symbols is None:
        return table
    names = (
        var.select("gene_id", pl.col(symbols).alias("gene_name"))
        .unique()
        .filter(pl.len().over("gene_id") == 1)
    )
    table = table.join(names, on="gene_id", how="left", maintain_order="left")
    at = table.columns.index("gene_id")
    return table.select(
        *table.columns[: at + 1],
        "gene_name",
        pl.all().exclude(*table.columns[: at + 1], "gene_name"),
    )
