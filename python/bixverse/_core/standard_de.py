"""One-call condition comparisons on top of the explicit functions."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Literal, cast

import numpy as np
import polars as pl
from beartype import beartype

from bixverse._bixverse import BixverseError
from bixverse._core.de import (
    NEBULA_FAILED_CONVERGENCE,
    _formula_terms,
    _model_matrix,
    _require_columns,
    get_pseudobulked,
    pseudobulk_dge,
)
from bixverse._core.de import nebula as de_nebula
from bixverse._core.single_cells import Selection
from bixverse._core.standard import _add_gene_names
from bixverse._core.subset import ScOrScSubset
from bixverse._validate import Verbose
from bixverse.params import EdgerQlParams, NebulaParams


def _three(compare: Sequence[str]) -> Sequence[str]:
    if len(compare) != 3:
        raise ValueError("compare needs (column, level, reference).")
    return compare


@beartype
def _compared_obs(
    sc: ScOrScSubset,
    keys: Sequence[str],
    formula: str,
    compare: tuple[str, ...] | list[str],
    categories: Sequence[str] = (),
) -> pl.DataFrame:
    """The kept cells with every column a comparison reads, missing values out.

    `categories` are cast to text.

    Raises:
        ValueError: On a missing column or level, or a compared column that is
            numeric or not in the design.
    """
    column, level, reference = _three(compare)
    terms = _formula_terms(formula)
    if column not in terms:
        raise ValueError(f"The design {formula!r} does not hold {column!r}.")
    if level == reference:
        raise ValueError("compare needs two different levels.")
    cols = list(dict.fromkeys([*keys, *terms]))
    _require_columns(sc, cols)
    obs = sc.obs(
        cols=list(dict.fromkeys(["cell_idx", "cell_id", "lib_size", *cols])),
        filtered=True,
    ).fill_nan(None)
    complete = obs.drop_nulls(cols).with_columns(pl.col(categories).cast(pl.String))
    if complete.height < obs.height:
        warnings.warn(
            f"Leaving out {obs.height - complete.height} cell(s) with a missing "
            f"value in {', '.join(cols)}.",
            stacklevel=3,
        )
    if complete[column].dtype.is_numeric():
        raise ValueError(f"{column!r} is numeric; compare takes a categorical column.")
    if ints := [c for c in terms if complete[c].dtype.is_integer()]:
        warnings.warn(
            f"{', '.join(ints)}: an integer column enters the design as a slope. "
            "Cast it to text to use it as a category.",
            stacklevel=3,
        )
    levels = complete[column].cast(pl.String).unique().sort().to_list()
    if absent := {level, reference} - set(levels):
        raise ValueError(f"{sorted(absent)} not in {column!r}, which holds {levels}.")
    return complete


@beartype
def pseudobulk_de(
    sc: ScOrScSubset,
    sample_key: str | Sequence[str],
    *,
    compare: tuple[str, ...] | list[str],
    design: str | None = None,
    groupby: str | None = None,
    subject_key: str | None = None,
    min_subjects: int = 2,
    min_cells: int = 10,
    edger_params: EdgerQlParams | None = None,
    verbose: Verbose = True,
) -> pl.DataFrame:
    """Compare two conditions on pseudobulks with edgeR, per population.

    Builds the samples and the design from obs and hands them to
    `bv.de.pseudobulk_dge`. The FDR is corrected within each population. One
    that cannot be tested is skipped with a warning.

    Args:
        sc: The experiment or a subset.
        sample_key: obs column(s) whose combinations are the pseudobulk
            samples, the units that are summed. Always categories in the design,
            integers included.
        compare: The obs column to test, the level and its reference.
        design: Additive formula over obs columns that are constant within a
            sample, such as `"~ donor + stim"`. Numeric columns outside
            `sample_key` enter as slopes. `None` is the compared column alone,
            refused when it would drop the pairing of repeated samples.
        groupby: Optional obs column of populations, each tested on its own.
        subject_key: obs column with the independent subject (donor) a sample
            comes from. edgeR takes every sample as independent, so this warns
            when a subject has several samples in a level. `None` counts each
            sample as a subject.
        min_subjects: Fewest subjects per level for a population to be tested.
        min_cells: Samples with fewer cells in a population are dropped there.
        edger_params: See `bv.de.run_edger_ql`.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail where the
            method has it.

    Returns:
        `group` (with `groupby`), `gene_id`, `gene_name` (when var has the
        symbols), `log2_fc` (positive is up in the level), `log_cpm`, `f_stat`,
        `p_value`, `fdr`, `n_samples_level`, `n_samples_reference` and, with
        `subject_key`, `n_subjects_level` and `n_subjects_reference`.

    Raises:
        ValueError: On missing columns or levels, a compared column that is
            numeric or not in the design, a design column that varies within a
            sample, or if no population can be tested.

    Examples:
        >>> res = bv.st.pseudobulk_de(
        ...     sc,
        ...     ["donor", "stim"],
        ...     design="~ donor + stim",
        ...     compare=("stim", "stim", "ctrl"),
        ...     groupby="cell_type",
        ...     subject_key="donor",
        ... )
    """
    column, level, reference = _three(compare)
    if min_subjects < 1 or min_cells < 1:
        raise ValueError("min_subjects and min_cells must be at least 1.")
    sample = [sample_key] if isinstance(sample_key, str) else list(sample_key)
    formula = f"~ {column}" if design is None else design
    terms = _formula_terms(formula)
    if not sample:
        raise ValueError("Pass a sample_key.")
    keys = list(dict.fromkeys([*sample, *([groupby] if groupby else [])]))
    subject = [subject_key] if subject_key else []
    read = list(dict.fromkeys([*keys, *subject]))
    categories = list(dict.fromkeys([*sample, *subject]))
    obs = _compared_obs(sc, read, formula, compare, categories=categories)

    # the reference comes first, so the level has its own coefficient
    text = obs[column].cast(pl.String)
    others = sorted(set(text) - {level, reference})
    obs = obs.with_columns(text.cast(pl.Enum([reference, level, *others])))

    fixed = [t for t in dict.fromkeys([*terms, *subject]) if t not in keys]
    units = obs.group_by(keys).agg(
        "cell_idx",
        *(pl.col(t).first() for t in fixed),
        *(pl.col(t).n_unique().alias(f"n_unique {t}") for t in fixed),
    )
    varying = [t for t in fixed if (units[f"n_unique {t}"] > 1).any()]
    if varying:
        raise ValueError(
            f"{', '.join(varying)} vary within a sample of {', '.join(sample)}. "
            "Add them to sample_key."
        )
    units = units.sort(keys)
    if design is None:
        both = units.filter(pl.col(column).cast(pl.String).is_in([level, reference]))
        rest = [
            k
            for k in categories
            if k != column
            and (both.group_by(k).agg(pl.col(column).n_unique())[column] > 1).any()
        ]
        if rest:
            raise ValueError(
                f"Values of {', '.join(rest)} are seen in both levels of {column!r}. "
                f'Pass design="~ {" + ".join([*rest, column])}" to adjust for them, '
                f'or "~ {column}" to ignore them.'
            )

    tables, skipped, repeated = [], [], []
    for pop in units.partition_by(groupby, maintain_order=True) if groupby else [units]:
        name = str(pop[groupby][0]) if groupby else "All cells"
        pop = pop.filter(pl.col("cell_idx").list.len() >= min_cells)
        sides = [pop.filter(pl.col(column) == x) for x in (level, reference)]
        n_samples = [x.height for x in sides]
        n_subjects = (
            [x[subject_key].n_unique() for x in sides] if subject_key else n_samples
        )
        mm, names = (
            _model_matrix(pop, formula) if pop.height else (np.empty((0, 1)), [])
        )
        why = None
        if min(n_subjects) < min_subjects:
            why = (
                f"{n_subjects[0]} {level!r} and {n_subjects[1]} {reference!r} "
                f"{'subjects' if subject else 'samples'}, needs {min_subjects}"
            )
        elif pop.height <= mm.shape[1]:
            why = f"{pop.height} samples for {mm.shape[1]} coefficients"
        elif np.linalg.matrix_rank(mm) < mm.shape[1]:
            why = f"the design {names} is rank deficient"
        if why:
            skipped.append(f"{name}: {why}")
            continue
        if n_subjects != n_samples:
            repeated.append(name)
        try:
            res = pseudobulk_dge(
                sc,
                {str(i): cells.to_numpy() for i, cells in enumerate(pop["cell_idx"])},
                pl.DataFrame(mm, schema=names),
                coef=f"{column}{level}",
                edger_params=edger_params,
                verbose=verbose,
            )
        except BixverseError as e:
            # shortcut: matched on the Rust message, until it has its own error type
            if "No genes survived" not in str(e):
                raise
            skipped.append(f"{name}: {e}")
            continue
        tables.append(
            res.select(
                *([pl.lit(name).alias("group")] if groupby else []),
                pl.col("feature_id").alias("gene_id"),
                pl.col("log_fc").alias("log2_fc"),
                pl.col("log_cpm", "f_stat", "p_value", "fdr"),
                **_counts("samples", n_samples),
                **(_counts("subjects", n_subjects) if subject else {}),
            )
        )
    if repeated:
        warnings.warn(
            f"Some {subject_key!r} have several samples in a level "
            f"({', '.join(repeated)}), which edgeR takes as independent. "
            "Leave out of sample_key what splits them to sum them instead.",
            stacklevel=2,
        )
    return _finish(sc, tables, skipped)


@beartype
def _counts(what: str, n: Sequence[int]) -> dict[str, pl.Expr]:
    """The replicate counts of the level and of the reference, as columns."""
    return {
        f"n_{what}_level": pl.lit(n[0], dtype=pl.UInt32),
        f"n_{what}_reference": pl.lit(n[1], dtype=pl.UInt32),
    }


@beartype
def _finish(
    sc: ScOrScSubset, tables: list[pl.DataFrame], skipped: list[str]
) -> pl.DataFrame:
    """One table of all populations, warning about the skipped ones.

    Raises:
        ValueError: If no population was tested.
    """
    if not tables:
        raise ValueError(f"Nothing can be tested. {'; '.join(skipped)}.")
    if skipped:
        warnings.warn(f"Skipped {'; '.join(skipped)}.", stacklevel=3)
    return _add_gene_names(sc, pl.concat(tables))


@beartype
def nebula(
    sc: ScOrScSubset,
    subject_key: str,
    *,
    compare: tuple[str, ...] | list[str],
    design: str | None = None,
    groupby: str | None = None,
    genes_to_use: Selection | None = None,
    min_subjects: int = 3,
    min_cells: int = 10,
    offset: Literal["library", "adjusted"] = "library",
    nebula_params: NebulaParams | None = None,
    verbose: Verbose = True,
) -> pl.DataFrame:
    """Compare two conditions on single cells with NEBULA, per population.

    A mixed model with the subject as a random intercept, see `bv.de.nebula`,
    whose estimates, p-values and FDR are returned as they are. The FDR covers
    the genes tested in a population. A population that cannot be tested is
    skipped with a warning.

    The subjects are the replicates, not the cells. For a variable that differs
    between subjects the NEBULA authors ask for more than 30 of them, and point to
    methods for small samples, such as edgeR (`pseudobulk_de`), when there are very
    few. When subjects are seen in both levels, a response that differs between
    them is not modelled.

    Args:
        sc: The experiment or a subset.
        subject_key: obs column with the subject (donor).
        compare: The obs column to test, the level and its reference.
        design: Additive formula over obs columns, without the subject. Numeric
            columns enter as slopes. `None` is the compared column alone.
        groupby: Optional obs column of populations, each tested on its own.
        genes_to_use: 0-based gene indices or ids. `None` fits every gene that
            passes the expression filter of `nebula_params`.
        min_subjects: Fewest subjects per level for a population to be tested.
            `NebulaParams.min_subjects` is separate: it filters genes.
        min_cells: A subject with fewer cells in a level and population is
            dropped there.
        offset: `"library"` is the library size, as in `bv.de.nebula`.
            `"adjusted"` multiplies it by one factor per subject and level, the
            median ratio of its pseudobulk to the geometric mean of all. That
            assumes that most genes do not change, or change evenly up and down,
            and uses only the genes seen in every subject and level, at least 10.
            A global shift in expression would be removed with it.
            `"adjusted"` cannot be combined with `nebula_params.norm_method`.
        nebula_params: The parameters. `None` uses the defaults.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail where the
            method has it.

    Returns:
        `group` (with `groupby`), `gene_id`, `gene_name` (when var has the
        symbols), `log2_fc` (positive is up in the level) and `log2_fc_se`, then
        the columns of `bv.de.nebula`: `z`, `p_value`, `fdr`, the overdispersions,
        `convergence` (-20 and below did not converge well) and `sigma_at_bound`.
        Last, `one_level_only` (counts in only one of the two levels, so the fold
        change has no meaning; NULL if in neither, for a gene that a further level
        of the column expresses), `n_subjects_level` and `n_subjects_reference`.

    Raises:
        ValueError: On missing columns or levels, a compared column that is
            numeric or not in the design, the subject in the design, or if no
            population can be tested.

    References:
        He, et al., Commun Biol, 2021.

    Examples:
        >>> res = bv.st.nebula(
        ...     sc,
        ...     "donor",
        ...     compare=("disease", "case", "control"),
        ...     groupby="cell_type",
        ... )
    """
    column, level, reference = _three(compare)
    formula = f"~ {column}" if design is None else design
    if min_subjects < 1 or min_cells < 1:
        raise ValueError("min_subjects and min_cells must be at least 1.")
    if subject_key in _formula_terms(formula):
        raise ValueError(
            f"{subject_key!r} is the random effect already; leave it out of the design."
        )
    keys = [subject_key, *([groupby] if groupby else [])]
    obs = _compared_obs(sc, keys, formula, compare)
    sample = [subject_key, column]

    tables, skipped, few, failed = [], [], [], 0
    for pop in obs.partition_by(groupby, maintain_order=True) if groupby else [obs]:
        name = str(pop[groupby][0]) if groupby else "All cells"
        pop = pop.filter(pl.len().over(sample) >= min_cells)
        units = pop.group_by(sample, maintain_order=True).agg("cell_idx")
        text = units[column].cast(pl.String)
        subjects = [set(units[subject_key].filter(text == x)) for x in compare[1:]]
        n_subjects = [len(x) for x in subjects]
        if min(n_subjects) < min_subjects:
            skipped.append(
                f"{name}: {n_subjects[0]} {level!r} and {n_subjects[1]} {reference!r} "
                f"subjects, needs {min_subjects}"
            )
            continue
        mm, names = _model_matrix(pop, formula)
        # a covariate that varies within a sample has the cells to estimate it
        within = pop.select(sample).hstack(pl.DataFrame(mm)).group_by(sample)
        between = within.agg(pl.all().n_unique()).drop(sample).max().row(0).count(1)
        if units.height <= between or np.linalg.matrix_rank(mm) < len(names):
            skipped.append(f"{name}: the design {names} is saturated or rank deficient")
            continue

        # level minus reference, whichever level the design takes as its first
        one, one_names = _model_matrix(units, f"~ {column}")
        at = [text.to_list().index(x) for x in compare[1:]]
        contrast = np.zeros(len(names))
        contrast[[names.index(x) for x in one_names]] = one[at[0]] - one[at[1]]

        bulk = get_pseudobulked(
            sc,
            {str(i): cells.to_numpy() for i, cells in enumerate(units["cell_idx"])},
            verbose=False,
        )
        counts = cast(np.ndarray, bulk.counts)  # dense is the default format
        scale = None
        if offset == "adjusted":
            shared = (counts > 0).all(axis=0)
            if shared.sum() < 10:
                skipped.append(
                    f"{name}: {shared.sum()} genes seen in every sample, too few for "
                    "the adjusted offset"
                )
                continue
            units = units.with_columns(_factor=_median_ratio(counts, shared))
            scale = pop.join(units, on=sample, how="left", maintain_order="left")
            scale = (scale["lib_size"] * scale["_factor"]).to_numpy()
        try:
            res = de_nebula(
                sc,
                subject_key,
                formula,
                contrast=contrast,
                genes_to_use=genes_to_use,
                cells_to_use=pop["cell_idx"].to_numpy(),
                offset=scale,
                nebula_params=nebula_params,
                verbose=verbose,
            ).results
        except BixverseError as e:
            # shortcut: matched on the Rust message, until it has its own error type
            if "passed the expression filter" not in str(e):
                raise
            skipped.append(f"{name}: {e}")
            continue
        n_all = pop[subject_key].n_unique()
        if n_all <= 30 and not subjects[0] & subjects[1]:
            few.append(f"{name}: {n_all}")
        failed += res.filter(pl.col("convergence") <= NEBULA_FAILED_CONVERGENCE).height

        rows = [(text == x).to_numpy() for x in compare[1:]]
        n_seen = np.sum([counts[i].any(axis=0) for i in rows], axis=0)
        single, neither = (bulk.gene_ids[n_seen == n].tolist() for n in (1, 0))
        to_log2 = pl.col("log_fc", "effect_se") / np.log(2)
        res = res.with_columns(to_log2).rename(
            {"log_fc": "log2_fc", "effect_se": "log2_fc_se"}
        )
        tables.append(
            res.select(
                *([pl.lit(name).alias("group")] if groupby else []),
                pl.all(),
                one_level_only=pl.when(~pl.col("gene_id").is_in(neither)).then(
                    pl.col("gene_id").is_in(single)
                ),
                **_counts("subjects", n_subjects),
            )
        )
    if few:
        warnings.warn(
            "The NEBULA authors ask for more than 30 subjects to test a variable that "
            f"differs between subjects ({', '.join(few)}). bv.st.pseudobulk_de is made "
            "for fewer.",
            stacklevel=2,
        )
    if failed:
        warnings.warn(
            f"{failed} fit(s) did not converge well (convergence <= "
            f"{NEBULA_FAILED_CONVERGENCE}): read them with caution. A singular fit "
            "(-25) has p = 1 and stays in the FDR.",
            stacklevel=2,
        )
    return _finish(sc, tables, skipped)


@beartype
def _median_ratio(counts: np.ndarray, shared: np.ndarray) -> np.ndarray:
    """One factor per row of `counts` on its library size, by the median ratio
    to the geometric mean over the `shared` columns. The factors multiply to 1."""
    logs = np.log(counts[:, shared] / counts.sum(axis=1, keepdims=True))
    factor = np.median(logs - logs.mean(axis=0), axis=1)
    return np.exp(factor - factor.mean())
