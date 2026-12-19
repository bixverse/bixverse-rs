//! Differential expression and abundance, the Python twins of
//! `rs_calculate_dge_mann_whitney`, `rs_calculate_dge_one_vs_rest`,
//! `rs_calculate_dge_one_vs_many` (plus their logistic regression variants,
//! which have no R twin yet), `rs_pseudobulk_cells_dense` /
//! `_sparse`, `rs_edger_ql`, `rs_nebula_sc`, `rs_make_milor_nhoods`,
//! `rs_spatial_fdr` and `rs_meld_sc`, plus edgeR's quasi-binomial test and
//! the MiloDE and neighbourhood grouping paths, which have no R twin yet.
//!
//! The numerics live in `bixverse-sc`, `bixverse-methods` and `edge-rs`; this
//! only moves buffers. Every index is 0-based. Per-gene statistics that the
//! crates keep in `f32` widen to `float64` on the way out, as R's do.

use bixverse_methods::methods::dge_bulk::{
    EdgeRBinomialParams, EdgeRDgeRes, EdgeRQlParams, run_edger_binomial, run_edger_ql,
};
use bixverse_sc::mc_generation::cell_aggregation_utils::{
    get_pseudo_bulked_counts_dense, get_pseudo_bulked_counts_sparse, parse_pseudo_bulk,
};
use bixverse_sc::prelude::ScErrors;
use bixverse_sc::sc_analysis::dge_lr::{
    DgeLrRes, calculate_dge_grps_lr, calculate_dge_one_vs_many_lr, calculate_dge_one_vs_rest_lr,
};
use bixverse_sc::sc_analysis::dge_pathway_scores::{
    DgeAurocMultiRes, DgeMannWhitneyRes, calculate_dge_grps_mann_whitney,
    calculate_dge_one_vs_many_auroc, calculate_dge_one_vs_rest_mann_whitney,
};
use bixverse_sc::sc_analysis::meld::{MeldParams, meld as meld_rs};
use bixverse_sc::sc_analysis::milo::{
    DeDesign, MiloDeParams, MiloDeStatus, MiloNhoodGroups, MiloRNhoods, MiloRParams, NhoodOrder,
    build_milo_nhoods, build_nhood_graph, de_nhoods, filter_redundant_nhoods, group_nhoods,
    make_milor_nhoods, nhood_group_dge, nhood_group_markers, spatial_fdr as sfdr,
};
use bixverse_sc::sc_analysis::nebula::{NebulaScParams, run_nebula};
use bixverse_sc_data::store::reader::{ParallelSparseReader, SingleCellReading};
use edge_rs::glm::test::Tested;
use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use py_common::convert::CSlice;
use py_common::convert::{dist_rows, flat_array, from_py, index_vec, knn_rows, mat_view};
use py_common::convert::{f64_array, indptr_out, mat_f64, u32_array};
use py_common::error::BvErr;
use py_common::results::nebula_dict;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/////////////
// Helpers //
/////////////

/// One cell index vector per group
///
/// ### Params
///
/// * `groups` - 0-based cell indices per group
///
/// ### Returns
///
/// The indices as `usize`.
fn group_lists(groups: &[PyReadonlyArray1<'_, u32>]) -> PyResult<Vec<Vec<usize>>> {
    groups.iter().map(index_vec).collect()
}

/// A C-contiguous `float64` matrix as its flat row-major values and shape
///
/// ### Params
///
/// * `m` - The matrix
///
/// ### Returns
///
/// `(values, nrows, ncols)`.
fn rows_f64(m: &PyReadonlyArray2<'_, f64>) -> PyResult<(Vec<f64>, usize, usize)> {
    Ok((m.c_slice()?.to_vec(), m.shape()[0], m.shape()[1]))
}

/// The tested coefficients or contrast of an edgeR test
///
/// ### Params
///
/// * `coef` - 0-based design columns to drop from the null
/// * `contrast` - Column-major `n_coef * n_contrasts` weights; wins over
///   `coef`
/// * `n_contrasts` - Contrast columns
///
/// ### Returns
///
/// The [Tested], or an error when neither is given.
fn tested_from(
    coef: Option<Vec<usize>>,
    contrast: Option<Vec<f64>>,
    n_contrasts: usize,
) -> PyResult<Tested> {
    match (contrast, coef) {
        (Some(values), _) => Ok(Tested::Contrast {
            values,
            n_contrasts,
        }),
        (None, Some(coef)) => Ok(Tested::Coef(coef)),
        (None, None) => Err(PyValueError::new_err(
            "the edgeR test needs either `coef` or `contrast`",
        )),
    }
}

/// The per-gene fields of a two-group Mann-Whitney result
///
/// ### Params
///
/// * `py` - GIL token
/// * `res` - The result
///
/// ### Returns
///
/// Dict with `lfc`, `prop1`, `prop2`, `auroc`, `z_scores`, `p_values`, `fdr`
/// over the kept genes and the full-length `genes_to_keep` mask.
fn mann_whitney_dict<'py>(py: Python<'py>, res: DgeMannWhitneyRes) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("lfc", f64_array(py, &res.lfc))?;
    out.set_item("prop1", f64_array(py, &res.prop1))?;
    out.set_item("prop2", f64_array(py, &res.prop2))?;
    out.set_item("auroc", f64_array(py, &res.auroc))?;
    out.set_item("z_scores", res.z_scores.into_pyarray(py))?;
    out.set_item("p_values", res.p_vals.into_pyarray(py))?;
    out.set_item("fdr", res.fdr.into_pyarray(py))?;
    out.set_item("genes_to_keep", res.genes_to_keep.into_pyarray(py))?;
    Ok(out)
}

/// The per-gene fields of a two-group logistic regression result
///
/// ### Params
///
/// * `py` - GIL token
/// * `res` - The result
///
/// ### Returns
///
/// Dict with `lfc`, `prop1`, `prop2`, `z_scores` (signed root of the
/// likelihood ratio statistic), `p_values` and `fdr` over the kept genes and
/// the full-length `genes_to_keep` mask.
fn lr_dict<'py>(py: Python<'py>, res: DgeLrRes) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("lfc", f64_array(py, &res.lfc))?;
    out.set_item("prop1", f64_array(py, &res.prop1))?;
    out.set_item("prop2", f64_array(py, &res.prop2))?;
    out.set_item("z_scores", res.z_scores.into_pyarray(py))?;
    out.set_item("p_values", res.p_vals.into_pyarray(py))?;
    out.set_item("fdr", res.fdr.into_pyarray(py))?;
    out.set_item("genes_to_keep", res.genes_to_keep.into_pyarray(py))?;
    Ok(out)
}

/// Every cell's library size, the latent covariate of the logistic
/// regression tests
///
/// ### Params
///
/// * `f_path_cell` - The cell-based binary
///
/// ### Returns
///
/// The library sizes as `f64`.
fn store_library_sizes(f_path_cell: &str) -> PyResult<Vec<f64>> {
    let reader = ParallelSparseReader::new(f_path_cell).map_err(BvErr::from)?;
    let cells: Vec<usize> = (0..reader.dims().total_cells).collect();
    let lib = reader
        .read_cell_library_sizes(&cells)
        .map_err(BvErr::from)?;
    Ok(lib.into_iter().map(|l| l as f64).collect())
}

/// Per-rival vectors as one `(n_rivals, n_kept)` array
///
/// ### Params
///
/// * `py` - GIL token
/// * `rows` - One vector per rival, all of the same length
///
/// ### Returns
///
/// The `float64` array.
fn rival_array<'py, T: Copy + Into<f64>>(
    py: Python<'py>,
    rows: &[Vec<T>],
) -> PyResult<Bound<'py, PyAny>> {
    let k = rows.first().map_or(0, Vec::len);
    let data: Vec<f64> = rows.iter().flatten().map(|&x| x.into()).collect();
    flat_array(py, data, rows.len(), k)
}

/// One reference arm of the one-vs-many test
///
/// ### Params
///
/// * `py` - GIL token
/// * `arm` - The arm
///
/// ### Returns
///
/// Dict with the per-rival fields as `(n_rivals, n_kept)` arrays (`auroc`,
/// `lfc`, `prop_other`, `z_scores`, `p_values`, `fdr`), the summaries over
/// the kept genes and `worst_comparison` as a position among the rivals.
fn one_vs_many_dict<'py>(py: Python<'py>, arm: DgeAurocMultiRes) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("auroc", rival_array(py, &arm.auroc)?)?;
    out.set_item("lfc", rival_array(py, &arm.lfc)?)?;
    out.set_item("prop_other", rival_array(py, &arm.prop_other)?)?;
    out.set_item("z_scores", rival_array(py, &arm.z_scores)?)?;
    out.set_item("p_values", rival_array(py, &arm.p_vals)?)?;
    out.set_item("fdr", rival_array(py, &arm.fdr)?)?;
    out.set_item("prop_ref", f64_array(py, &arm.prop_ref))?;
    out.set_item("median_auroc", f64_array(py, &arm.median_auroc))?;
    out.set_item("min_auroc", f64_array(py, &arm.min_auroc))?;
    out.set_item("mean_auroc", f64_array(py, &arm.mean_auroc))?;
    out.set_item("max_auroc", f64_array(py, &arm.max_auroc))?;
    out.set_item("worst_comparison", u32_array(py, &arm.worst_comparison))?;
    out.set_item("min_rank", u32_array(py, &arm.min_rank))?;
    out.set_item("simes_p", arm.simes_p.into_pyarray(py))?;
    out.set_item("simes_fdr", arm.simes_fdr.into_pyarray(py))?;
    out.set_item("max_p", arm.max_p.into_pyarray(py))?;
    out.set_item("max_p_fdr", arm.max_p_fdr.into_pyarray(py))?;
    out.set_item("genes_to_keep", arm.genes_to_keep.into_pyarray(py))?;
    Ok(out)
}

/////////
// DGE //
/////////

/// Mann-Whitney DGE between two cell groups
///
/// The twin of `rs_calculate_dge_mann_whitney`.
///
/// ### Params
///
/// * `f_path_cell` - The cell-based binary
/// * `cells_1` - 0-based cells of group 1
/// * `cells_2` - 0-based cells of group 2
/// * `min_prop` - Minimum share of expressing cells in either group
/// * `alternative` - `"twosided"`, `"greater"` or `"less"`
/// * `tie_correct` - Correct the variance for ties
/// * `verbose` - Controls verbosity
///
/// ### Returns
///
/// See [mann_whitney_dict].
#[pyfunction]
#[pyo3(signature = (f_path_cell, cells_1, cells_2, min_prop, alternative, tie_correct, verbose = 1))]
#[allow(clippy::too_many_arguments)]
pub fn dge_mann_whitney<'py>(
    py: Python<'py>,
    f_path_cell: &str,
    cells_1: PyReadonlyArray1<'py, u32>,
    cells_2: PyReadonlyArray1<'py, u32>,
    min_prop: f32,
    alternative: &str,
    tie_correct: bool,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let (c1, c2) = (index_vec(&cells_1)?, index_vec(&cells_2)?);
    let reader = ParallelSparseReader::new(f_path_cell).map_err(BvErr::from)?;
    let res = py
        .detach(|| {
            calculate_dge_grps_mann_whitney(
                &reader,
                &c1,
                &c2,
                min_prop,
                alternative,
                tie_correct,
                verbose,
            )
        })
        .map_err(BvErr::from)?;
    mann_whitney_dict(py, res)
}

/// One-vs-rest Mann-Whitney DGE for every group
///
/// The twin of `rs_calculate_dge_one_vs_rest`.
///
/// ### Params
///
/// * `f_path_gene` - The gene-based binary
/// * `cell_groups` - 0-based cells per group
/// * `min_prop` - Minimum share of expressing cells in the group or the rest
/// * `alternative` - `"twosided"`, `"greater"` or `"less"`
/// * `tie_correct` - Correct the variance for ties
/// * `verbose` - Controls verbosity
///
/// ### Returns
///
/// One [mann_whitney_dict] per group, in group order.
#[pyfunction]
#[pyo3(signature = (f_path_gene, cell_groups, min_prop, alternative, tie_correct, verbose = 1))]
pub fn dge_one_vs_rest<'py>(
    py: Python<'py>,
    f_path_gene: &str,
    cell_groups: Vec<PyReadonlyArray1<'py, u32>>,
    min_prop: f32,
    alternative: &str,
    tie_correct: bool,
    verbose: usize,
) -> PyResult<Bound<'py, PyList>> {
    let groups = group_lists(&cell_groups)?;
    let reader = ParallelSparseReader::new(f_path_gene).map_err(BvErr::from)?;
    let arms = py
        .detach(|| {
            calculate_dge_one_vs_rest_mann_whitney(
                &reader,
                &groups,
                min_prop,
                alternative,
                tie_correct,
                verbose,
            )
        })
        .map_err(BvErr::from)?;
    let out = PyList::empty(py);
    for arm in arms {
        out.append(mann_whitney_dict(py, arm)?)?;
    }
    Ok(out)
}

/// One-vs-many AUROC DGE for specific markers
///
/// The twin of `rs_calculate_dge_one_vs_many`, before R's flattening.
///
/// ### Params
///
/// * `f_path_gene` - The gene-based binary
/// * `cell_groups` - 0-based cells per group
/// * `references` - 0-based positions in `cell_groups` of the reference arms
/// * `min_prop` - Minimum share of expressing cells in any group
/// * `alternative` - `"twosided"`, `"greater"` or `"less"`
/// * `tie_correct` - Correct the variance for ties
/// * `verbose` - Controls verbosity
///
/// ### Returns
///
/// One [one_vs_many_dict] per reference, in reference order.
#[pyfunction]
#[pyo3(signature = (f_path_gene, cell_groups, references, min_prop, alternative, tie_correct, verbose = 1))]
#[allow(clippy::too_many_arguments)]
pub fn dge_one_vs_many<'py>(
    py: Python<'py>,
    f_path_gene: &str,
    cell_groups: Vec<PyReadonlyArray1<'py, u32>>,
    references: PyReadonlyArray1<'py, u32>,
    min_prop: f32,
    alternative: &str,
    tie_correct: bool,
    verbose: usize,
) -> PyResult<Bound<'py, PyList>> {
    let groups = group_lists(&cell_groups)?;
    let references = index_vec(&references)?;
    let reader = ParallelSparseReader::new(f_path_gene).map_err(BvErr::from)?;
    let arms = py
        .detach(|| {
            calculate_dge_one_vs_many_auroc(
                &reader,
                &groups,
                &references,
                min_prop,
                alternative,
                tie_correct,
                verbose,
            )
        })
        .map_err(BvErr::from)?;
    let out = PyList::empty(py);
    for arm in arms {
        out.append(one_vs_many_dict(py, arm)?)?;
    }
    Ok(out)
}

/// Logistic regression DGE between two cell groups, Seurat's `LRDETest`
/// with the library size as the latent variable
///
/// ### Params
///
/// * `f_path_cell` - The cell-based binary, for the library sizes
/// * `f_path_gene` - The gene-based binary
/// * `cells_1` - 0-based cells of group 1
/// * `cells_2` - 0-based cells of group 2
/// * `min_prop` - Minimum share of expressing cells in either group
/// * `alternative` - `"twosided"`, `"greater"` or `"less"`
/// * `verbose` - Controls verbosity
///
/// ### Returns
///
/// See [lr_dict].
#[pyfunction]
#[pyo3(signature = (f_path_cell, f_path_gene, cells_1, cells_2, min_prop, alternative, verbose = 1))]
#[allow(clippy::too_many_arguments)]
pub fn dge_lr<'py>(
    py: Python<'py>,
    f_path_cell: &str,
    f_path_gene: &str,
    cells_1: PyReadonlyArray1<'py, u32>,
    cells_2: PyReadonlyArray1<'py, u32>,
    min_prop: f32,
    alternative: &str,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let (c1, c2) = (index_vec(&cells_1)?, index_vec(&cells_2)?);
    let latent = store_library_sizes(f_path_cell)?;
    let reader = ParallelSparseReader::new(f_path_gene).map_err(BvErr::from)?;
    let res = py
        .detach(|| {
            calculate_dge_grps_lr(&reader, &c1, &c2, &latent, min_prop, alternative, verbose)
        })
        .map_err(BvErr::from)?;
    lr_dict(py, res)
}

/// One-vs-rest logistic regression DGE for every group
///
/// ### Params
///
/// * `f_path_cell` - The cell-based binary, for the library sizes
/// * `f_path_gene` - The gene-based binary
/// * `cell_groups` - 0-based cells per group
/// * `min_prop` - Minimum share of expressing cells in the group or the rest
/// * `alternative` - `"twosided"`, `"greater"` or `"less"`
/// * `verbose` - Controls verbosity
///
/// ### Returns
///
/// One [lr_dict] per group, in group order.
#[pyfunction]
#[pyo3(signature = (f_path_cell, f_path_gene, cell_groups, min_prop, alternative, verbose = 1))]
pub fn dge_one_vs_rest_lr<'py>(
    py: Python<'py>,
    f_path_cell: &str,
    f_path_gene: &str,
    cell_groups: Vec<PyReadonlyArray1<'py, u32>>,
    min_prop: f32,
    alternative: &str,
    verbose: usize,
) -> PyResult<Bound<'py, PyList>> {
    let groups = group_lists(&cell_groups)?;
    let latent = store_library_sizes(f_path_cell)?;
    let reader = ParallelSparseReader::new(f_path_gene).map_err(BvErr::from)?;
    let arms = py
        .detach(|| {
            calculate_dge_one_vs_rest_lr(&reader, &groups, &latent, min_prop, alternative, verbose)
        })
        .map_err(BvErr::from)?;
    let out = PyList::empty(py);
    for arm in arms {
        out.append(lr_dict(py, arm)?)?;
    }
    Ok(out)
}

/// One-vs-many specific markers with logistic regression p-values
///
/// ### Params
///
/// * `f_path_cell` - The cell-based binary, for the library sizes
/// * `f_path_gene` - The gene-based binary
/// * `cell_groups` - 0-based cells per group
/// * `references` - 0-based positions in `cell_groups` of the reference arms
/// * `min_prop` - Minimum share of expressing cells in any group
/// * `alternative` - `"twosided"`, `"greater"` or `"less"`
/// * `verbose` - Controls verbosity
///
/// ### Returns
///
/// One [one_vs_many_dict] per reference, in reference order.
#[pyfunction]
#[pyo3(signature = (f_path_cell, f_path_gene, cell_groups, references, min_prop, alternative, verbose = 1))]
#[allow(clippy::too_many_arguments)]
pub fn dge_one_vs_many_lr<'py>(
    py: Python<'py>,
    f_path_cell: &str,
    f_path_gene: &str,
    cell_groups: Vec<PyReadonlyArray1<'py, u32>>,
    references: PyReadonlyArray1<'py, u32>,
    min_prop: f32,
    alternative: &str,
    verbose: usize,
) -> PyResult<Bound<'py, PyList>> {
    let groups = group_lists(&cell_groups)?;
    let references = index_vec(&references)?;
    let latent = store_library_sizes(f_path_cell)?;
    let reader = ParallelSparseReader::new(f_path_gene).map_err(BvErr::from)?;
    let arms = py
        .detach(|| {
            calculate_dge_one_vs_many_lr(
                &reader,
                &groups,
                &references,
                &latent,
                min_prop,
                alternative,
                verbose,
            )
        })
        .map_err(BvErr::from)?;
    let out = PyList::empty(py);
    for arm in arms {
        out.append(one_vs_many_dict(py, arm)?)?;
    }
    Ok(out)
}

////////////////
// Pseudobulk //
////////////////

/// Pseudobulk groups of cells
///
/// The twin of `rs_pseudobulk_cells_dense` and `rs_pseudobulk_cells_sparse`.
///
/// ### Params
///
/// * `f_path_cell` - The cell-based binary
/// * `cell_groups` - 0-based cells per pseudobulk sample
/// * `assay` - `"raw"` sums the raw counts, `"norm"` averages the normalised
///   ones
/// * `sparse` - Return the CSR parts instead of a dense array
/// * `verbose` - Controls verbosity
///
/// ### Returns
///
/// The `(n_groups, n_genes)` `float64` array, or `(data, indices, indptr)`
/// of its CSR.
#[pyfunction]
#[pyo3(signature = (f_path_cell, cell_groups, assay, sparse = false, verbose = 1))]
pub fn pseudobulk<'py>(
    py: Python<'py>,
    f_path_cell: &str,
    cell_groups: Vec<PyReadonlyArray1<'py, u32>>,
    assay: &str,
    sparse: bool,
    verbose: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let bulk_type = parse_pseudo_bulk(assay).ok_or_else(|| {
        PyValueError::new_err(format!("assay must be 'raw' or 'norm', got '{assay}'"))
    })?;
    let groups = group_lists(&cell_groups)?;
    let reader = ParallelSparseReader::new(f_path_cell).map_err(BvErr::from)?;
    if sparse {
        let csr = py
            .detach(|| get_pseudo_bulked_counts_sparse(&reader, &groups, bulk_type, verbose))
            .map_err(BvErr::from)?;
        let parts = (
            csr.data.into_pyarray(py),
            csr.indices.into_pyarray(py),
            indptr_out(py, csr.indptr),
        );
        return Ok(parts.into_pyobject(py)?.into_any());
    }
    let dense = py
        .detach(|| get_pseudo_bulked_counts_dense(&reader, &groups, bulk_type, verbose))
        .map_err(BvErr::from)?;
    mat_f64(py, &dense)
}

/// edgeR's quasi-likelihood chain on a count matrix
///
/// The twin of `rs_edger_ql`.
///
/// ### Params
///
/// * `counts` - `(n_features, n_samples)` `float64` raw counts, C-contiguous
/// * `design` - `(n_samples, n_coef)` `float64` design, C-contiguous
/// * `params` - `to_rust(EdgerQlParams)`
/// * `coef` - 0-based design columns to drop from the null
/// * `contrast` - Column-major `n_coef * n_contrasts` weights; wins over
///   `coef`
/// * `n_contrasts` - Contrast columns
///
/// ### Returns
///
/// Dict with `features_to_keep` over every feature and `log_fc`, `log_cpm`,
/// `f_stat`, `p_values`, `fdr` over the kept ones.
#[pyfunction]
#[pyo3(signature = (counts, design, params, coef = None, contrast = None, n_contrasts = 1))]
pub fn edger_ql<'py>(
    py: Python<'py>,
    counts: PyReadonlyArray2<'py, f64>,
    design: PyReadonlyArray2<'py, f64>,
    params: &Bound<'py, PyAny>,
    coef: Option<Vec<usize>>,
    contrast: Option<Vec<f64>>,
    n_contrasts: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let params: EdgeRQlParams = from_py(params, "edgeR params")?;
    let tested = tested_from(coef, contrast, n_contrasts)?;
    let (counts, n_features, n_samples) = rows_f64(&counts)?;
    let (design, n_design, n_coef) = rows_f64(&design)?;
    if n_design != n_samples {
        return Err(PyValueError::new_err(format!(
            "The design has {n_design} rows against {n_samples} samples in the counts."
        )));
    }
    let res = py
        .detach(|| {
            run_edger_ql(
                &counts, n_features, n_samples, &design, n_coef, &tested, &params,
            )
        })
        .map_err(|e| BvErr(ScErrors::from(e)))?;

    edger_dict(py, res)
}

/// The fields of an edgeR quasi-likelihood result
///
/// ### Params
///
/// * `py` - GIL token
/// * `res` - The result
///
/// ### Returns
///
/// Dict with `features_to_keep` over every input feature and `log_fc`,
/// `log_cpm`, `f_stat`, `p_values`, `fdr` over the kept ones.
fn edger_dict<'py>(py: Python<'py>, res: EdgeRDgeRes) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("features_to_keep", res.genes_to_keep.into_pyarray(py))?;
    out.set_item("log_fc", res.log_fc.into_pyarray(py))?;
    out.set_item("log_cpm", res.log_cpm.into_pyarray(py))?;
    out.set_item("f_stat", res.f_stat.into_pyarray(py))?;
    out.set_item("p_values", res.p_val.into_pyarray(py))?;
    out.set_item("fdr", res.fdr.into_pyarray(py))?;
    Ok(out)
}

/// edgeR's quasi-binomial test on paired counts
///
/// `binQLFit` then `binQLFTest`, differential proportions.
///
/// ### Params
///
/// * `successes` - `(n_features, n_samples)` `float64` first counts,
///   C-contiguous
/// * `failures` - The matching second counts
/// * `design` - `(n_samples, n_coef)` `float64` design, C-contiguous
/// * `coef` - 0-based design columns to drop from the null
/// * `contrast` - Column-major `n_coef * n_contrasts` weights; wins over
///   `coef`
/// * `n_contrasts` - Contrast columns
/// * `abundance_trend` - Trend the prior quasi-dispersion on abundance
/// * `robust` - Robust empirical Bayes
/// * `prior_count` - Shrinks the reported log odds ratios
/// * `lor` - Log2 odds-ratio threshold, `0.0` for the point null
/// * `upshot` - Under a threshold, UPSHOT rather than TREAT
///
/// ### Returns
///
/// Dict with `log_or` as `(n_features, n_tested)`, `prop`, `f_stat`,
/// `p_values` and `fdr`.
#[pyfunction]
#[pyo3(signature = (
    successes, failures, design, coef = None, contrast = None, n_contrasts = 1,
    abundance_trend = false, robust = true, prior_count = 1.0, lor = 0.0, upshot = true
))]
#[allow(clippy::too_many_arguments)]
pub fn edger_binomial<'py>(
    py: Python<'py>,
    successes: PyReadonlyArray2<'py, f64>,
    failures: PyReadonlyArray2<'py, f64>,
    design: PyReadonlyArray2<'py, f64>,
    coef: Option<Vec<usize>>,
    contrast: Option<Vec<f64>>,
    n_contrasts: usize,
    abundance_trend: bool,
    robust: bool,
    prior_count: f64,
    lor: f64,
    upshot: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let tested = tested_from(coef, contrast, n_contrasts)?;
    let (successes, n_features, n_samples) = rows_f64(&successes)?;
    let (failures, n_f, n_s) = rows_f64(&failures)?;
    if (n_f, n_s) != (n_features, n_samples) {
        return Err(PyValueError::new_err(
            "successes and failures need the same shape.",
        ));
    }
    let (design, n_design, n_coef) = rows_f64(&design)?;
    if n_design != n_samples {
        return Err(PyValueError::new_err(format!(
            "The design has {n_design} rows against {n_samples} samples in the counts."
        )));
    }
    let params = EdgeRBinomialParams {
        abundance_trend,
        robust,
        prior_count,
        lor,
        upshot,
    };
    let res = py
        .detach(|| {
            run_edger_binomial(
                &successes, &failures, n_features, n_samples, &design, n_coef, &tested, &params,
            )
        })
        .map_err(|e| BvErr(ScErrors::from(e)))?;

    let out = PyDict::new(py);
    out.set_item(
        "log_or",
        flat_array(py, res.log_or, n_features, res.n_tested)?,
    )?;
    out.set_item("prop", res.prop.into_pyarray(py))?;
    out.set_item("f_stat", res.f_stat.into_pyarray(py))?;
    out.set_item("p_values", res.p_val.into_pyarray(py))?;
    out.set_item("fdr", res.fdr.into_pyarray(py))?;
    Ok(out)
}

////////////
// NEBULA //
////////////

/// NEBULA over a cell selection
///
/// The twin of `rs_nebula_sc`.
///
/// ### Params
///
/// * `f_path_gene` - The gene-based binary
/// * `f_path_cell` - The cell-based binary, for the library sizes
/// * `cells_to_keep` - 0-based cells, no duplicates
/// * `gene_indices` - 0-based genes to fit
/// * `subject_ids` - 0-based subject per store cell
/// * `design` - `(n_cells, n_coef)` `float64` design aligned to
///   `cells_to_keep`, C-contiguous
/// * `params` - `to_rust(NebulaParams)` plus `coef` (0-based) or `contrast`
/// * `offset` - Strictly positive scaling per selected cell; `None` uses the
///   library sizes
/// * `verbose` - Controls verbosity
///
/// ### Returns
///
/// Dict with R's keys; `coefficients` and `se` as `(n_kept, n_coef)` arrays,
/// `cell_overdispersion_shrunk` `None` unless shrinkage was on.
#[pyfunction]
#[pyo3(signature = (
    f_path_gene, f_path_cell, cells_to_keep, gene_indices, subject_ids, design, params,
    offset = None, verbose = 1
))]
#[allow(clippy::too_many_arguments)]
pub fn nebula<'py>(
    py: Python<'py>,
    f_path_gene: &str,
    f_path_cell: &str,
    cells_to_keep: PyReadonlyArray1<'py, u32>,
    gene_indices: PyReadonlyArray1<'py, u32>,
    subject_ids: PyReadonlyArray1<'py, u32>,
    design: PyReadonlyArray2<'py, f64>,
    params: &Bound<'py, PyAny>,
    offset: Option<PyReadonlyArray1<'py, f64>>,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let params: NebulaScParams = from_py(params, "NEBULA params")?;
    let cells = index_vec(&cells_to_keep)?;
    let genes = index_vec(&gene_indices)?;
    let subjects = index_vec(&subject_ids)?;
    let (design, _, n_coef) = rows_f64(&design)?;
    let offset = offset
        .map(|o| o.c_slice().map(<[f64]>::to_vec))
        .transpose()?;
    let gene_reader = ParallelSparseReader::new(f_path_gene).map_err(BvErr::from)?;
    let cell_reader = ParallelSparseReader::new(f_path_cell).map_err(BvErr::from)?;
    let res = py
        .detach(|| {
            run_nebula(
                &gene_reader,
                &cell_reader,
                &cells,
                &genes,
                &subjects,
                &design,
                n_coef,
                offset.as_deref(),
                &params,
                verbose,
            )
        })
        .map_err(BvErr::from)?;

    nebula_dict(py, res)
}

//////////
// Milo //
//////////

/// Sample, refine and count the Milo neighbourhoods
///
/// The twin of `rs_make_milor_nhoods`.
///
/// ### Params
///
/// * `embd` - `(n_cells, n_dims)` `float32` embedding, C-contiguous
/// * `knn_indices` - `(n_cells, k)` `uint32` kNN without self
/// * `sample_ids` - 0-based sample per cell
/// * `n_samples` - Number of samples
/// * `params` - The MiloR keys, kNN keys included
/// * `order` - `"first"` (Milo) or `"second"` (MiloDE): how far from the
///   refined anchor the membership reaches on the symmetrised kNN graph
/// * `seed` - Seed
/// * `verbose` - Controls verbosity
///
/// ### Returns
///
/// Dict with `index_cell`, `nhoods_i`, `nhoods_j` (the membership COO),
/// `n_cells`, `kth_distances`, `sample_counts` as `(n_nhoods, n_samples)`
/// and `nhood_overlap`. `kth_distances` belong to the anchors, so they come
/// from the first-order search under either order.
#[pyfunction]
#[pyo3(signature = (
    embd, knn_indices, sample_ids, n_samples, params, order = "first", seed = 42, verbose = 1
))]
#[allow(clippy::too_many_arguments)]
pub fn milor_nhoods<'py>(
    py: Python<'py>,
    embd: PyReadonlyArray2<'py, f32>,
    knn_indices: PyReadonlyArray2<'py, u32>,
    sample_ids: PyReadonlyArray1<'py, u32>,
    n_samples: usize,
    params: &Bound<'py, PyAny>,
    order: &str,
    seed: usize,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let params: MiloRParams = from_py(params, "MiloR params")?;
    let order = match order {
        "first" => NhoodOrder::First,
        "second" => NhoodOrder::Second,
        other => {
            return Err(PyValueError::new_err(format!(
                "order must be 'first' or 'second', got '{other}'"
            )));
        }
    };
    let embd = mat_view(&embd)?;
    let knn = knn_rows(&knn_indices)?;
    let samples = index_vec(&sample_ids)?;
    let res = py
        .detach(|| {
            let first = make_milor_nhoods(embd, &knn, &samples, n_samples, &params, seed, verbose)?;
            if order == NhoodOrder::First {
                return Ok(first);
            }
            let second = build_milo_nhoods(&knn, &first.index_cells, &samples, n_samples, order)?;
            Ok::<_, ScErrors>(MiloRNhoods {
                kth_distances: first.kth_distances,
                ..second
            })
        })
        .map_err(BvErr::from)?;

    let n_nhoods = res.index_cells.len();
    let out = PyDict::new(py);
    out.set_item("index_cell", u32_array(py, &res.index_cells))?;
    out.set_item("nhoods_i", u32_array(py, &res.nhoods_i))?;
    out.set_item("nhoods_j", u32_array(py, &res.nhoods_j))?;
    out.set_item("n_cells", res.n_cells)?;
    out.set_item("kth_distances", res.kth_distances.into_pyarray(py))?;
    out.set_item(
        "sample_counts",
        flat_array(py, res.sample_counts, n_nhoods, n_samples)?,
    )?;
    out.set_item("nhood_overlap", res.nhood_overlap.into_pyarray(py))?;
    Ok(out)
}

/// Milo's spatial FDR
///
/// The twin of `rs_spatial_fdr`.
///
/// ### Params
///
/// * `p_values` - Raw p-value per neighbourhood
/// * `connectivity` - Matching k-distance or overlap
///
/// ### Returns
///
/// The adjusted p-values, in input order.
#[pyfunction]
pub fn spatial_fdr<'py>(
    py: Python<'py>,
    p_values: PyReadonlyArray1<'py, f64>,
    connectivity: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let res = sfdr(p_values.c_slice()?, connectivity.c_slice()?).map_err(BvErr::from)?;
    Ok(res.into_pyarray(py).into_any())
}

/// Milo membership on the store's cell axis
///
/// The Python membership rows are the kept cells; the readers index the whole
/// store. Cells outside the selection belong to no neighbourhood, so the
/// sample they carry never enters a count.
///
/// ### Params
///
/// * `cells` - Store cell per membership row
/// * `nhoods_i` - Membership row per non-zero
/// * `nhoods_j` - Neighbourhood per non-zero
/// * `index_cell` - Anchor per neighbourhood, a membership row
/// * `n_store_cells` - Cells in the store
///
/// ### Returns
///
/// The [MiloRNhoods] over store cells. Only the membership and the anchors are
/// filled; the DA fields are empty.
fn store_nhoods(
    cells: &[usize],
    nhoods_i: &[usize],
    nhoods_j: Vec<usize>,
    index_cell: &[usize],
    n_store_cells: usize,
) -> PyResult<MiloRNhoods> {
    let to_store = |rows: &[usize]| -> PyResult<Vec<usize>> {
        rows.iter()
            .map(|&r| {
                cells.get(r).copied().ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "Membership row {r} is outside the {} kept cells.",
                        cells.len()
                    ))
                })
            })
            .collect()
    };
    let nhoods_x = vec![1.0; nhoods_j.len()];
    Ok(MiloRNhoods {
        index_cells: to_store(index_cell)?,
        nhoods_i: to_store(nhoods_i)?,
        nhoods_j,
        nhoods_x,
        n_cells: n_store_cells,
        kth_distances: Vec::new(),
        sample_counts: Vec::new(),
        nhood_overlap: Vec::new(),
    })
}

/// One label per store cell from one per kept cell
///
/// ### Params
///
/// * `cells` - Store cell per kept cell
/// * `labels` - Label per kept cell
/// * `n_store_cells` - Cells in the store
///
/// ### Returns
///
/// The labels on the store axis, `0` outside the selection, or a
/// `ValueError` if the lengths differ or a cell is past the store (a `MiloR`
/// built on another experiment).
fn store_labels(cells: &[usize], labels: &[usize], n_store_cells: usize) -> PyResult<Vec<usize>> {
    if cells.len() != labels.len() {
        return Err(PyValueError::new_err(format!(
            "{} labels for {} kept cells.",
            labels.len(),
            cells.len()
        )));
    }
    let mut out = vec![0; n_store_cells];
    for (&cell, &label) in cells.iter().zip(labels) {
        *out.get_mut(cell).ok_or_else(|| {
            PyValueError::new_err(format!(
                "Kept cell {cell} is outside the store's {n_store_cells} cells; was \
                 the Milo object built on another experiment?"
            ))
        })? = label;
    }
    Ok(out)
}

/// Milo's greedy set cover of the cells
///
/// ### Params
///
/// * `nhoods_i` - Membership row per non-zero
/// * `nhoods_j` - Neighbourhood per non-zero
/// * `index_cell` - Anchor per neighbourhood
/// * `n_cells` - Membership rows
///
/// ### Returns
///
/// The kept neighbourhoods, ascending.
#[pyfunction]
pub fn milo_filter_nhoods<'py>(
    py: Python<'py>,
    nhoods_i: PyReadonlyArray1<'py, u32>,
    nhoods_j: PyReadonlyArray1<'py, u32>,
    index_cell: PyReadonlyArray1<'py, u32>,
    n_cells: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let all: Vec<usize> = (0..n_cells).collect();
    let nhoods = store_nhoods(
        &all,
        &index_vec(&nhoods_i)?,
        index_vec(&nhoods_j)?,
        &index_vec(&index_cell)?,
        n_cells,
    )?;
    let kept = py
        .detach(|| filter_redundant_nhoods(&nhoods))
        .map_err(BvErr::from)?;
    Ok(u32_array(py, &kept))
}

/// Settings that reproduce one neighbourhood grouping
struct GroupingArgs {
    /// Log2 fold change per neighbourhood, NaN where untested
    log_fc: Vec<f64>,
    /// Spatial FDR per neighbourhood, NaN where untested
    spatial_fdr: Vec<f64>,
    /// Exclusive spatial FDR cut-off
    da_fdr: f64,
    /// Minimum shared cells for an edge
    min_overlap: usize,
    /// Maximum absolute log fold change difference along an edge
    max_lfc_delta: Option<f64>,
    /// Louvain seed
    seed: usize,
}

/// Groups the neighbourhoods
///
/// ### Params
///
/// * `nhoods` - The membership
/// * `args` - See [GroupingArgs]
///
/// ### Returns
///
/// The groups, or the grouping error.
fn run_grouping(nhoods: &MiloRNhoods, args: &GroupingArgs) -> Result<MiloNhoodGroups, ScErrors> {
    let graph = build_nhood_graph(nhoods)?;
    group_nhoods(
        &graph,
        &args.log_fc,
        &args.spatial_fdr,
        args.da_fdr,
        args.min_overlap,
        args.max_lfc_delta,
        args.seed,
    )
}

/// DA-guided neighbourhood groups
///
/// ### Params
///
/// * `nhoods_i` - Membership row per non-zero
/// * `nhoods_j` - Neighbourhood per non-zero
/// * `index_cell` - Anchor per neighbourhood
/// * `n_cells` - Membership rows
/// * `log_fc` - Log2 fold change per neighbourhood, NaN where untested
/// * `spatial_fdr` - Spatial FDR per neighbourhood, NaN where untested
/// * `da_fdr` - Exclusive spatial FDR cut-off
/// * `min_overlap` - Minimum shared cells for an edge
/// * `max_lfc_delta` - Maximum absolute log fold change difference along an
///   edge, `None` for no limit
/// * `seed` - Louvain seed
///
/// ### Returns
///
/// The group per neighbourhood as `int64`, `-1` where unassigned.
#[pyfunction]
#[pyo3(signature = (
    nhoods_i, nhoods_j, index_cell, n_cells, log_fc, spatial_fdr, da_fdr, min_overlap,
    max_lfc_delta = None, seed = 42
))]
#[allow(clippy::too_many_arguments)]
pub fn milo_group_nhoods<'py>(
    py: Python<'py>,
    nhoods_i: PyReadonlyArray1<'py, u32>,
    nhoods_j: PyReadonlyArray1<'py, u32>,
    index_cell: PyReadonlyArray1<'py, u32>,
    n_cells: usize,
    log_fc: PyReadonlyArray1<'py, f64>,
    spatial_fdr: PyReadonlyArray1<'py, f64>,
    da_fdr: f64,
    min_overlap: usize,
    max_lfc_delta: Option<f64>,
    seed: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let all: Vec<usize> = (0..n_cells).collect();
    let nhoods = store_nhoods(
        &all,
        &index_vec(&nhoods_i)?,
        index_vec(&nhoods_j)?,
        &index_vec(&index_cell)?,
        n_cells,
    )?;
    let args = GroupingArgs {
        log_fc: log_fc.c_slice()?.to_vec(),
        spatial_fdr: spatial_fdr.c_slice()?.to_vec(),
        da_fdr,
        min_overlap,
        max_lfc_delta,
        seed,
    };
    let groups = py
        .detach(|| run_grouping(&nhoods, &args))
        .map_err(BvErr::from)?;
    let out: Vec<i64> = groups
        .assignments()
        .iter()
        .map(|g| g.map_or(-1, |g| g as i64))
        .collect();
    Ok(out.into_pyarray(py).into_any())
}

/// edgeR QL on pseudobulks of one neighbourhood group
///
/// Regroups with the same settings (Louvain is seeded, so the groups are the
/// ones `milo_group_nhoods` returned), then runs the markers test when
/// `design` is `None`, the design test otherwise.
///
/// ### Params
///
/// * `f_path_gene` - The gene-based binary
/// * `cells` - Store cell per membership row
/// * `nhoods_i` - Membership row per non-zero
/// * `nhoods_j` - Neighbourhood per non-zero
/// * `index_cell` - Anchor per neighbourhood
/// * `log_fc` - See `milo_group_nhoods`
/// * `spatial_fdr` - See `milo_group_nhoods`
/// * `da_fdr` - See `milo_group_nhoods`
/// * `min_overlap` - See `milo_group_nhoods`
/// * `max_lfc_delta` - See `milo_group_nhoods`
/// * `seed` - See `milo_group_nhoods`
/// * `genes` - 0-based genes to test
/// * `group` - The tested group
/// * `sample_ids` - 0-based sample per membership row
/// * `params` - `to_rust(EdgerQlParams)`
/// * `baseline` - Markers only: the reference group, `None` pools the others
/// * `design` - `(n_samples, n_coef)` `float64` design; `None` runs markers
/// * `coef` - Design test: 0-based design columns to drop from the null
/// * `contrast` - Design test: column-major contrast weights
/// * `n_contrasts` - Contrast columns
/// * `verbose` - Controls verbosity
///
/// ### Returns
///
/// Dict with `sample_ids`, `cell_counts` and the edgeR fields of
/// `edger_ql`, `features_to_keep` over `genes`.
#[pyfunction]
#[pyo3(signature = (
    f_path_gene, cells, nhoods_i, nhoods_j, index_cell, log_fc, spatial_fdr, da_fdr,
    min_overlap, max_lfc_delta, seed, genes, group, sample_ids, params, baseline = None,
    design = None, coef = None, contrast = None, n_contrasts = 1, verbose = 1
))]
#[allow(clippy::too_many_arguments)]
pub fn milo_group_dge<'py>(
    py: Python<'py>,
    f_path_gene: &str,
    cells: PyReadonlyArray1<'py, u32>,
    nhoods_i: PyReadonlyArray1<'py, u32>,
    nhoods_j: PyReadonlyArray1<'py, u32>,
    index_cell: PyReadonlyArray1<'py, u32>,
    log_fc: PyReadonlyArray1<'py, f64>,
    spatial_fdr: PyReadonlyArray1<'py, f64>,
    da_fdr: f64,
    min_overlap: usize,
    max_lfc_delta: Option<f64>,
    seed: usize,
    genes: PyReadonlyArray1<'py, u32>,
    group: usize,
    sample_ids: PyReadonlyArray1<'py, u32>,
    params: &Bound<'py, PyAny>,
    baseline: Option<usize>,
    design: Option<PyReadonlyArray2<'py, f64>>,
    coef: Option<Vec<usize>>,
    contrast: Option<Vec<f64>>,
    n_contrasts: usize,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let params: EdgeRQlParams = from_py(params, "edgeR params")?;
    let reader = ParallelSparseReader::new(f_path_gene).map_err(BvErr::from)?;
    let n_store = reader.dims().total_cells;
    let cells = index_vec(&cells)?;
    let nhoods = store_nhoods(
        &cells,
        &index_vec(&nhoods_i)?,
        index_vec(&nhoods_j)?,
        &index_vec(&index_cell)?,
        n_store,
    )?;
    let samples = store_labels(&cells, &index_vec(&sample_ids)?, n_store)?;
    let genes = index_vec(&genes)?;
    let args = GroupingArgs {
        log_fc: log_fc.c_slice()?.to_vec(),
        spatial_fdr: spatial_fdr.c_slice()?.to_vec(),
        da_fdr,
        min_overlap,
        max_lfc_delta,
        seed,
    };
    let design = match design {
        Some(d) => Some((rows_f64(&d)?, tested_from(coef, contrast, n_contrasts)?)),
        None => None,
    };
    let res = py
        .detach(|| {
            let groups = run_grouping(&nhoods, &args)?;
            match &design {
                None => nhood_group_markers(
                    &reader, &genes, &groups, group, baseline, &samples, &params, verbose,
                ),
                Some(((design, _, n_coef), tested)) => nhood_group_dge(
                    &reader, &genes, &groups, group, &samples, design, *n_coef, tested, &params,
                    verbose,
                ),
            }
        })
        .map_err(BvErr::from)?;

    let out = edger_dict(py, res.dge)?;
    out.set_item("sample_ids", u32_array(py, &res.sample_ids))?;
    out.set_item("cell_counts", u32_array(py, &res.cell_counts))?;
    Ok(out)
}

/// MiloDE: edgeR QL within each neighbourhood
///
/// ### Params
///
/// * `f_path_cell` - The cell-based binary
/// * `cells` - Store cell per membership row
/// * `nhoods_i` - Membership row per non-zero
/// * `nhoods_j` - Neighbourhood per non-zero
/// * `index_cell` - Anchor per neighbourhood
/// * `selected` - Neighbourhoods to test, `None` for all
/// * `genes` - 0-based genes, the normalisation library
/// * `sample_ids` - 0-based design row per membership row
/// * `design` - `(n_samples, n_coef)` `float64` design
/// * `params` - `to_rust(EdgerQlParams)`
/// * `min_cells_per_sample` - Cells a sample needs to stay in a fit
/// * `min_count` - `filterByExpr` minimum count, `0.0` turns it off
/// * `coef` - 0-based design columns to drop from the null
/// * `contrast` - Column-major contrast weights
/// * `n_contrasts` - Contrast columns
///
/// ### Returns
///
/// Dict with one entry per tested neighbourhood (`nhood`, `status`,
/// `n_samples`) and one per neighbourhood and gene (`gene_nhood`, `gene`,
/// `log_fc`, `f_stat`, `p_values`, `fdr`, `spatial_fdr`).
#[pyfunction]
#[pyo3(signature = (
    f_path_cell, cells, nhoods_i, nhoods_j, index_cell, selected, genes, sample_ids, design,
    params, min_cells_per_sample = 3, min_count = 3.0, coef = None, contrast = None,
    n_contrasts = 1
))]
#[allow(clippy::too_many_arguments)]
pub fn milo_de<'py>(
    py: Python<'py>,
    f_path_cell: &str,
    cells: PyReadonlyArray1<'py, u32>,
    nhoods_i: PyReadonlyArray1<'py, u32>,
    nhoods_j: PyReadonlyArray1<'py, u32>,
    index_cell: PyReadonlyArray1<'py, u32>,
    selected: Option<PyReadonlyArray1<'py, u32>>,
    genes: PyReadonlyArray1<'py, u32>,
    sample_ids: PyReadonlyArray1<'py, u32>,
    design: PyReadonlyArray2<'py, f64>,
    params: &Bound<'py, PyAny>,
    min_cells_per_sample: usize,
    min_count: f64,
    coef: Option<Vec<usize>>,
    contrast: Option<Vec<f64>>,
    n_contrasts: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let params = MiloDeParams {
        min_cells_per_sample,
        min_count,
        edger: from_py(params, "edgeR params")?,
    };
    let reader = ParallelSparseReader::new(f_path_cell).map_err(BvErr::from)?;
    let n_store = reader.dims().total_cells;
    let cells = index_vec(&cells)?;
    let nhoods = store_nhoods(
        &cells,
        &index_vec(&nhoods_i)?,
        index_vec(&nhoods_j)?,
        &index_vec(&index_cell)?,
        n_store,
    )?;
    let samples = store_labels(&cells, &index_vec(&sample_ids)?, n_store)?;
    let genes = index_vec(&genes)?;
    let selected = selected.map(|s| index_vec(&s)).transpose()?;
    let (design, _, n_coef) = rows_f64(&design)?;
    let design = DeDesign {
        design,
        n_coef,
        tested: tested_from(coef, contrast, n_contrasts)?,
    };
    let res = py
        .detach(|| {
            de_nhoods(
                &reader,
                &genes,
                &nhoods,
                selected.as_deref(),
                &samples,
                &design,
                &params,
            )
        })
        .map_err(BvErr::from)?;

    let n_genes: usize = res.iter().map(|h| h.genes.len()).sum();
    let mut gene_nhood = Vec::with_capacity(n_genes);
    let mut gene = Vec::with_capacity(n_genes);
    let mut log_fc = Vec::with_capacity(n_genes);
    let mut f_stat = Vec::with_capacity(n_genes);
    let mut p_values = Vec::with_capacity(n_genes);
    let mut fdr = Vec::with_capacity(n_genes);
    let mut spatial = Vec::with_capacity(n_genes);
    for hood in &res {
        for g in &hood.genes {
            gene_nhood.push(hood.nhood);
            gene.push(g.gene);
            log_fc.push(g.log_fc);
            f_stat.push(g.f_stat);
            p_values.push(g.p_value);
            fdr.push(g.fdr);
            spatial.push(g.spatial_fdr);
        }
    }
    let status: Vec<&str> = res
        .iter()
        .map(|h| match h.status {
            MiloDeStatus::Tested => "tested",
            MiloDeStatus::Empty => "empty",
            MiloDeStatus::InsufficientSamples => "insufficient_samples",
            MiloDeStatus::RankDeficient => "rank_deficient",
            MiloDeStatus::ZeroLibrary => "zero_library",
            MiloDeStatus::NoGenes => "no_genes",
        })
        .collect();
    let nhood: Vec<usize> = res.iter().map(|h| h.nhood).collect();
    let n_samples: Vec<usize> = res.iter().map(|h| h.samples.len()).collect();

    let out = PyDict::new(py);
    out.set_item("nhood", u32_array(py, &nhood))?;
    out.set_item("status", PyList::new(py, status)?)?;
    out.set_item("n_samples", u32_array(py, &n_samples))?;
    out.set_item("gene_nhood", u32_array(py, &gene_nhood))?;
    out.set_item("gene", u32_array(py, &gene))?;
    out.set_item("log_fc", log_fc.into_pyarray(py))?;
    out.set_item("f_stat", f_stat.into_pyarray(py))?;
    out.set_item("p_values", p_values.into_pyarray(py))?;
    out.set_item("fdr", fdr.into_pyarray(py))?;
    out.set_item("spatial_fdr", spatial.into_pyarray(py))?;
    Ok(out)
}

//////////
// MELD //
//////////

/// MELD over a provided kNN
///
/// The twin of `rs_meld_sc` with its kNN supplied.
///
/// ### Params
///
/// * `knn_indices` - `(n_cells, k)` `uint32` kNN without self
/// * `knn_dist` - The matching `float32` distances
/// * `labels` - 0-based sample per cell
/// * `n_labels` - Number of samples
/// * `params` - `to_rust(MeldParams)`
/// * `seed` - Seed for the largest eigenvalue estimate
/// * `verbose` - Controls verbosity
///
/// ### Returns
///
/// Dict with `raw_scores` and `norm_scores`, `(n_cells, n_labels)`
/// `float64`.
#[pyfunction]
#[pyo3(signature = (knn_indices, knn_dist, labels, n_labels, params, seed = 42, verbose = 1))]
#[allow(clippy::too_many_arguments)]
pub fn meld<'py>(
    py: Python<'py>,
    knn_indices: PyReadonlyArray2<'py, u32>,
    knn_dist: PyReadonlyArray2<'py, f32>,
    labels: PyReadonlyArray1<'py, u32>,
    n_labels: usize,
    params: &Bound<'py, PyAny>,
    seed: u64,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let params: MeldParams = from_py(params, "MELD params")?;
    let knn = knn_rows(&knn_indices)?;
    let dist = dist_rows(&knn_dist, knn_indices.shape())?;
    let labels = index_vec(&labels)?;
    let (raw, norm) = py
        .detach(|| meld_rs(&knn, &dist, &labels, n_labels, &params, seed, verbose))
        .map_err(BvErr::from)?;

    let out = PyDict::new(py);
    out.set_item("raw_scores", mat_f64(py, &raw)?)?;
    out.set_item("norm_scores", mat_f64(py, &norm)?)?;
    Ok(out)
}
