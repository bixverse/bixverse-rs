//! HALS NMF over single cells and meta cells: the Python twins of
//! `rs_nmf_single_sc`, `rs_nmf_multi_sc`, `rs_nmf_consensus_sc`,
//! `rs_nmf_k_sweep_sc` and their `_mc` siblings.
//!
//! The numerics live in `bixverse-sc` and `bixverse-methods`; this only moves
//! buffers. Every index is 0-based. The crates factorise cells x genes, so
//! their `w` is cells x k and their `h` is k x genes; both come back as is and
//! the Python side flips them, as R's constructors do. A meta cell matrix
//! crosses as its CSR parts.

use bixverse_methods::methods::nmf_programmes::{
    MetaProgrammeParams, match_programmes, meta_programmes,
};
use bixverse_methods::methods::nmf_usage_test::{UsageTestParams, usage_test};
use bixverse_sc::prelude::{CompressedSparseData2, ScErrors};
use bixverse_sc::sc_analysis::nmf_sc::{
    nmf_consensus_run_sc, nmf_consensus_run_sparse, nmf_k_sweep_run_sc, nmf_k_sweep_run_sparse,
    nmf_multiple_run_sc, nmf_multiple_run_sparse, nmf_single_run_sc, nmf_single_run_sparse,
};
use bixverse_sc::sc_analysis::nmf_scores::{
    ProgrammeScores, SpectraScoreParams, refit_usage_tpm, spectra_score,
};
use bixverse_sc_data::store::reader::{ParallelSparseReader, SingleCellReading};
use faer::{Mat, MatRef};
use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2};
use py_common::convert::{csr_from_parts, index_vec, mat_f64, mat_view, mc_counts};
use py_common::error::BvErr;
use py_common::results::{
    consensus_params, hals_opts, nmf_consensus_dict, nmf_multi_dict, nmf_single_dict,
    nmf_sweep_dict, programme_scores_dict,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/////////////
// Helpers //
/////////////

/// The meta cell matrix in `f32`, both layers the values handed over
///
/// ### Params
///
/// * `parts` - `(data, indices, indptr, shape)`
///
/// ### Returns
///
/// The CSR matrix.
fn mc_matrix(
    parts: (
        &PyReadonlyArray1<'_, f32>,
        &PyReadonlyArray1<'_, u32>,
        &PyReadonlyArray1<'_, i64>,
        (usize, usize),
    ),
) -> PyResult<CompressedSparseData2<f32>> {
    csr_from_parts(parts, |x| x)
}

//////////////////
// Single cells //
//////////////////

/// One HALS NMF run over the store
///
/// The twin of `rs_nmf_single_sc`.
///
/// ### Params
///
/// * `f_path_gene` - The gene-based binary
/// * `gene_indices` - 0-based genes
/// * `cell_indices` - 0-based cells
/// * `k` - Components
/// * `preprocessing` - `"none"`, `"sd"` or `"sqrt_sd"`
/// * `use_second_layer` - Factorise the normalised rather than the raw counts
/// * `params` - `to_rust(NmfHalsParams)`
/// * `seed` - Seed for a random initialisation
/// * `verbose` - Controls verbosity
///
/// ### Returns
///
/// See [nmf_single_dict].
#[pyfunction]
#[pyo3(signature = (
    f_path_gene, gene_indices, cell_indices, k, preprocessing, use_second_layer, params,
    seed = 42, verbose = 1
))]
#[allow(clippy::too_many_arguments)]
pub fn nmf_single_sc<'py>(
    py: Python<'py>,
    f_path_gene: &str,
    gene_indices: PyReadonlyArray1<'py, u32>,
    cell_indices: PyReadonlyArray1<'py, u32>,
    k: usize,
    preprocessing: &str,
    use_second_layer: bool,
    params: &Bound<'py, PyAny>,
    seed: usize,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let opts = hals_opts(params, seed)?;
    let (genes, cells) = (index_vec(&gene_indices)?, index_vec(&cell_indices)?);
    let reader = ParallelSparseReader::new(f_path_gene).map_err(BvErr::from)?;
    let res = py
        .detach(|| {
            nmf_single_run_sc(
                &reader,
                &genes,
                &cells,
                k,
                preprocessing,
                use_second_layer,
                Some(opts),
                verbose,
            )
        })
        .map_err(BvErr::from)?;
    nmf_single_dict(py, res)
}

/// Repeated randomly initialised HALS NMF runs over the store
///
/// The twin of `rs_nmf_multi_sc`.
///
/// ### Params
///
/// * `f_path_gene` - The gene-based binary
/// * `gene_indices` - 0-based genes
/// * `cell_indices` - 0-based cells
/// * `k` - Components
/// * `preprocessing` - `"none"`, `"sd"` or `"sqrt_sd"`
/// * `use_second_layer` - Factorise the normalised rather than the raw counts
/// * `params` - `to_rust(NmfHalsParams)`
/// * `n_runs` - Restarts
/// * `seed` - Base seed of the restarts
/// * `verbose` - Controls verbosity
///
/// ### Returns
///
/// See [nmf_multi_dict].
#[pyfunction]
#[pyo3(signature = (
    f_path_gene, gene_indices, cell_indices, k, preprocessing, use_second_layer, params,
    n_runs, seed = 42, verbose = 1
))]
#[allow(clippy::too_many_arguments)]
pub fn nmf_multi_sc<'py>(
    py: Python<'py>,
    f_path_gene: &str,
    gene_indices: PyReadonlyArray1<'py, u32>,
    cell_indices: PyReadonlyArray1<'py, u32>,
    k: usize,
    preprocessing: &str,
    use_second_layer: bool,
    params: &Bound<'py, PyAny>,
    n_runs: usize,
    seed: usize,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let opts = hals_opts(params, seed)?;
    let (genes, cells) = (index_vec(&gene_indices)?, index_vec(&cell_indices)?);
    let reader = ParallelSparseReader::new(f_path_gene).map_err(BvErr::from)?;
    let res = py
        .detach(|| {
            nmf_multiple_run_sc(
                &reader,
                &genes,
                &cells,
                k,
                preprocessing,
                use_second_layer,
                Some(opts),
                n_runs,
                seed,
                verbose,
            )
        })
        .map_err(BvErr::from)?;
    nmf_multi_dict(py, res)
}

/// Consensus HALS NMF over the store
///
/// The twin of `rs_nmf_consensus_sc`, the consensus seed injected from
/// `seed` as R does.
///
/// ### Params
///
/// * `f_path_gene` - The gene-based binary
/// * `gene_indices` - 0-based genes
/// * `cell_indices` - 0-based cells
/// * `k` - Components
/// * `preprocessing` - `"none"`, `"sd"` or `"sqrt_sd"`
/// * `use_second_layer` - Factorise the normalised rather than the raw counts
/// * `params` - `to_rust(NmfHalsParams)`
/// * `consensus` - `to_rust(NmfConsensusParams)`
/// * `n_runs` - Restarts
/// * `seed` - Base seed of the restarts and the consensus k-means
/// * `verbose` - Controls verbosity
///
/// ### Returns
///
/// See [nmf_consensus_dict].
#[pyfunction]
#[pyo3(signature = (
    f_path_gene, gene_indices, cell_indices, k, preprocessing, use_second_layer, params,
    consensus, n_runs, seed = 42, verbose = 1
))]
#[allow(clippy::too_many_arguments)]
pub fn nmf_consensus_sc<'py>(
    py: Python<'py>,
    f_path_gene: &str,
    gene_indices: PyReadonlyArray1<'py, u32>,
    cell_indices: PyReadonlyArray1<'py, u32>,
    k: usize,
    preprocessing: &str,
    use_second_layer: bool,
    params: &Bound<'py, PyAny>,
    consensus: &Bound<'py, PyAny>,
    n_runs: usize,
    seed: usize,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let opts = hals_opts(params, seed)?;
    let cons = consensus_params(consensus, seed)?;
    let (genes, cells) = (index_vec(&gene_indices)?, index_vec(&cell_indices)?);
    let reader = ParallelSparseReader::new(f_path_gene).map_err(BvErr::from)?;
    let res = py
        .detach(|| {
            nmf_consensus_run_sc(
                &reader,
                &genes,
                &cells,
                k,
                preprocessing,
                use_second_layer,
                Some(opts),
                Some(cons),
                n_runs,
                seed,
                verbose,
            )
        })
        .map_err(BvErr::from)?;
    nmf_consensus_dict(py, res)
}

/// Consensus HALS NMF over a range of k on the store
///
/// The twin of `rs_nmf_k_sweep_sc`.
///
/// ### Params
///
/// * `f_path_gene` - The gene-based binary
/// * `gene_indices` - 0-based genes
/// * `cell_indices` - 0-based cells
/// * `k_range` - The ranks to evaluate
/// * `preprocessing` - `"none"`, `"sd"` or `"sqrt_sd"`
/// * `use_second_layer` - Factorise the normalised rather than the raw counts
/// * `params` - `to_rust(NmfHalsParams)`
/// * `consensus` - `to_rust(NmfConsensusParams)`
/// * `n_runs` - Restarts per k
/// * `seed` - Base seed of the restarts and the consensus k-means
/// * `verbose` - Controls verbosity
///
/// ### Returns
///
/// See [nmf_sweep_dict].
#[pyfunction]
#[pyo3(signature = (
    f_path_gene, gene_indices, cell_indices, k_range, preprocessing, use_second_layer,
    params, consensus, n_runs, seed = 42, verbose = 1
))]
#[allow(clippy::too_many_arguments)]
pub fn nmf_k_sweep_sc<'py>(
    py: Python<'py>,
    f_path_gene: &str,
    gene_indices: PyReadonlyArray1<'py, u32>,
    cell_indices: PyReadonlyArray1<'py, u32>,
    k_range: Vec<usize>,
    preprocessing: &str,
    use_second_layer: bool,
    params: &Bound<'py, PyAny>,
    consensus: &Bound<'py, PyAny>,
    n_runs: usize,
    seed: usize,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let opts = hals_opts(params, seed)?;
    let cons = consensus_params(consensus, seed)?;
    let (genes, cells) = (index_vec(&gene_indices)?, index_vec(&cell_indices)?);
    let reader = ParallelSparseReader::new(f_path_gene).map_err(BvErr::from)?;
    let res = py
        .detach(|| {
            nmf_k_sweep_run_sc(
                &reader,
                &genes,
                &cells,
                &k_range,
                preprocessing,
                use_second_layer,
                Some(opts),
                Some(cons),
                n_runs,
                seed,
                verbose,
            )
        })
        .map_err(BvErr::from)?;
    nmf_sweep_dict(py, res)
}

////////////////
// Meta cells //
////////////////

/// One HALS NMF run over meta cells
///
/// The twin of `rs_nmf_single_mc`.
///
/// ### Params
///
/// * `data` - CSR counts of the selected meta cells and genes, the layer
///   `use_second_layer` picks
/// * `indices` - CSR column indices
/// * `indptr` - CSR row pointers
/// * `shape` - `(n_metacells, n_genes)`
/// * `k` - Components
/// * `preprocessing` - `"none"`, `"sd"` or `"sqrt_sd"`
/// * `use_second_layer` - Normalised (`True`) or raw counts
/// * `params` - `to_rust(NmfHalsParams)`
/// * `seed` - Seed for a random initialisation
/// * `verbose` - Controls verbosity
///
/// ### Returns
///
/// See [nmf_single_dict].
#[pyfunction]
#[pyo3(signature = (
    data, indices, indptr, shape, k, preprocessing, use_second_layer, params, seed = 42,
    verbose = 1
))]
#[allow(clippy::too_many_arguments)]
pub fn nmf_single_mc<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, f32>,
    indices: PyReadonlyArray1<'py, u32>,
    indptr: PyReadonlyArray1<'py, i64>,
    shape: (usize, usize),
    k: usize,
    preprocessing: &str,
    use_second_layer: bool,
    params: &Bound<'py, PyAny>,
    seed: usize,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let opts = hals_opts(params, seed)?;
    let m = mc_matrix((&data, &indices, &indptr, shape))?;
    let res = py
        .detach(|| {
            nmf_single_run_sparse(m, k, preprocessing, use_second_layer, Some(opts), verbose)
        })
        .map_err(BvErr::from)?;
    nmf_single_dict(py, res)
}

/// Repeated randomly initialised HALS NMF runs over meta cells
///
/// The twin of `rs_nmf_multi_mc`.
///
/// ### Params
///
/// * `data` - CSR counts, the layer `use_second_layer` picks
/// * `indices` - CSR column indices
/// * `indptr` - CSR row pointers
/// * `shape` - `(n_metacells, n_genes)`
/// * `k` - Components
/// * `preprocessing` - `"none"`, `"sd"` or `"sqrt_sd"`
/// * `use_second_layer` - Normalised (`True`) or raw counts
/// * `params` - `to_rust(NmfHalsParams)`
/// * `n_runs` - Restarts
/// * `seed` - Base seed of the restarts
/// * `verbose` - Controls verbosity
///
/// ### Returns
///
/// See [nmf_multi_dict].
#[pyfunction]
#[pyo3(signature = (
    data, indices, indptr, shape, k, preprocessing, use_second_layer, params, n_runs,
    seed = 42, verbose = 1
))]
#[allow(clippy::too_many_arguments)]
pub fn nmf_multi_mc<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, f32>,
    indices: PyReadonlyArray1<'py, u32>,
    indptr: PyReadonlyArray1<'py, i64>,
    shape: (usize, usize),
    k: usize,
    preprocessing: &str,
    use_second_layer: bool,
    params: &Bound<'py, PyAny>,
    n_runs: usize,
    seed: usize,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let opts = hals_opts(params, seed)?;
    let m = mc_matrix((&data, &indices, &indptr, shape))?;
    let res = py
        .detach(|| {
            nmf_multiple_run_sparse(
                m,
                k,
                preprocessing,
                use_second_layer,
                Some(opts),
                n_runs,
                seed,
                verbose,
            )
        })
        .map_err(BvErr::from)?;
    nmf_multi_dict(py, res)
}

/// Consensus HALS NMF over meta cells
///
/// The twin of `rs_nmf_consensus_mc`.
///
/// ### Params
///
/// * `data` - CSR counts, the layer `use_second_layer` picks
/// * `indices` - CSR column indices
/// * `indptr` - CSR row pointers
/// * `shape` - `(n_metacells, n_genes)`
/// * `k` - Components
/// * `preprocessing` - `"none"`, `"sd"` or `"sqrt_sd"`
/// * `use_second_layer` - Normalised (`True`) or raw counts
/// * `params` - `to_rust(NmfHalsParams)`
/// * `consensus` - `to_rust(NmfConsensusParams)`
/// * `n_runs` - Restarts
/// * `seed` - Base seed of the restarts and the consensus k-means
/// * `verbose` - Controls verbosity
///
/// ### Returns
///
/// See [nmf_consensus_dict].
#[pyfunction]
#[pyo3(signature = (
    data, indices, indptr, shape, k, preprocessing, use_second_layer, params, consensus,
    n_runs, seed = 42, verbose = 1
))]
#[allow(clippy::too_many_arguments)]
pub fn nmf_consensus_mc<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, f32>,
    indices: PyReadonlyArray1<'py, u32>,
    indptr: PyReadonlyArray1<'py, i64>,
    shape: (usize, usize),
    k: usize,
    preprocessing: &str,
    use_second_layer: bool,
    params: &Bound<'py, PyAny>,
    consensus: &Bound<'py, PyAny>,
    n_runs: usize,
    seed: usize,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let opts = hals_opts(params, seed)?;
    let cons = consensus_params(consensus, seed)?;
    let m = mc_matrix((&data, &indices, &indptr, shape))?;
    let res = py
        .detach(|| {
            nmf_consensus_run_sparse(
                m,
                k,
                preprocessing,
                use_second_layer,
                Some(opts),
                Some(cons),
                n_runs,
                seed,
                verbose,
            )
        })
        .map_err(BvErr::from)?;
    nmf_consensus_dict(py, res)
}

/// Consensus HALS NMF over a range of k on meta cells
///
/// The twin of `rs_nmf_k_sweep_mc`.
///
/// ### Params
///
/// * `data` - CSR counts, the layer `use_second_layer` picks
/// * `indices` - CSR column indices
/// * `indptr` - CSR row pointers
/// * `shape` - `(n_metacells, n_genes)`
/// * `k_range` - The ranks to evaluate
/// * `preprocessing` - `"none"`, `"sd"` or `"sqrt_sd"`
/// * `use_second_layer` - Normalised (`True`) or raw counts
/// * `params` - `to_rust(NmfHalsParams)`
/// * `consensus` - `to_rust(NmfConsensusParams)`
/// * `n_runs` - Restarts per k
/// * `seed` - Base seed of the restarts and the consensus k-means
/// * `verbose` - Controls verbosity
///
/// ### Returns
///
/// See [nmf_sweep_dict].
#[pyfunction]
#[pyo3(signature = (
    data, indices, indptr, shape, k_range, preprocessing, use_second_layer, params,
    consensus, n_runs, seed = 42, verbose = 1
))]
#[allow(clippy::too_many_arguments)]
pub fn nmf_k_sweep_mc<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, f32>,
    indices: PyReadonlyArray1<'py, u32>,
    indptr: PyReadonlyArray1<'py, i64>,
    shape: (usize, usize),
    k_range: Vec<usize>,
    preprocessing: &str,
    use_second_layer: bool,
    params: &Bound<'py, PyAny>,
    consensus: &Bound<'py, PyAny>,
    n_runs: usize,
    seed: usize,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let opts = hals_opts(params, seed)?;
    let cons = consensus_params(consensus, seed)?;
    let m = mc_matrix((&data, &indices, &indptr, shape))?;
    let res = py
        .detach(|| {
            nmf_k_sweep_run_sparse(
                m,
                &k_range,
                preprocessing,
                use_second_layer,
                Some(opts),
                Some(cons),
                n_runs,
                seed,
                verbose,
            )
        })
        .map_err(BvErr::from)?;
    nmf_sweep_dict(py, res)
}

/////////////////////////////
// Gene scores and spectra //
/////////////////////////////

/// Gene scores and TPM spectra, then the optional usage refit
///
/// ### Params
///
/// * `gene_reader` - Reader over the gene-major counts
/// * `cell_reader` - Reader over the cell-major counts, for the library sizes
/// * `cell_indices` - 0-based cells, the columns of `usage`
/// * `usage` - `(k, n_cells)` raw usages
/// * `hvg_indices` - 0-based genes the NMF was fitted on, for the refit
/// * `params` - Top genes per programme and genes per block
/// * `refit` - Refit the usages on the standardised TPM, as cNMF does
///
/// ### Returns
///
/// The scores and the refitted usages, if asked for.
fn scores_and_refit<G: SingleCellReading, C: SingleCellReading>(
    gene_reader: &G,
    cell_reader: &C,
    cell_indices: &[usize],
    usage: MatRef<f64>,
    hvg_indices: &[usize],
    params: SpectraScoreParams,
    refit: bool,
) -> Result<(ProgrammeScores, Option<Mat<f64>>), ScErrors> {
    let scores = spectra_score(gene_reader, cell_reader, cell_indices, usage, Some(params))?;
    let refitted = refit
        .then(|| refit_usage_tpm(gene_reader, cell_reader, cell_indices, hvg_indices, &scores))
        .transpose()?;
    Ok((scores, refitted))
}

/// Gene scores and TPM spectra of NMF programmes over the store
///
/// ### Params
///
/// * `f_path_gene` - The gene-based binary
/// * `f_path_cell` - The cell-based binary, for the library sizes
/// * `cell_indices` - 0-based cells, the columns of `usage`
/// * `usage` - `(k, n_cells)` raw usages
/// * `hvg_indices` - 0-based genes the NMF was fitted on
/// * `n_top_genes` - Top genes per programme
/// * `gene_block` - Genes per block
/// * `refit` - Refit the usages on the standardised TPM
///
/// ### Returns
///
/// See [programme_scores_dict].
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn spectra_score_sc<'py>(
    py: Python<'py>,
    f_path_gene: &str,
    f_path_cell: &str,
    cell_indices: PyReadonlyArray1<'py, u32>,
    usage: PyReadonlyArray2<'py, f64>,
    hvg_indices: PyReadonlyArray1<'py, u32>,
    n_top_genes: usize,
    gene_block: usize,
    refit: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (cells, hvg) = (index_vec(&cell_indices)?, index_vec(&hvg_indices)?);
    let view = mat_view(&usage)?;
    let params = SpectraScoreParams::new(n_top_genes, gene_block);
    let gene_reader = ParallelSparseReader::new(f_path_gene).map_err(BvErr::from)?;
    let cell_reader = ParallelSparseReader::new(f_path_cell).map_err(BvErr::from)?;
    let (scores, refitted) = py
        .detach(|| {
            scores_and_refit(
                &gene_reader,
                &cell_reader,
                &cells,
                view,
                &hvg,
                params,
                refit,
            )
        })
        .map_err(BvErr::from)?;
    programme_scores_dict(py, scores, refitted)
}

/// Gene scores and TPM spectra of NMF programmes over meta cells
///
/// ### Params
///
/// * `raw` - Raw meta cell counts, CSR data
/// * `norm` - Normalised layer, same structure
/// * `indices` - CSR column indices
/// * `indptr` - CSR row pointers
/// * `shape` - `(meta cells, genes)`
/// * `cell_indices` - 0-based meta cell rows, the columns of `usage`
/// * `usage` - `(k, n_cells)` raw usages
/// * `hvg_indices` - 0-based genes the NMF was fitted on
/// * `n_top_genes` - Top genes per programme
/// * `gene_block` - Genes per block
/// * `refit` - Refit the usages on the standardised TPM
///
/// ### Returns
///
/// See [programme_scores_dict].
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn spectra_score_mc<'py>(
    py: Python<'py>,
    raw: PyReadonlyArray1<'py, f32>,
    norm: PyReadonlyArray1<'py, f32>,
    indices: PyReadonlyArray1<'py, u32>,
    indptr: PyReadonlyArray1<'py, i64>,
    shape: (usize, usize),
    cell_indices: PyReadonlyArray1<'py, u32>,
    usage: PyReadonlyArray2<'py, f64>,
    hvg_indices: PyReadonlyArray1<'py, u32>,
    n_top_genes: usize,
    gene_block: usize,
    refit: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let counts = mc_counts((&raw, &norm, &indices, &indptr, shape))?;
    let (cells, hvg) = (index_vec(&cell_indices)?, index_vec(&hvg_indices)?);
    let view = mat_view(&usage)?;
    let params = SpectraScoreParams::new(n_top_genes, gene_block);
    let (scores, refitted) = py
        .detach(|| {
            scores_and_refit(
                &counts.genes(),
                &counts.cells(),
                &cells,
                view,
                &hvg,
                params,
                refit,
            )
        })
        .map_err(BvErr::from)?;
    programme_scores_dict(py, scores, refitted)
}

//////////////////////////
// Comparing programmes //
//////////////////////////

/// Test programme usage between two groups of samples
///
/// ### Params
///
/// * `usage` - `(k, n_cells)` raw usages
/// * `sample` - 0-based sample of every cell
/// * `sample_group` - 0 or 1 per sample
/// * `sample_pair` - 0-based pair of every sample, or `None` if unpaired
/// * `n_perm` - Largest number of relabellings, 1 to 1,000,000
/// * `clr` - Test centred log-ratios
/// * `seed` - Seed of the random relabellings
///
/// ### Returns
///
/// Dict with `sample_usage` `(samples, k)` and, per programme, `mean_a`,
/// `mean_b`, `pval`, `qval`, `pval_perm` and `qval_perm`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn nmf_usage_test<'py>(
    py: Python<'py>,
    usage: PyReadonlyArray2<'py, f64>,
    sample: PyReadonlyArray1<'py, u32>,
    sample_group: PyReadonlyArray1<'py, u32>,
    sample_pair: Option<PyReadonlyArray1<'py, u32>>,
    n_perm: usize,
    clr: bool,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let view = mat_view(&usage)?;
    let (sample, group) = (index_vec(&sample)?, index_vec(&sample_group)?);
    let pair = sample_pair.as_ref().map(index_vec).transpose()?;
    let params = UsageTestParams::new(n_perm, clr, seed);
    let res = py
        .detach(|| usage_test(view, &sample, &group, pair.as_deref(), Some(params)))
        .map_err(|e| BvErr::from(ScErrors::from(e)))?;

    let out = PyDict::new(py);
    out.set_item("sample_usage", mat_f64(py, &res.sample_usage)?)?;
    for (name, values) in [
        ("mean_a", res.mean_a),
        ("mean_b", res.mean_b),
        ("pval", res.pval),
        ("qval", res.qval),
        ("pval_perm", res.pval_perm),
        ("qval_perm", res.qval_perm),
    ] {
        out.set_item(name, values.into_pyarray(py))?;
    }
    Ok(out)
}

/// Match the programmes of two fits
///
/// ### Params
///
/// * `a` - `(genes, k_a)` scores
/// * `b` - `(genes, k_b)` scores on the same genes
///
/// ### Returns
///
/// Dict with `similarity` `(k_a, k_b)` and `pairs`, a list of 0-based columns
/// `(a, b)`.
#[pyfunction]
pub fn nmf_match_programmes<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f64>,
    b: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let (a, b) = (mat_view(&a)?, mat_view(&b)?);
    let res = py
        .detach(|| match_programmes(a, b))
        .map_err(|e| BvErr::from(ScErrors::from(e)))?;

    let out = PyDict::new(py);
    out.set_item("similarity", mat_f64(py, &res.similarity)?)?;
    out.set_item("pairs", res.pairs)?;
    Ok(out)
}

/// Meta-programmes across samples
///
/// ### Params
///
/// * `scores` - One `(genes, programmes)` array per sample, on the same genes
/// * `n_top_genes` - Genes per programme
/// * `intra_min` - Recurrence within a sample
/// * `intra_max` - Redundancy within a sample
/// * `inter_min` - Recurrence in another sample
/// * `min_overlap` - Overlap that links two programmes
/// * `min_group_size` - Links a seed must exceed
///
/// ### Returns
///
/// Dict with, per programme over all samples, `selected` and `label` (`None`
/// without one), and `genes`, the gene positions of every meta-programme.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn nmf_meta_programmes<'py>(
    py: Python<'py>,
    scores: Vec<PyReadonlyArray2<'py, f64>>,
    n_top_genes: usize,
    intra_min: usize,
    intra_max: usize,
    inter_min: usize,
    min_overlap: usize,
    min_group_size: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let views = scores.iter().map(mat_view).collect::<PyResult<Vec<_>>>()?;
    let params = MetaProgrammeParams::new(
        n_top_genes,
        intra_min,
        intra_max,
        inter_min,
        min_overlap,
        min_group_size,
    );
    let res = py
        .detach(|| meta_programmes(&views, Some(params)))
        .map_err(|e| BvErr::from(ScErrors::from(e)))?;

    let out = PyDict::new(py);
    out.set_item("selected", res.selected)?;
    out.set_item("label", res.label)?;
    out.set_item("genes", res.genes)?;
    Ok(out)
}
