//! Sample-replicated differential expression within individual neighbourhoods.

use std::{cmp::Reverse, collections::BinaryHeap};

use bixverse_methods::methods::dge_bulk::{EdgeRQlParams, run_edger_ql_with_filter};
use edge_rs::{
    core::filtering::FilterParams, errors::EdgeErrors, glm::test::Tested,
    utils::design::matrix_rank,
};
use rustc_hash::FxHashMap;

use super::{MiloNhoodGraph, MiloRNhoods, build_nhood_graph, check_nhood_coo, spatial_fdr};
use crate::{
    mc_generation::cell_aggregation_utils::{PseudoBulk, get_pseudo_bulked_counts_dense},
    prelude::*,
};

/// Sample and gene filtering and edgeR fitting options for MiloDE.
#[derive(Clone, Debug)]
pub struct MiloDeParams {
    /// Minimum cells needed to retain a sample in a neighbourhood.
    pub min_cells_per_sample: usize,
    /// `filterByExpr` minimum count. Zero disables the expression filter.
    pub min_count: f64,
    /// Shared edgeR quasi-likelihood fitting options.
    pub edger: EdgeRQlParams,
}

impl Default for MiloDeParams {
    fn default() -> Self {
        Self {
            min_cells_per_sample: 3,
            min_count: 3.0,
            edger: EdgeRQlParams {
                robust: true,
                legacy: true,
                ..Default::default()
            },
        }
    }
}

/// Outcome for one requested neighbourhood.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MiloDeStatus {
    /// The fit produced gene-level results.
    Tested,
    /// The neighbourhood has zero member cells.
    Empty,
    /// Too few samples remained to provide residual degrees of freedom.
    InsufficientSamples,
    /// The retained design has aliased coefficients.
    RankDeficient,
    /// A retained sample has no expression in the supplied genes.
    ZeroLibrary,
    /// No genes survived filtering.
    NoGenes,
}

/// A successfully tested gene in a neighbourhood.
#[derive(Clone, Debug)]
pub struct MiloDeGene {
    /// Original gene index on the reader's axis.
    pub gene: usize,
    /// Tested log2 fold change.
    pub log_fc: f64,
    /// EdgeR quasi-likelihood F statistic.
    pub f_stat: f64,
    /// Raw p-value.
    pub p_value: f64,
    /// BH across retained genes in this neighbourhood.
    pub fdr: f64,
    /// Overlap-weighted BH across neighbourhoods testing this gene.
    pub spatial_fdr: f64,
}

/// Sparse DE results and sample coverage for one requested neighbourhood.
#[derive(Clone, Debug)]
pub struct MiloDeNhood {
    /// Original zero-based neighbourhood column.
    pub nhood: usize,
    /// Original anchor cell index.
    pub anchor: usize,
    /// Retained (sample ID, unique cell count) pairs in design-row order.
    pub samples: Vec<(usize, usize)>,
    /// Outcome of the neighbourhood fit.
    pub status: MiloDeStatus,
    /// Tested genes in ascending index order, empty for an untestable neighbourhood.
    pub genes: Vec<MiloDeGene>,
}

/// Tests expression within each selected Milo neighbourhood.
///
/// `reader` is a cell-major raw-count view in membership order. `genes` contains
/// unique gene indices and defines the library used for normalisation. Each
/// `sample_ids` entry indexes one row of the row-major `design`; include
/// blocking terms for paired observations and aggregate technical replicates
/// under the same ID. `tested` selects one coefficient or contrast.
/// `selected = None` tests all columns; explicit indices retain input order.
///
/// Fits run sequentially, with internal edgeR and reader parallelism. A sample
/// is represented by one raw-count pseudobulk per fit. Gene filtering uses
/// each retained sample as its own group, as in R MiloDE. Both FDR families
/// start from raw p-values. The overlap uses full neighbourhood membership,
/// including cells from samples removed before fitting.
#[allow(clippy::too_many_arguments)]
pub fn de_nhoods<S: SingleCellReading>(
    reader: &S,
    genes: &[usize],
    nhoods: &MiloRNhoods,
    selected: Option<&[usize]>,
    sample_ids: &[usize],
    design: &[f64],
    n_coef: usize,
    tested: &Tested,
    params: &MiloDeParams,
) -> Result<Vec<MiloDeNhood>, ScErrors> {
    let dims = reader.dims();
    let mut genes = genes.to_vec();
    genes.sort_unstable();
    let min_total_count = (1.5 * params.min_count).round_ties_even();
    let valid_test = match tested {
        Tested::Coef(coef) => coef.len() == 1 && coef[0] < n_coef,
        Tested::Contrast {
            values,
            n_contrasts,
        } => {
            *n_contrasts == 1
                && values.len() == n_coef
                && values.iter().all(|v| v.is_finite())
                && values.iter().any(|&v| v != 0.0)
        }
    };
    if dims.total_cells != nhoods.n_cells
        || sample_ids.len() != nhoods.n_cells
        || genes.is_empty()
        || genes.last().is_some_and(|&g| g >= dims.total_genes)
        || genes.windows(2).any(|g| g[0] == g[1])
        || n_coef < 2
        || !design.len().is_multiple_of(n_coef)
        || !valid_test
        || design.iter().any(|v| !v.is_finite())
        || params.min_cells_per_sample == 0
        || params.min_count < 0.0
        || !min_total_count.is_finite()
        || !params.edger.min_mean.is_finite()
        || params.edger.min_mean < 0.0
    {
        return Err(CoreErrors::InvalidArgument(
            "invalid MiloDE cell axis, gene selection, design, contrast or threshold.".into(),
        )
        .into());
    }
    let n_samples = design.len() / n_coef;
    if n_samples <= n_coef
        || sample_ids.iter().any(|&id| id >= n_samples)
        || matrix_rank(design, n_samples, n_coef).map_err(MethodsErrors::from)? != n_coef
    {
        return Err(CoreErrors::InvalidArgument(
            "MiloDE needs valid sample IDs and a full-rank design with residual degrees of freedom.".into(),
        ).into());
    }

    let n = nhoods.index_cells.len();
    check_nhood_coo(&nhoods.nhoods_i, &nhoods.nhoods_j, n, dims.total_cells)?;
    let all: Vec<_>;
    let selected = match selected {
        Some(indices) => indices,
        None => {
            all = (0..n).collect();
            &all
        }
    };
    let mut slots = vec![None; n];
    for (slot, &id) in selected.iter().enumerate() {
        if id >= n || slots[id].replace(slot).is_some() {
            return Err(CoreErrors::InvalidArgument(
                "MiloDE selection must contain distinct, in-range neighbourhood indices.".into(),
            )
            .into());
        }
    }

    let mut cells = vec![Vec::new(); selected.len()];
    for (&cell, &hood) in nhoods.nhoods_i.iter().zip(&nhoods.nhoods_j) {
        if let Some(slot) = slots[hood] {
            cells[slot].push(cell);
        }
    }

    let mut results = Vec::with_capacity(selected.len());
    let mut overlap_input = MiloRNhoods {
        index_cells: Vec::new(),
        nhoods_i: Vec::new(),
        nhoods_j: Vec::new(),
        nhoods_x: Vec::new(),
        n_cells: dims.total_cells,
        kth_distances: Vec::new(),
        sample_counts: Vec::new(),
        nhood_overlap: Vec::new(),
    };
    let mut corrected = Vec::new();
    for (&nhood, mut members) in selected.iter().zip(cells) {
        members.sort_unstable();
        members.dedup();
        let anchor = nhoods.index_cells[nhood];
        let mut result = MiloDeNhood {
            nhood,
            anchor,
            samples: Vec::new(),
            status: MiloDeStatus::Empty,
            genes: Vec::new(),
        };
        if !members.is_empty() {
            let mut buckets = FxHashMap::<usize, Vec<usize>>::default();
            for &cell in &members {
                buckets.entry(sample_ids[cell]).or_default().push(cell);
            }
            let mut buckets: Vec<_> = buckets
                .into_iter()
                .filter(|(_, cells)| cells.len() >= params.min_cells_per_sample)
                .collect();
            buckets.sort_unstable_by_key(|(id, _)| *id);
            result.samples = buckets
                .iter()
                .map(|(id, cells)| (*id, cells.len()))
                .collect();
            result.status = fit_neighbourhood(
                reader,
                &genes,
                buckets,
                design,
                n_coef,
                tested,
                params,
                &mut result.genes,
            )?;
        }
        if result.status == MiloDeStatus::Tested {
            let slot = overlap_input.index_cells.len();
            overlap_input.index_cells.push(anchor);
            overlap_input
                .nhoods_j
                .extend(std::iter::repeat_n(slot, members.len()));
            overlap_input.nhoods_i.extend(members);
            corrected.push((results.len(), std::mem::take(&mut result.genes)));
        }
        results.push(result);
    }

    let (indices, mut profiles): (Vec<_>, Vec<_>) = corrected.into_iter().unzip();
    if profiles.len() == 1 {
        for gene in &mut profiles[0] {
            gene.spatial_fdr = gene.p_value;
        }
    } else if profiles.len() > 1 {
        adjust_spatial(&build_nhood_graph(&overlap_input)?, &mut profiles)?;
    }
    for (i, profile) in indices.into_iter().zip(profiles) {
        results[i].genes = profile;
    }
    Ok(results)
}

/// Fits one neighbourhood using the retained sample IDs to subset the design.
#[allow(clippy::too_many_arguments)]
fn fit_neighbourhood<S: SingleCellReading>(
    reader: &S,
    genes: &[usize],
    buckets: Vec<(usize, Vec<usize>)>,
    design: &[f64],
    n_coef: usize,
    tested: &Tested,
    params: &MiloDeParams,
    results: &mut Vec<MiloDeGene>,
) -> Result<MiloDeStatus, ScErrors> {
    let n_samples = buckets.len();
    if n_samples <= n_coef {
        return Ok(MiloDeStatus::InsufficientSamples);
    }
    let (samples, cells): (Vec<_>, Vec<_>) = buckets.into_iter().unzip();
    let design: Vec<_> = samples
        .iter()
        .flat_map(|&id| design[id * n_coef..(id + 1) * n_coef].iter().copied())
        .collect();
    if matrix_rank(&design, n_samples, n_coef).map_err(MethodsErrors::from)? != n_coef {
        return Ok(MiloDeStatus::RankDeficient);
    }

    let bulk = get_pseudo_bulked_counts_dense(reader, &cells, PseudoBulk::Raw, 0)?;
    let mut counts = Vec::with_capacity(genes.len() * n_samples);
    let mut libraries = vec![0.0; n_samples];
    for &gene in genes {
        let column = bulk.col_as_slice(gene);
        counts.extend_from_slice(column);
        for (total, &count) in libraries.iter_mut().zip(column) {
            *total += count;
        }
    }
    if libraries.iter().all(|&total| total == 0.0) {
        return Ok(MiloDeStatus::NoGenes);
    }
    if libraries.contains(&0.0) {
        return Ok(MiloDeStatus::ZeroLibrary);
    }
    let filter = FilterParams {
        min_count: params.min_count,
        min_total_count: (params.min_count * 1.5).round_ties_even(),
        ..Default::default()
    };
    let edger = EdgeRQlParams {
        filter: params.edger.filter && params.min_count > 0.0,
        ..params.edger
    };
    let fit = match run_edger_ql_with_filter(
        &counts,
        genes.len(),
        n_samples,
        &design,
        n_coef,
        tested,
        &edger,
        Some((&samples, filter)),
    ) {
        Ok(fit) => fit,
        Err(MethodsErrors::EdgeRsError(EdgeErrors::NoGenesAfterFiltering { .. })) => {
            return Ok(MiloDeStatus::NoGenes);
        }
        Err(MethodsErrors::EdgeRsError(
            EdgeErrors::DesignNotFullRank { .. } | EdgeErrors::NotEstimableContrast { .. },
        )) => return Ok(MiloDeStatus::RankDeficient),
        Err(err) => return Err(err.into()),
    };
    results.extend(
        genes
            .iter()
            .zip(fit.genes_to_keep)
            .filter(|(_, keep)| *keep)
            .enumerate()
            .map(|(row, (&gene, _))| MiloDeGene {
                gene,
                log_fc: fit.log_fc[row],
                f_stat: fit.f_stat[row],
                p_value: fit.p_val[row],
                fdr: fit.fdr[row],
                spatial_fdr: f64::NAN,
            }),
    );
    Ok(MiloDeStatus::Tested)
}

/// Merges sorted gene lists and adjusts one tested neighbourhood subset at a time.
pub(super) fn adjust_spatial(
    graph: &MiloNhoodGraph<'_>,
    profiles: &mut [Vec<MiloDeGene>],
) -> Result<(), ScErrors> {
    let mut queue: BinaryHeap<_> = profiles
        .iter()
        .enumerate()
        .filter_map(|(hood, genes)| genes.first().map(|g| Reverse((g.gene, hood, 0))))
        .collect();
    let mut active = vec![false; profiles.len()];
    let mut positions = Vec::new();
    let mut p = Vec::new();
    let mut connectivity = Vec::new();
    while let Some(&Reverse((gene, _, _))) = queue.peek() {
        positions.clear();
        p.clear();
        connectivity.clear();
        while let Some(&Reverse((g, hood, row))) = queue.peek() {
            if g != gene {
                break;
            }
            queue.pop();
            if profiles[hood][row].p_value.is_finite() {
                positions.push((hood, row));
                p.push(profiles[hood][row].p_value);
                active[hood] = true;
            }
            if let Some(next) = profiles[hood].get(row + 1) {
                queue.push(Reverse((next.gene, hood, row + 1)));
            }
        }
        if positions.len() == 1 {
            let (hood, row) = positions[0];
            profiles[hood][row].spatial_fdr = p[0];
            active[hood] = false;
            continue;
        }
        for &(hood, _) in &positions {
            let (neighbours, shared) = graph.overlap().get_neighbours_raw(hood);
            let connected: f64 = neighbours
                .iter()
                .zip(shared)
                .filter(|(other, _)| active[**other as usize])
                .map(|(_, &w)| w)
                .sum();
            connectivity.push(graph.sizes()[hood] as f64 + connected);
        }
        for ((hood, row), adj) in positions
            .iter()
            .copied()
            .zip(spatial_fdr(&p, &connectivity)?)
        {
            profiles[hood][row].spatial_fdr = adj;
            active[hood] = false;
        }
    }
    Ok(())
}
