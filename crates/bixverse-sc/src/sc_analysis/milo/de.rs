//! Sample-replicated differential expression within individual neighbourhoods.

use std::{cmp::Reverse, collections::BinaryHeap};

use bixverse_methods::methods::dge_bulk::{EdgeRQlParams, run_edger_ql_with_filter};
use edge_rs::{
    core::filtering::FilterParams, errors::EdgeErrors, glm::test::Tested,
    utils::design::matrix_rank,
};
use rustc_hash::FxHashMap;

use super::da::check_nhood_coo;
use super::{MiloNhoodGraph, MiloRNhoods, build_nhood_graph, spatial_fdr};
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

impl MiloDeParams {
    /// Create new [MiloDeParams] with the given minimum cells per sample and
    /// minimum count, using the current edgeR QL path (`robust = true`,
    /// `legacy = false`).
    ///
    /// ### Params
    ///
    /// * `min_cells_per_sample` - Minimum cells needed to retain a sample in a
    ///   neighbourhood.
    /// * `min_count` - `filterByExpr` minimum count. Zero disables the
    ///   expression filter.
    ///
    /// ### Returns
    ///
    /// A new [MiloDeParams] with `min_cells_per_sample`, `min_count` and
    /// default edgeR QL fitting options.
    pub fn new(min_cells_per_sample: usize, min_count: f64) -> Self {
        Self {
            min_cells_per_sample,
            min_count,
            edger: EdgeRQlParams {
                robust: true,
                legacy: false,
                ..Default::default()
            },
        }
    }
}

impl Default for MiloDeParams {
    /// The default [MiloDeParams].
    ///
    /// ### Returns
    ///
    /// The defaults (`min_cells_per_sample = 3`, `min_count = 3.0`).
    fn default() -> Self {
        Self::new(3, 3.0)
    }
}

/// Design matrix and tested coefficient for differential expression.
#[derive(Clone, Debug)]
pub struct DeDesign {
    /// Row-major design matrix, `n_samples * n_coef`.
    pub design: Vec<f64>,
    /// Number of design columns.
    pub n_coef: usize,
    /// Coefficient or contrast to test.
    pub tested: Tested,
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
///
/// ### Params
///
/// * `reader` - Cell-major raw-count view in membership order
/// * `genes` - Unique gene indices defining the normalisation library
/// * `nhoods` - Cell-to-neighbourhood membership
/// * `selected` - Neighbourhood indices to test, or `None` for all
/// * `sample_ids` - Design row index for each cell
/// * `design` - Sample design and coefficient or contrast to test
/// * `params` - Sample retention, gene filtering and edgeR settings
///
/// ### Returns
///
/// One result per selected neighbourhood, in selection order, including skipped fits.
pub fn de_nhoods<S: SingleCellReading>(
    reader: &S,
    genes: &[usize],
    nhoods: &MiloRNhoods,
    selected: Option<&[usize]>,
    sample_ids: &[usize],
    design: &DeDesign,
    params: &MiloDeParams,
) -> Result<Vec<MiloDeNhood>, ScErrors> {
    let dims = reader.dims();
    let mut genes = genes.to_vec();
    genes.sort_unstable();

    let n_coef = design.n_coef;
    let tested = &design.tested;

    if dims.total_cells != nhoods.n_cells {
        return Err(ScErrors::MiloNhoodCellAxisMismatch {
            nhood_n_cells: nhoods.n_cells,
            n_cells: dims.total_cells,
        });
    }
    if sample_ids.len() != nhoods.n_cells {
        return Err(ScErrors::MiloInvalidDesign {
            reason: format!(
                "sample_ids has {} entries but neighbourhoods cover {} cells",
                sample_ids.len(),
                nhoods.n_cells
            ),
        });
    }

    if genes.is_empty() {
        return Err(ScErrors::MiloInvalidGeneSelection {
            reason: "no genes supplied".into(),
        });
    }
    if let Some(&bad) = genes.last()
        && bad >= dims.total_genes
    {
        return Err(ScErrors::MiloInvalidGeneSelection {
            reason: format!("gene index {bad} is outside 0..{}", dims.total_genes),
        });
    }
    if genes.windows(2).any(|g| g[0] == g[1]) {
        return Err(ScErrors::MiloInvalidGeneSelection {
            reason: "gene indices contain duplicates".into(),
        });
    }

    if n_coef < 2 {
        return Err(ScErrors::MiloInvalidDesign {
            reason: format!("n_coef is {n_coef}, needs at least 2"),
        });
    }
    if !design.design.len().is_multiple_of(n_coef) {
        return Err(ScErrors::MiloInvalidDesign {
            reason: format!(
                "design length {} is not a multiple of n_coef {n_coef}",
                design.design.len()
            ),
        });
    }
    if design.design.iter().any(|v| !v.is_finite()) {
        return Err(ScErrors::MiloInvalidDesign {
            reason: "design contains non-finite values".into(),
        });
    }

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
    if !valid_test {
        return Err(ScErrors::MiloInvalidDesign {
            reason: "contrast or coefficient specification is invalid".into(),
        });
    }

    if params.min_cells_per_sample == 0 {
        return Err(ScErrors::MiloInvalidParameter {
            reason: "min_cells_per_sample must be at least 1".into(),
        });
    }
    if params.min_count < 0.0 {
        return Err(ScErrors::MiloInvalidParameter {
            reason: format!("min_count is {}", params.min_count),
        });
    }
    if !params.edger.min_mean.is_finite() || params.edger.min_mean < 0.0 {
        return Err(ScErrors::MiloInvalidParameter {
            reason: format!("edger.min_mean is {}", params.edger.min_mean),
        });
    }

    let n_samples = design.design.len() / n_coef;
    if n_samples <= n_coef
        || sample_ids.iter().any(|&id| id >= n_samples)
        || matrix_rank(&design.design, n_samples, n_coef).map_err(MethodsErrors::from)? != n_coef
    {
        return Err(ScErrors::MiloInvalidDesign {
            reason: "MiloDE needs valid sample IDs and a full-rank design with residual degrees of freedom.".into(),
        });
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
            result.status =
                fit_neighbourhood(reader, &genes, buckets, design, params, &mut result.genes)?;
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
///
/// ### Params
///
/// * `reader` - Cell-major count reader
/// * `genes` - Sorted gene indices to test
/// * `buckets` - Retained sample IDs paired with their cells
/// * `design` - Full sample design and test
/// * `params` - Filtering and edgeR settings
/// * `results` - Destination for tested genes
///
/// ### Returns
///
/// The fit status, or an error if fitting fails.
fn fit_neighbourhood<S: SingleCellReading>(
    reader: &S,
    genes: &[usize],
    buckets: Vec<(usize, Vec<usize>)>,
    design: &DeDesign,
    params: &MiloDeParams,
    results: &mut Vec<MiloDeGene>,
) -> Result<MiloDeStatus, ScErrors> {
    let n_coef = design.n_coef;
    let n_samples = buckets.len();
    if n_samples <= n_coef {
        return Ok(MiloDeStatus::InsufficientSamples);
    }
    let (samples, cells): (Vec<_>, Vec<_>) = buckets.into_iter().unzip();
    let design_slice: Vec<_> = samples
        .iter()
        .flat_map(|&id| {
            design.design[id * n_coef..(id + 1) * n_coef]
                .iter()
                .copied()
        })
        .collect();
    if matrix_rank(&design_slice, n_samples, n_coef).map_err(MethodsErrors::from)? != n_coef {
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
        &design_slice,
        n_coef,
        &design.tested,
        &edger,
        Some((&samples, filter)),
        true,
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
///
/// ### Params
///
/// * `graph` - Shared-cell graph on the tested neighbourhood axis
/// * `profiles` - Gene results sorted by gene within each neighbourhood
///
/// ### Returns
///
/// Success after updating spatial FDR in place.
fn adjust_spatial(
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn milode_spatial_uses_only_tested_neighbours_and_includes_diagonal() {
        let nhoods = MiloRNhoods {
            index_cells: vec![0, 1, 3, 5],
            nhoods_i: vec![0, 1, 2, 1, 2, 3, 3, 4, 5],
            nhoods_j: vec![0, 0, 0, 1, 1, 1, 2, 2, 3],
            nhoods_x: vec![1.0; 9],
            n_cells: 6,
            kth_distances: vec![],
            sample_counts: vec![],
            nhood_overlap: vec![],
        };
        let gene = |gene, p_value| MiloDeGene {
            gene,
            p_value,
            log_fc: 1.0,
            f_stat: 2.0,
            fdr: 0.9,
            spatial_fdr: f64::NAN,
        };
        let mut a = vec![
            vec![gene(0, 0.01), gene(1, 0.01), gene(3, 0.15), gene(4, 0.0)],
            vec![gene(0, 0.03), gene(2, 0.7), gene(4, 0.0)],
            vec![gene(0, 0.9), gene(1, 0.4), gene(4, 0.5)],
            vec![gene(3, 0.15)],
        ];
        adjust_spatial(&build_nhood_graph(&nhoods).unwrap(), &mut a).unwrap();
        let expected = [
            vec![0.035, 0.025, 0.15, 0.0],
            vec![0.7 * 0.03 / (0.2 + 1.0 / 6.0), 0.7, 0.0],
            vec![0.9, 0.4, 0.5],
            vec![0.15],
        ];
        for (genes, expected) in a.iter().zip(expected) {
            for (res, want) in genes.iter().zip(expected) {
                assert!((res.spatial_fdr - want).abs() < 1e-14);
                assert_eq!(res.fdr, 0.9);
            }
        }
    }

    /// The skip outcomes of one fit: aliased design columns, a sample with no
    /// expression in the genes, no gene through the filter and too few
    /// samples.
    #[test]
    fn milode_fit_reports_skip_status() {
        use bixverse_sc_data::store::in_memory::{InMemoryCounts, NormLayer};
        use edge_rs::glm::test::Tested;

        // 8 cells, 2 per sample, 3 genes; sample 3 has no counts in gene 0
        let dense: [[u32; 3]; 8] = [
            [5, 3, 0],
            [7, 2, 1],
            [6, 4, 0],
            [9, 1, 2],
            [4, 5, 1],
            [8, 3, 0],
            [0, 6, 2],
            [0, 2, 3],
        ];
        let (mut data, mut indices, mut indptr) = (Vec::new(), Vec::new(), vec![0usize]);
        for row in &dense {
            for (g, &v) in row.iter().enumerate().filter(|(_, v)| **v > 0) {
                data.push(v);
                indices.push(g as u32);
            }
            indptr.push(data.len());
        }
        let store = InMemoryCounts::new(
            &data,
            &indices,
            indptr,
            true,
            (8, 3),
            NormLayer::Derived { target_size: 1e4 },
            None,
        )
        .unwrap();
        let reader = store.cells();
        let buckets = || {
            (0..4)
                .map(|s| (s, vec![2 * s, 2 * s + 1]))
                .collect::<Vec<_>>()
        };
        let de = |design: Vec<f64>| DeDesign {
            design,
            n_coef: 2,
            tested: Tested::Coef(vec![1]),
        };
        let fit_with = |genes: &[usize], design: &DeDesign, params: &MiloDeParams| {
            let mut out = Vec::new();
            fit_neighbourhood(&reader, genes, buckets(), design, params, &mut out).unwrap()
        };
        let fit =
            |genes: &[usize], design: &DeDesign| fit_with(genes, design, &MiloDeParams::default());
        let group = de(vec![1., 0., 1., 0., 1., 1., 1., 1.]);
        let aliased = de(vec![1., 1., 1., 1., 1., 1., 1., 1.]);

        assert_eq!(fit(&[0, 1], &aliased), MiloDeStatus::RankDeficient);
        assert_eq!(fit(&[0], &group), MiloDeStatus::ZeroLibrary);
        assert_eq!(
            fit_with(&[0, 1, 2], &group, &MiloDeParams::new(3, 1e6)),
            MiloDeStatus::NoGenes
        );
        assert_eq!(fit(&[0, 1, 2], &group), MiloDeStatus::Tested);
        let empty = vec![vec![0, 1], vec![2, 3]];
        let mut out = Vec::new();
        assert_eq!(
            fit_neighbourhood(
                &reader,
                &[2],
                empty
                    .into_iter()
                    .enumerate()
                    .map(|(s, c)| (s * 2, c))
                    .collect(),
                &de(vec![1., 0., 1., 0., 1., 1., 1., 1.]),
                &MiloDeParams::default(),
                &mut out,
            )
            .unwrap(),
            MiloDeStatus::InsufficientSamples
        );
    }

    #[test]
    fn milode_preserves_pairs_and_neighbourhood_status() {
        use bixverse_sc_data::store::in_memory::{InMemoryCounts, NormLayer};
        use edge_rs::glm::test::Tested;
        use rand::{RngExt, SeedableRng, rngs::StdRng};

        let n_samples = 12;
        let n_genes = 48;
        let n_cells = n_samples * 4;
        let mut rng = StdRng::seed_from_u64(42);
        let mut data = Vec::new();
        let mut indices = Vec::new();
        let mut offsets = vec![0u64];
        for cell in 0..n_cells {
            for gene in 0..n_genes - 1 {
                let count = rng.random_range(3..18) + gene as u32 % 4;
                let treated = (cell / 4) % 2 == 1;
                let count = if (gene == 0 && treated) || (gene == 1 && !treated) {
                    5 * count
                } else {
                    count
                };
                data.push(count);
                indices.push(gene as u32);
            }
            offsets.push(data.len() as u64);
        }
        let counts = CompressedSparseData2::<u32, f32>::from_parts(
            data,
            indices,
            offsets,
            None,
            CompressedSparseFormat::Csr,
            (n_cells, n_genes),
        );
        let store = InMemoryCounts::new(
            &counts.data,
            &counts.indices,
            counts.indptr.iter().map(|&p| p as usize).collect(),
            true,
            counts.shape,
            NormLayer::Derived { target_size: 1e4 },
            Some(1e4),
        )
        .unwrap();
        let reader = store.cells();
        let mut nhoods = MiloRNhoods {
            index_cells: vec![0, 1, 2, 0],
            nhoods_i: Vec::new(),
            nhoods_j: Vec::new(),
            nhoods_x: Vec::new(),
            n_cells,
            kth_distances: vec![],
            sample_counts: vec![],
            nhood_overlap: vec![],
        };
        for cell in (0..n_cells).rev() {
            for (hood, keep) in [
                (0, true),
                (1, cell / 4 < 1),
                (2, cell % 4 < if cell / 4 == 11 { 2 } else { 3 }),
            ] {
                if keep {
                    nhoods.nhoods_i.extend([cell, cell]);
                    nhoods.nhoods_j.extend([hood, hood]);
                    nhoods.nhoods_x.extend([1.0, 1.0]);
                }
            }
        }

        let sample_ids: Vec<_> = (0..n_cells).map(|c| c / 4).collect();
        let n_coef = 7;
        let design: Vec<_> = (0..n_samples)
            .flat_map(|sample| {
                let mut row = [0.0; 7];
                row[sample / 2] = 1.0; // Donor indicator.
                row[6] = (sample % 2) as f64;
                row
            })
            .collect();
        let tested = Tested::Contrast {
            values: vec![0., 0., 0., 0., 0., 0., 1.],
            n_contrasts: 1,
        };
        let genes: Vec<_> = (0..n_genes).rev().collect();
        let params = MiloDeParams::default();
        let run = |selection: &[usize], test: &Tested| {
            let de_design = DeDesign {
                design: design.clone(),
                n_coef,
                tested: test.clone(),
            };
            de_nhoods(
                &reader,
                &genes,
                &nhoods,
                Some(selection),
                &sample_ids,
                &de_design,
                &params,
            )
        };
        let out = run(&[3, 2, 0, 1], &tested).unwrap();
        assert_eq!(
            out.iter().map(|h| h.nhood).collect::<Vec<_>>(),
            [3, 2, 0, 1]
        );
        assert_eq!(out[0].status, MiloDeStatus::Empty);
        assert_eq!(out[3].status, MiloDeStatus::InsufficientSamples);
        assert_eq!(out[1].samples, (0..11).map(|s| (s, 3)).collect::<Vec<_>>());
        assert_eq!(out[1].status, MiloDeStatus::Tested);
        assert_eq!(out[2].status, MiloDeStatus::Tested);
        assert_eq!(out[2].genes.len(), n_genes - 1);
        assert!(out[2].genes[0].log_fc > 1.0 && out[2].genes[0].fdr < 0.05);
        assert!(out[2].genes[1].log_fc < -1.0 && out[2].genes[1].fdr < 0.05);
        let single = run(&[0], &tested).unwrap();
        assert_eq!(single[0].genes[0].p_value, out[2].genes[0].p_value);
        assert_eq!(single[0].genes[0].p_value, single[0].genes[0].spatial_fdr);
        assert!(run(&[0, 0], &tested).is_err());
        assert!(run(&[0], &Tested::Coef(vec![n_coef])).is_err());
    }
    #[test]
    fn milode_matches_pinned_edger_reference_fixture() {
        use bixverse_sc_data::store::in_memory::{InMemoryCounts, NormLayer};
        use edge_rs::glm::test::Tested;

        // Generated by dev/gen_milode_fixtures.R against miloDE at
        // MarioniLab/miloDE@8e3c91fe961797eaef76f4a395977e8ba11150dd, edgeR 4.10.7,
        // R 4.6.1. Follows de_test_single_neighbourhood(): sample pseudobulks,
        // filterByExpr, TMM, estimateDisp, robust glmQLFit, glmQLFTest and BH.
        // edgeR's default legacy setting is false.
        const SAMPLES: usize = 6;
        const CELLS_PER_SAMPLE: usize = 4;
        const N_CELLS: usize = SAMPLES * CELLS_PER_SAMPLE;
        const N_GENES: usize = 5;
        const NHOOD_COUNTS: [[u32; SAMPLES]; N_GENES] = [
            [12, 11, 13, 30, 31, 29],
            [30, 28, 32, 12, 13, 11],
            [20, 22, 18, 21, 19, 20],
            [9, 20, 11, 20, 8, 17],
            [0, 0, 0, 0, 0, 0],
        ];
        const INNER_COUNTS: [[u32; SAMPLES]; N_GENES] = [
            [8, 7, 9, 20, 20, 19],
            [20, 19, 22, 8, 8, 7],
            [13, 15, 12, 14, 13, 13],
            [6, 13, 8, 13, 5, 11],
            [0, 0, 0, 0, 0, 0],
        ];

        let mut dense = vec![0u32; N_CELLS * N_GENES];
        for sample in 0..SAMPLES {
            for gene in 0..N_GENES {
                let outer = NHOOD_COUNTS[gene][sample];
                let inner = INNER_COUNTS[gene][sample];
                for cell in 0..CELLS_PER_SAMPLE - 1 {
                    dense[(sample * CELLS_PER_SAMPLE + cell) * N_GENES + gene] =
                        inner / 3 + if (cell as u32) < inner % 3 { 1 } else { 0 };
                }
                dense[(sample * CELLS_PER_SAMPLE + CELLS_PER_SAMPLE - 1) * N_GENES + gene] =
                    outer - inner;
            }
        }

        let mut data = Vec::new();
        let mut indices = Vec::new();
        let mut indptr = vec![0u64];
        for row in dense.as_chunks::<N_GENES>().0 {
            for (gene, &count) in row.iter().enumerate() {
                if count > 0 {
                    data.push(count);
                    indices.push(gene as u32);
                }
            }
            indptr.push(data.len() as u64);
        }
        let counts = CompressedSparseData2::<u32, f32>::from_parts(
            data,
            indices,
            indptr,
            None,
            CompressedSparseFormat::Csr,
            (N_CELLS, N_GENES),
        );
        let store = InMemoryCounts::new(
            &counts.data,
            &counts.indices,
            counts
                .indptr
                .iter()
                .map(|&offset| offset as usize)
                .collect(),
            true,
            counts.shape,
            NormLayer::Derived { target_size: 1e4 },
            Some(1e4),
        )
        .unwrap();
        let reader = store.cells();

        let mut nhoods_i = (0..N_CELLS).collect::<Vec<_>>();
        nhoods_i.extend((0..SAMPLES).flat_map(|sample| {
            (0..CELLS_PER_SAMPLE - 1).map(move |cell| sample * CELLS_PER_SAMPLE + cell)
        }));
        let mut nhoods_j = vec![0; N_CELLS];
        nhoods_j.extend(std::iter::repeat_n(1, SAMPLES * (CELLS_PER_SAMPLE - 1)));
        let nhoods = MiloRNhoods {
            index_cells: vec![0, 1],
            nhoods_x: vec![1.0; nhoods_i.len()],
            nhoods_i,
            nhoods_j,
            n_cells: N_CELLS,
            kth_distances: vec![],
            sample_counts: vec![],
            nhood_overlap: vec![],
        };
        let sample_ids = (0..N_CELLS)
            .map(|cell| cell / CELLS_PER_SAMPLE)
            .collect::<Vec<_>>();
        let design = DeDesign {
            design: (0..SAMPLES)
                .flat_map(|sample| [1.0, if sample >= SAMPLES / 2 { 1.0 } else { 0.0 }])
                .collect(),
            n_coef: 2,
            tested: Tested::Coef(vec![1]),
        };
        let result = de_nhoods(
            &reader,
            &(0..N_GENES).collect::<Vec<_>>(),
            &nhoods,
            None,
            &sample_ids,
            &design,
            &MiloDeParams::default(),
        )
        .unwrap();

        let expected: [[[f64; 5]; 4]; 2] = [
            [
                [
                    1.01160654231011,
                    21.1967626719601,
                    0.000293341860206168,
                    0.000586683720412335,
                    0.000293341860206168,
                ],
                [
                    -1.61434786375886,
                    55.7973436074717,
                    1.33428528794298e-06,
                    5.33714115177191e-06,
                    2.89095145720979e-06,
                ],
                [
                    -0.301678595413245,
                    1.76055054426551,
                    0.203181935204825,
                    0.270909246939766,
                    0.226101762117462,
                ],
                [
                    -0.132467310813047,
                    0.0937070403876504,
                    0.763463521071823,
                    0.763463521071823,
                    0.763463521071823,
                ],
            ],
            [
                [
                    1.5675888686517,
                    51.1780729059497,
                    2.29106281851022e-06,
                    9.16425127404087e-06,
                    4.25483094866183e-06,
                ],
                [
                    -1.10961675992052,
                    25.5567991943144,
                    0.000117059208309361,
                    0.000234118416618721,
                    0.000117059208309361,
                ],
                [
                    0.283579787097187,
                    1.58499409198527,
                    0.226101762117462,
                    0.301469016156616,
                    0.226101762117462,
                ],
                [
                    0.384184509533627,
                    0.80894300908171,
                    0.381770062975849,
                    0.381770062975849,
                    0.709001545526576,
                ],
            ],
        ];

        for (hood, expected) in result.iter().zip(expected) {
            assert_eq!(hood.status, MiloDeStatus::Tested);
            assert_eq!(
                hood.genes.iter().map(|gene| gene.gene).collect::<Vec<_>>(),
                [0, 1, 2, 3]
            );
            for (gene, expected) in hood.genes.iter().zip(expected) {
                for (name, actual, expected) in [
                    ("logFC", gene.log_fc, expected[0]),
                    ("F", gene.f_stat, expected[1]),
                    ("PValue", gene.p_value, expected[2]),
                    ("FDR", gene.fdr, expected[3]),
                    ("spatial FDR", gene.spatial_fdr, expected[4]),
                ] {
                    let tolerance = 1e-12 + expected.abs() * 1e-6;
                    assert!(
                        (actual - expected).abs() <= tolerance,
                        "nhood {}, gene {}, {name}: got {actual}, expected {expected}",
                        hood.nhood,
                        gene.gene,
                    );
                }
            }
        }
    }
}
