//! Sparse shared-cell overlap and DA-guided neighbourhood communities.

use super::MiloRNhoods;
use crate::prelude::*;
use crate::sc_analysis::milo::da::check_nhood_coo;
use bixverse_methods::graph::graph_structures::{SparseGraph, edge_pairs_to_sparse_graph};
use bixverse_methods::graph::leiden::louvain_sparse_graph;
use rustc_hash::FxHashMap;

/// Sparse neighbourhood overlap, with nodes in the original neighbourhood order.
#[derive(Debug)]
pub struct MiloNhoodGraph<'a> {
    /// Membership used to build the graph.
    nhoods: &'a MiloRNhoods,
    /// Number of unique cells in each neighbourhood.
    sizes: Vec<usize>,
    /// Symmetric graph weighted by the number of shared cells.
    overlap: SparseGraph<f64>,
}

impl MiloNhoodGraph<'_> {
    /// Returns unique cell counts in neighbourhood order.
    ///
    /// ### Returns
    ///
    /// A borrowed view; no data is copied.
    pub fn sizes(&self) -> &[usize] {
        &self.sizes
    }

    /// Returns shared-cell edges, with no self-loops.
    ///
    /// ### Returns
    ///
    /// A borrowed view; no data is copied.
    pub fn overlap(&self) -> &SparseGraph<f64> {
        &self.overlap
    }
}

/// One DA-guided neighbourhood community.
#[derive(Debug)]
pub struct MiloNhoodGroup {
    /// Original neighbourhood indices, in ascending order.
    pub nhoods: Vec<usize>,
    /// Sorted union of cell indices, including cells shared with other groups.
    pub cells: Vec<usize>,
    /// Sorted cell indices that occur in this group alone.
    pub exclusive_cells: Vec<usize>,
}

/// Neighbourhood communities and the graph used to find them.
#[derive(Debug)]
pub struct MiloNhoodGroups {
    /// Source cell axis length.
    pub(super) n_cells: usize,
    /// Group index per original neighbourhood.
    assignments: Vec<Option<usize>>,
    /// Groups in order of their smallest neighbourhood index.
    groups: Vec<MiloNhoodGroup>,
    /// Unweighted edges retained for clustering.
    connectivity: SparseGraph<f64>,
    /// Original (log2 fold change, spatial FDR) pairs.
    da: Vec<(f64, f64)>,
}

impl MiloNhoodGroups {
    /// Returns the group index of each neighbourhood, or `None` if unassigned.
    ///
    /// ### Returns
    ///
    /// A borrowed view; no data is copied.
    pub fn assignments(&self) -> &[Option<usize>] {
        &self.assignments
    }

    /// Returns neighbourhood and cell membership for each group.
    ///
    /// ### Returns
    ///
    /// A borrowed view; no data is copied.
    pub fn groups(&self) -> &[MiloNhoodGroup] {
        &self.groups
    }

    /// Returns the pruned, unweighted graph on the original neighbourhood axis.
    ///
    /// ### Returns
    ///
    /// A borrowed view; no data is copied.
    pub fn connectivity(&self) -> &SparseGraph<f64> {
        &self.connectivity
    }

    /// Returns (log2 fold change, spatial FDR) in original neighbourhood order.
    ///
    /// ### Returns
    ///
    /// A borrowed view; no data is copied.
    pub fn da(&self) -> &[(f64, f64)] {
        &self.da
    }
}

/// Builds the loop-free shared-cell graph of Milo neighbourhoods.
///
/// ### Params
/// * `nhoods` - Binary membership from [super::make_milor_nhoods]. Repeated COO
///   entries count once, including entries that are out of order.
///
/// ### Returns
/// The sparse off-diagonal part of the membership cross-product, plus cell
/// counts on its diagonal as a separate vector. Work is proportional to the
/// input, row sorting, and the number of co-membership pairs visited.
pub fn build_nhood_graph(nhoods: &MiloRNhoods) -> Result<MiloNhoodGraph<'_>, ScErrors> {
    let n = nhoods.index_cells.len();
    let rows = &nhoods.nhoods_i;
    let cols = &nhoods.nhoods_j;
    check_nhood_coo(rows, cols, n, nhoods.n_cells)?;
    if n.saturating_sub(1) > u32::MAX as usize {
        return Err(CoreErrors::InvalidArgument(
            "too many Milo neighbourhoods for SparseGraph.".into(),
        )
        .into());
    }

    let mut offsets = vec![0usize; nhoods.n_cells + 1];
    for &cell in rows {
        offsets[cell + 1] += 1;
    }
    for cell in 0..nhoods.n_cells {
        offsets[cell + 1] += offsets[cell];
    }
    let mut cursor = offsets.clone();
    let mut memberships = vec![0; rows.len()];
    for (&cell, &hood) in rows.iter().zip(cols) {
        memberships[cursor[cell]] = hood;
        cursor[cell] += 1;
    }
    drop(cursor);

    let mut sizes = vec![0; n];
    let mut pairs = FxHashMap::<(usize, usize), usize>::default();
    for bounds in offsets.windows(2) {
        let row = &mut memberships[bounds[0]..bounds[1]];
        row.sort_unstable();
        let mut unique = 0;
        for i in 0..row.len() {
            if unique == 0 || row[i] != row[unique - 1] {
                row[unique] = row[i];
                unique += 1;
            }
        }
        let row = &row[..unique];
        for (i, &left) in row.iter().enumerate() {
            sizes[left] += 1;
            for &right in &row[i + 1..] {
                *pairs.entry((left, right)).or_default() += 1;
            }
        }
    }

    let mut edges = Vec::with_capacity(2 * pairs.len());
    let mut weights = Vec::with_capacity(pairs.len());
    for ((a, b), shared) in pairs {
        edges.extend([a, b]);
        weights.push(shared as f64);
    }
    let overlap = edge_pairs_to_sparse_graph(&edges, &weights, n);
    Ok(MiloNhoodGraph {
        nhoods,
        sizes,
        overlap,
    })
}

/// Groups significant, concordant neighbourhoods with seeded Louvain.
///
/// A neighbourhood is eligible when it contains cells, has a finite nonzero
/// log fold change and has spatial FDR strictly below the threshold. Eligible
/// isolates become singleton groups. Ineligible neighbourhoods are unassigned
/// and cannot bridge significant neighbourhoods. An edge survives when both
/// endpoints have the same direction and meet the overlap and effect criteria.
///
/// ### Params
/// * `graph` - Shared-cell graph from [build_nhood_graph]
/// * `log_fc`, `spatial_fdr` - DA statistics in original neighbourhood order.
///   Use NaN for neighbourhoods omitted from the DA fit
/// * `da_fdr` - Exclusive spatial FDR cutoff in `[0, 1]`
/// * `min_overlap` - Minimum shared cells, at least one
/// * `max_lfc_delta` - Optional inclusive maximum absolute difference in logFC
/// * `seed` - Louvain seed
///
/// ### Returns
/// Group assignments, original DA statistics, the pruned graph and group
/// memberships. If no neighbourhood qualifies, the result has zero groups.
pub fn group_nhoods(
    graph: &MiloNhoodGraph<'_>,
    log_fc: &[f64],
    spatial_fdr: &[f64],
    da_fdr: f64,
    min_overlap: usize,
    max_lfc_delta: Option<f64>,
    seed: usize,
) -> Result<MiloNhoodGroups, ScErrors> {
    let n = graph.sizes.len();
    if log_fc.len() != n || spatial_fdr.len() != n {
        return Err(CoreErrors::InvalidArgument(format!(
            "Milo grouping needs {n} log fold changes and spatial FDR values in neighbourhood order."
        )).into());
    }
    if !(0.0..=1.0).contains(&da_fdr)
        || min_overlap == 0
        || max_lfc_delta.is_some_and(|d| !d.is_finite() || d < 0.0)
    {
        return Err(CoreErrors::InvalidArgument("invalid Milo grouping threshold.".into()).into());
    }
    let eligible: Vec<bool> = (0..n)
        .map(|i| {
            graph.sizes[i] > 0
                && log_fc[i].is_finite()
                && log_fc[i] != 0.0
                && (0.0..da_fdr).contains(&spatial_fdr[i])
        })
        .collect();
    let mut edges = Vec::new();
    for (a, &keep) in eligible.iter().enumerate() {
        if !keep {
            continue;
        }
        let (neighbours, shared) = graph.overlap.get_neighbours_raw(a);
        for (&b, &shared) in neighbours.iter().zip(shared) {
            let b = b as usize;
            if a < b
                && eligible[b]
                && shared >= min_overlap as f64
                && log_fc[a].is_sign_positive() == log_fc[b].is_sign_positive()
                && max_lfc_delta.is_none_or(|d| (log_fc[a] - log_fc[b]).abs() <= d)
            {
                edges.extend([a, b]);
            }
        }
    }

    let weights = vec![1.0; edges.len() / 2];
    let connectivity = edge_pairs_to_sparse_graph(&edges, &weights, n);
    let labels = if edges.is_empty() {
        (0..n).collect()
    } else {
        louvain_sparse_graph(&connectivity, 1.0, 100, true, seed)?
    };

    let mut ids = FxHashMap::default();
    let mut groups = Vec::new();
    let mut assignments = vec![None; n];
    for (hood, (&keep, &label)) in eligible.iter().zip(&labels).enumerate() {
        if keep {
            let id = *ids.entry(label).or_insert_with(|| {
                let id = groups.len();
                groups.push(MiloNhoodGroup {
                    nhoods: Vec::new(),
                    cells: Vec::new(),
                    exclusive_cells: Vec::new(),
                });
                id
            });
            assignments[hood] = Some(id);
            groups[id].nhoods.push(hood);
        }
    }

    let nhoods = graph.nhoods;
    for (&cell, &hood) in nhoods.nhoods_i.iter().zip(&nhoods.nhoods_j) {
        if let Some(id) = assignments[hood] {
            groups[id].cells.push(cell);
        }
    }
    let mut group_count = vec![0u8; nhoods.n_cells];
    for group in &mut groups {
        group.cells.sort_unstable();
        group.cells.dedup();
        for &cell in &group.cells {
            group_count[cell] = group_count[cell].saturating_add(1);
        }
    }
    for group in &mut groups {
        group.exclusive_cells.extend(
            group
                .cells
                .iter()
                .copied()
                .filter(|&cell| group_count[cell] == 1),
        );
    }

    Ok(MiloNhoodGroups {
        n_cells: nhoods.n_cells,
        assignments,
        groups,
        connectivity,
        da: log_fc
            .iter()
            .copied()
            .zip(spatial_fdr.iter().copied())
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::super::{MiloRParams, make_milor_nhoods};
    use super::*;
    use crate::sc_processing::knn::generate_knn_exhaustive;

    /// Membership with overlap, an out-of-order duplicate, an isolate and an empty column.
    fn fixture() -> MiloRNhoods {
        let nhoods_i = vec![0, 1, 2, 1, 2, 3, 2, 4, 5, 3, 6, 7, 1];
        let nhoods_j = vec![0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 0];
        MiloRNhoods {
            index_cells: vec![0, 1, 4, 6, 7, 8],
            nhoods_x: vec![1.0; nhoods_i.len()],
            nhoods_i,
            nhoods_j,
            n_cells: 9,
            kth_distances: vec![],
            sample_counts: vec![],
            nhood_overlap: vec![],
        }
    }

    /// Checks that overlap weights agree with DA under both kNN distance metrics.
    #[test]
    fn overlap_from_cosine_and_euclidean_knn() {
        let embedding = faer::mat![
            [1.0f32, 0.1],
            [1.0, 0.2],
            [1.0, 0.3],
            [0.1, 1.0],
            [0.2, 1.0],
            [0.3, 1.0],
        ];
        let mut params = MiloRParams {
            prop: 1.0,
            k_refine: 2,
            refinement_strategy: "approximate".into(),
            ..Default::default()
        };
        for metric in ["euclidean", "cosine"] {
            let knn = generate_knn_exhaustive(embedding.as_ref(), metric, 2, false).unwrap();
            params.knn_params.ann_dist = metric.into();
            let nhoods = make_milor_nhoods(
                embedding.as_ref(),
                &knn,
                &[0, 1, 2, 0, 1, 2],
                3,
                &params,
                42,
                0,
            )
            .unwrap();
            let graph = build_nhood_graph(&nhoods).unwrap();
            assert!(!graph.sizes().is_empty());
            for (hood, &expected) in nhoods.nhood_overlap.iter().enumerate() {
                let (_, weights) = graph.overlap().get_neighbours_raw(hood);
                assert_eq!(weights.iter().sum::<f64>(), expected);
            }
        }
    }

    #[test]
    fn shared_cells_and_da_grouping() {
        let nhoods = fixture();
        let graph = build_nhood_graph(&nhoods).unwrap();
        assert_eq!(
            graph.overlap().get_neighbours(0),
            (vec![1, 2], &[2., 1.][..])
        );
        assert_eq!(graph.sizes(), &[3, 3, 3, 2, 1, 0]);

        let lfc = [1., 1.25, -2., 1., 2., 1.];
        let fdr = [0.01, 0.01, 0.01, 0.1, 0.01, 0.01];
        let groups = group_nhoods(&graph, &lfc, &fdr, 0.1, 1, Some(0.25), 42).unwrap();
        assert_eq!(
            groups.assignments(),
            &[Some(0), Some(0), Some(1), None, Some(2), None]
        );
        assert_eq!(
            groups.connectivity().get_neighbours(0),
            (vec![1], &[1.][..])
        );
        assert_eq!(groups.groups()[0].nhoods, [0, 1]);
        assert_eq!(groups.groups()[0].cells, [0, 1, 2, 3]);
        assert_eq!(groups.groups()[0].exclusive_cells, [0, 1, 3]);
        assert_eq!(groups.groups()[1].exclusive_cells, [4, 5]);
        assert_eq!(groups.da()[2], (-2., 0.01));

        let no_delta = group_nhoods(&graph, &lfc, &fdr, 0.1, 1, None, 42).unwrap();
        assert_eq!(no_delta.assignments(), groups.assignments());
        assert_eq!(no_delta.connectivity().get_edge_number(), 1);

        let pruned = group_nhoods(&graph, &lfc, &fdr, 0.1, 3, None, 42).unwrap();
        assert_ne!(pruned.assignments()[0], pruned.assignments()[1]);
        let pruned = group_nhoods(&graph, &lfc, &fdr, 0.1, 1, Some(0.24), 42).unwrap();
        assert_ne!(pruned.assignments()[0], pruned.assignments()[1]);
        assert!(
            group_nhoods(&graph, &lfc, &[f64::NAN; 6], 0.1, 1, None, 42)
                .unwrap()
                .groups()
                .is_empty()
        );
    }
}
