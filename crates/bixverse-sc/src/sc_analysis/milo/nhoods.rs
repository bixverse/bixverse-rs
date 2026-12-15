//! Membership on a symmetrised kNN graph and optional greedy set cover.

use super::{MiloRNhoods, count_nhood_cells, nhood_overlap};
use crate::prelude::*;
use crate::sc_analysis::milo::da::check_nhood_coo;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Maximum graph distance from the anchor on the undirected union of kNN edges.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NhoodOrder {
    /// The anchor and its immediate neighbours, as in conventional Milo.
    #[default]
    First,
    /// The anchor and all cells reachable in at most two edges, as in MiloDE.
    Second,
}

/// Builds Milo membership from caller-supplied anchors and a kNN graph.
///
/// Either direction of a kNN edge makes the two cells neighbours. Each cell
/// appears once per neighbourhood. Isolated anchors remain singleton
/// neighbourhoods. To select a CPU ANN backend, pass the adjacency from
/// [`generate_knn_with_dist`](crate::sc_processing::knn::generate_knn_with_dist).
/// Precomputed graphs from other backends have the same adjacency contract.
///
/// ### Params
/// * `knn_indices` - One adjacency list per cell; indices are zero-based
/// * `index_cells` - Anchor cells, in the desired neighbourhood-column order
/// * `sample_ids` - Biological sample index per cell in the same order as the graph
/// * `n_samples` - Number of samples, including any without cells
/// * `order` - Maximum graph distance from each anchor
///
/// ### Returns
/// [`MiloRNhoods`] with sample counts and overlap totals for DA. Its
/// `kth_distances` field is empty because this constructor consumes adjacency
/// only. Use its overlap totals as DA weights when distances are unavailable.
///
/// ### References
/// [MarioniLab MiloDE](https://github.com/MarioniLab/miloDE/blob/main/R/assign_neighbourhoods.R)
pub fn build_milo_nhoods(
    knn_indices: &[Vec<usize>],
    index_cells: &[usize],
    sample_ids: &[usize],
    n_samples: usize,
    order: NhoodOrder,
) -> Result<MiloRNhoods, ScErrors> {
    let n_cells = knn_indices.len();
    let n_nhoods = index_cells.len();
    if sample_ids.len() != n_cells {
        return Err(CoreErrors::InvalidArgument(
            "Milo needs one sample label per graph vertex.".into(),
        )
        .into());
    }
    if let Some(&bad) = index_cells
        .iter()
        .chain(knn_indices.iter().flatten())
        .find(|&&cell| cell >= n_cells)
    {
        return Err(CoreErrors::InvalidArgument(format!(
            "Milo graph or anchor cell {bad} is outside 0..{n_cells}."
        ))
        .into());
    }
    if n_nhoods.checked_mul(n_samples).is_none() {
        return Err(CoreErrors::InvalidArgument(
            "Milo neighbourhood-by-sample dimensions overflow.".into(),
        )
        .into());
    }

    let (nhoods_i, nhoods_j, nhoods_x) = build_membership(knn_indices, index_cells, order);
    let sample_counts = count_nhood_cells(&nhoods_i, &nhoods_j, sample_ids, n_nhoods, n_samples)?;
    let nhood_overlap = nhood_overlap(&nhoods_i, &nhoods_j, n_nhoods, n_cells)?;
    Ok(MiloRNhoods {
        index_cells: index_cells.to_vec(),
        nhoods_i,
        nhoods_j,
        nhoods_x,
        n_cells,
        kth_distances: Vec::new(),
        sample_counts,
        nhood_overlap,
    })
}

/// Emits unique neighbourhood-contiguous COO entries after graph validation.
///
/// ### Params
///
/// * `knn_indices` - Validated adjacency list for each cell
/// * `index_cells` - Anchor cells in neighbourhood order
/// * `order` - Expansion order on the symmetrised graph
///
/// ### Returns
///
/// COO cell indices, neighbourhood indices and unit membership values.
pub(super) fn build_membership(
    knn_indices: &[Vec<usize>],
    index_cells: &[usize],
    order: NhoodOrder,
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let mut incoming = vec![Vec::new(); knn_indices.len()];
    for (cell, neighbours) in knn_indices.iter().enumerate() {
        for &neighbour in neighbours {
            incoming[neighbour].push(cell);
        }
    }

    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut seen = vec![usize::MAX; knn_indices.len()];
    for (hood, &anchor) in index_cells.iter().enumerate() {
        let start = rows.len();
        for &cell in std::iter::once(&anchor)
            .chain(&knn_indices[anchor])
            .chain(&incoming[anchor])
        {
            if seen[cell] != hood {
                rows.push(cell);
                seen[cell] = hood;
            }
        }
        if order == NhoodOrder::Second {
            // Visit only first-order members even as the output grows.
            let first_order = start..rows.len();
            for position in first_order {
                let member = rows[position];
                for &cell in knn_indices[member].iter().chain(&incoming[member]) {
                    if seen[cell] != hood {
                        rows.push(cell);
                        seen[cell] = hood;
                    }
                }
            }
        }
        cols.extend(std::iter::repeat_n(hood, rows.len() - start));
    }
    let values = vec![1.0; rows.len()];
    (rows, cols, values)
}

/// Selects a deterministic greedy cover of all cells in the memberships.
///
/// Each round selects the neighbourhood covering the most still-uncovered
/// cells. Ties go to the lowest original column index. RcppGreedySetCover
/// uses the same gain criterion with different tie handling, so tied inputs
/// may select a different cover. Filtering changes the spatial resolution.
///
/// ### Params
/// * `nhoods` - Binary Milo membership; each distinct cell-column pair counts once
///
/// ### Returns
/// Selected original column indices in ascending order. The source membership
/// and its anchor IDs are kept intact. Use these indices to select MiloDE fits.
pub fn filter_redundant_nhoods(nhoods: &MiloRNhoods) -> Result<Vec<usize>, ScErrors> {
    let n = nhoods.index_cells.len();
    check_nhood_coo(&nhoods.nhoods_i, &nhoods.nhoods_j, n, nhoods.n_cells)?;
    let mut members = vec![Vec::new(); n];
    for (&cell, &hood) in nhoods.nhoods_i.iter().zip(&nhoods.nhoods_j) {
        members[hood].push(cell);
    }
    for cells in &mut members {
        cells.sort_unstable();
        cells.dedup();
    }

    let mut queue: BinaryHeap<_> = members
        .iter()
        .enumerate()
        .map(|(hood, cells)| (cells.len(), Reverse(hood)))
        .collect();
    let mut covered = vec![false; nhoods.n_cells];
    let mut kept = Vec::new();
    // Cached gains can only shrink. A top item with a current gain is maximal.
    while let Some((bound, Reverse(hood))) = queue.pop() {
        if bound == 0 {
            break;
        }
        let cells = &members[hood];
        let gain = cells.iter().filter(|&&c| !covered[c]).count();
        if gain == bound {
            kept.push(hood);
            for &cell in cells {
                covered[cell] = true;
            }
        } else if gain > 0 {
            queue.push((gain, Reverse(hood)));
        }
    }
    kept.sort_unstable();
    Ok(kept)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sc_analysis::milo_r::build_nhood_matrix;
    use crate::sc_processing::knn::{KnnParams, generate_knn_with_dist};

    #[test]
    fn expands_symmetric_paths_and_keeps_anchor_ids() {
        let knn = vec![vec![1, 2, 1], vec![3], vec![3, 4], vec![], vec![], vec![]];
        let anchors = [5, 0, 3];
        let samples = [0, 0, 1, 1, 1, 0];
        let first = build_milo_nhoods(&knn, &anchors, &samples, 2, NhoodOrder::First).unwrap();
        assert_eq!(first.index_cells, anchors);
        assert_eq!(first.nhoods_i, build_nhood_matrix(&knn, &anchors).0);
        let second = build_milo_nhoods(&knn, &anchors, &samples, 2, NhoodOrder::Second).unwrap();
        assert_eq!(second.nhoods_i, [5, 0, 1, 2, 3, 4, 3, 1, 2, 0, 4]);
        assert_eq!(second.sample_counts, [1., 0., 2., 3., 2., 3.]);
        assert!(build_milo_nhoods(&knn, &[6], &samples, 2, NhoodOrder::Second).is_err());
    }

    #[test]
    fn redundancy_filter_uses_uncovered_gain_and_keeps_original_ids() {
        let memberships = [
            (0, 0),
            (1, 1),
            (0, 1),
            (0, 2),
            (1, 0),
            (1, 2),
            (2, 0),
            (2, 2),
            (3, 3),
            (2, 3),
            (3, 4),
            (4, 4),
            (5, 5),
            (0, 0),
        ];
        let (nhoods_j, nhoods_i) = memberships.into_iter().unzip();
        let nhoods = MiloRNhoods {
            index_cells: (0..6).collect(),
            nhoods_i,
            nhoods_j,
            nhoods_x: vec![1.; memberships.len()],
            n_cells: 6,
            kth_distances: vec![],
            nhood_overlap: vec![],
            sample_counts: vec![],
        };
        let kept = filter_redundant_nhoods(&nhoods).unwrap();
        assert_eq!(kept, [0, 3, 5]);
        assert!((0..6).all(|cell| {
            memberships
                .iter()
                .any(|&(hood, member)| member == cell && kept.contains(&hood))
        }));
    }

    #[test]
    fn accepts_pipnn_euclidean_and_ivf_cosine_graphs() {
        let embedding = faer::Mat::from_fn(160, 12, |i, j| {
            ((i * 13 + j * 7) as f32 * 0.051).sin() + (j as f32 * 0.01)
        });
        for (knn_method, ann_dist) in [("pipnn", "euclidean"), ("ivf", "cosine")] {
            let params = KnnParams {
                knn_method: knn_method.into(),
                ann_dist: ann_dist.into(),
                k: 8,
                ..Default::default()
            };
            let (knn, _) =
                generate_knn_with_dist(embedding.as_ref(), &params, false, false, 42, false)
                    .unwrap();
            let nhoods =
                build_milo_nhoods(&knn, &[0, 31], &[0; 160], 1, NhoodOrder::Second).unwrap();
            for (hood, &anchor) in nhoods.index_cells.iter().enumerate() {
                let cells: std::collections::BTreeSet<_> = nhoods
                    .nhoods_i
                    .iter()
                    .zip(&nhoods.nhoods_j)
                    .filter_map(|(&cell, &id)| (id == hood).then_some(cell))
                    .collect();
                assert!(cells.contains(&anchor));
                assert!(knn[anchor].iter().all(|cell| cells.contains(cell)));
                assert_eq!(nhoods.sample_counts[hood], cells.len() as f64);
            }
        }
    }
}
