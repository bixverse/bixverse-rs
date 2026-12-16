//! Differential abundance per neighbourhood: sample counting and spatial FDR.

use crate::prelude::*;

/// Counts the cells of each sample in each neighbourhood.
///
/// The `t(nhoods) %*% onehot(sample)` contraction, and Milo's `countCells`.
///
/// A cell listed twice in the same neighbourhood is counted once. The dedup
/// relies on [`build_nhood_matrix`](super::build_nhood_matrix) emitting each neighbourhood's entries
/// contiguously, which it does; a COO interleaved across neighbourhoods would
/// double count.
///
/// ### Params
///
/// * `rows` - Cell index per non-zero, from [`build_nhood_matrix`](super::build_nhood_matrix)
/// * `cols` - Neighbourhood index per non-zero, matching `rows`
/// * `sample_ids` - Sample label per cell, values in `0..n_samples`
/// * `n_nhoods` - Number of neighbourhoods
/// * `n_samples` - Number of samples
///
/// ### Returns
///
/// The counts, row-major `n_nhoods * n_samples`, or
/// [`CoreErrors::InvalidArgument`] if an index is out of range or the two
/// COO vectors disagree in length.
pub fn count_nhood_cells(
    rows: &[usize],
    cols: &[usize],
    sample_ids: &[usize],
    n_nhoods: usize,
    n_samples: usize,
) -> Result<Vec<f64>, ScErrors> {
    let n_cells = sample_ids.len();
    check_nhood_coo(rows, cols, n_nhoods, n_cells)?;
    if let Some(&bad) = sample_ids.iter().find(|&&s| s >= n_samples) {
        return Err(CoreErrors::InvalidArgument(format!(
            "sample label {bad} is outside 0..{n_samples}."
        ))
        .into());
    }

    let mut out = vec![0.0_f64; n_nhoods * n_samples];
    let mut seen = vec![usize::MAX; n_cells];

    for (&cell, &nhood) in rows.iter().zip(cols.iter()) {
        if seen[cell] == nhood {
            continue;
        }
        seen[cell] = nhood;
        out[nhood * n_samples + sample_ids[cell]] += 1.0;
    }

    Ok(out)
}

/// Checks a neighbourhood COO against the shape it claims.
///
/// ### Params
///
/// * `rows` - Cell index per non-zero
/// * `cols` - Neighbourhood index per non-zero
/// * `n_nhoods` - Number of neighbourhoods
/// * `n_cells` - Number of cells
///
/// ### Returns
///
/// `Ok(())`, or [`CoreErrors::InvalidArgument`] naming the first problem.
pub(super) fn check_nhood_coo(
    rows: &[usize],
    cols: &[usize],
    n_nhoods: usize,
    n_cells: usize,
) -> Result<(), ScErrors> {
    if rows.len() != cols.len() {
        return Err(CoreErrors::InvalidArgument(format!(
            "the neighbourhood COO has {} rows but {} columns.",
            rows.len(),
            cols.len()
        ))
        .into());
    }
    if let Some(&bad) = rows.iter().find(|&&c| c >= n_cells) {
        return Err(CoreErrors::InvalidArgument(format!(
            "cell index {bad} is outside 0..{n_cells}."
        ))
        .into());
    }
    if let Some(&bad) = cols.iter().find(|&&n| n >= n_nhoods) {
        return Err(CoreErrors::InvalidArgument(format!(
            "neighbourhood index {bad} is outside 0..{n_nhoods}."
        ))
        .into());
    }
    Ok(())
}

/// How many cells each neighbourhood shares with all the others.
///
/// Milo's `graph-overlap` weighting: the row sums of `t(nhoods) %*% nhoods`
/// with the diagonal zeroed, so a neighbourhood's own size does not count.
///
/// Never forms that product. Membership is binary, so
/// `sum_j!=i (N^T N)[i, j]` collapses to `sum_c in i (degree(c) - 1)`, where
/// `degree(c)` counts the neighbourhoods holding cell `c`. Two passes over the
/// non-zeros instead of the `O(n_nhoods^2)` intersection, which matters:
/// Milo samples thousands of neighbourhoods.
///
/// A cell listed twice in the same neighbourhood counts once, on the same
/// contiguity assumption [`count_nhood_cells`] makes.
///
/// ### Params
///
/// * `rows` - Cell index per non-zero, from [`build_nhood_matrix`](super::build_nhood_matrix)
/// * `cols` - Neighbourhood index per non-zero, matching `rows`
/// * `n_nhoods` - Number of neighbourhoods
/// * `n_cells` - Number of cells in the graph
///
/// ### Returns
///
/// One overlap total per neighbourhood, or
/// [`CoreErrors::InvalidArgument`] if an index is out of range or the two
/// COO vectors disagree in length.
pub fn nhood_overlap(
    rows: &[usize],
    cols: &[usize],
    n_nhoods: usize,
    n_cells: usize,
) -> Result<Vec<f64>, ScErrors> {
    check_nhood_coo(rows, cols, n_nhoods, n_cells)?;

    let mut degree = vec![0.0_f64; n_cells];
    let mut seen = vec![usize::MAX; n_cells];
    for (&cell, &nhood) in rows.iter().zip(cols.iter()) {
        if seen[cell] == nhood {
            continue;
        }
        seen[cell] = nhood;
        degree[cell] += 1.0;
    }

    let mut out = vec![0.0_f64; n_nhoods];
    seen.iter_mut().for_each(|v| *v = usize::MAX);
    for (&cell, &nhood) in rows.iter().zip(cols.iter()) {
        if seen[cell] == nhood {
            continue;
        }
        seen[cell] = nhood;
        out[nhood] += degree[cell] - 1.0;
    }

    Ok(out)
}

/// Weighted Benjamini-Hochberg over overlapping neighbourhoods.
///
/// Milo's spatial FDR. Neighbourhoods overlap, so the tests are not
/// independent and a plain BH is anti-conservative. Each p-value is weighted by
/// the reciprocal of its connectivity, either the distance to the k-th
/// neighbour or the number of cells shared with other neighbourhoods, and the
/// step-up runs on those weights.
///
/// Non-finite p-values are carried through untouched and take no part in the
/// adjustment, as the upstream does with `NA`.
///
/// ### Params
///
/// * `p_values` - One raw p-value per tested neighbourhood
/// * `connectivity` - Matching connectivity per neighbourhood, either the k-th
///   neighbour distances from [`compute_kth_distances_from_matrix`](super::compute_kth_distances_from_matrix) or the
///   overlaps from [`nhood_overlap`]. A zero connectivity gets a weight of one,
///   as in the upstream
///
/// ### Returns
///
/// The adjusted p-values, in the input order, or
/// [`CoreErrors::InvalidArgument`] if the two disagree in length.
///
/// ### References
///
/// Dann et al., Nature Biotechnology 40, 245, 2022
pub fn spatial_fdr(p_values: &[f64], connectivity: &[f64]) -> Result<Vec<f64>, ScErrors> {
    if p_values.len() != connectivity.len() {
        return Err(CoreErrors::InvalidArgument(format!(
            "{} p-values against {} connectivity values.",
            p_values.len(),
            connectivity.len()
        ))
        .into());
    }

    let usable: Vec<usize> = (0..p_values.len())
        .filter(|&i| p_values[i].is_finite())
        .collect();
    let mut out = vec![f64::NAN; p_values.len()];
    if usable.is_empty() {
        return Ok(out);
    }

    let mut order = usable.clone();
    order.sort_by(|&a, &b| p_values[a].total_cmp(&p_values[b]));

    let weights: Vec<f64> = order
        .iter()
        .map(|&i| {
            let w = 1.0 / connectivity[i];
            if w.is_finite() { w } else { 1.0 }
        })
        .collect();
    let total: f64 = weights.iter().sum();

    // Step-up on the weighted cumulative sum, then the running minimum from the
    // largest p-value down, which is what keeps the adjustment monotone.
    let mut running = 0.0;
    let mut adjusted: Vec<f64> = Vec::with_capacity(order.len());
    for (rank, &i) in order.iter().enumerate() {
        running += weights[rank];
        adjusted.push(total * p_values[i] / running);
    }
    let mut floor = f64::INFINITY;
    for rank in (0..adjusted.len()).rev() {
        floor = floor.min(adjusted[rank]);
        adjusted[rank] = floor.min(1.0);
    }

    for (rank, &i) in order.iter().enumerate() {
        out[i] = adjusted[rank];
    }

    Ok(out)
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    /// Three neighbourhoods over five cells, the first two overlapping.
    ///
    /// ### Returns
    ///
    /// COO rows and columns in neighbourhood-contiguous order.
    fn nhood_coo() -> (Vec<usize>, Vec<usize>) {
        let rows = vec![0, 1, 2, 1, 2, 3, 4];
        let cols = vec![0, 0, 0, 1, 1, 1, 2];
        (rows, cols)
    }

    #[test]
    fn test_count_nhood_cells_contracts_membership_against_samples() {
        let (rows, cols) = nhood_coo();
        let sample_ids = vec![0, 0, 1, 1, 0];

        let got = count_nhood_cells(&rows, &cols, &sample_ids, 3, 2).expect("counting failed");

        assert_eq!(got, vec![2.0, 1.0, 1.0, 2.0, 1.0, 0.0]);
    }

    #[test]
    fn test_count_nhood_cells_counts_a_repeated_cell_once() {
        let (mut rows, mut cols) = nhood_coo();
        // A kNN list that includes the index cell would look like this.
        rows.insert(1, 0);
        cols.insert(1, 0);
        let sample_ids = vec![0, 0, 1, 1, 0];

        let got = count_nhood_cells(&rows, &cols, &sample_ids, 3, 2).expect("counting failed");

        assert_eq!(got, vec![2.0, 1.0, 1.0, 2.0, 1.0, 0.0]);
    }

    #[test]
    fn test_count_nhood_cells_rejects_bad_indices() {
        let (rows, cols) = nhood_coo();
        let sample_ids = vec![0, 0, 1, 1, 0];

        assert!(count_nhood_cells(&rows, &cols[..3], &sample_ids, 3, 2).is_err());
        assert!(count_nhood_cells(&rows, &cols, &sample_ids, 2, 2).is_err());
        assert!(count_nhood_cells(&rows, &cols, &[0, 0, 1, 1, 9], 3, 2).is_err());
    }

    #[test]
    fn test_nhood_overlap_excludes_the_diagonal() {
        let (rows, cols) = nhood_coo();

        // Neighbourhoods 0 and 1 share cells 1 and 2; 2 is disjoint from both.
        let got = nhood_overlap(&rows, &cols, 3, 5).expect("overlap failed");
        assert_eq!(got, vec![2.0, 2.0, 0.0]);
    }

    #[test]
    fn test_spatial_fdr_matches_the_r_implementation() {
        let p_values = [
            0.914806,
            0.937075,
            0.286140,
            0.830448,
            0.641746,
            0.519096,
            f64::NAN,
            0.134667,
            0.656992,
            0.705065,
            0.457742,
            0.719112,
        ];
        let connectivity = [
            3.771353, 1.394001, 0.000000, 3.790051, 3.923792, 0.911206, 2.162490, 2.461165,
            3.664110, 0.985486, 3.961121, 3.813339,
        ];
        let want = [
            0.937075000000,
            0.937075000000,
            0.915622825897,
            0.937075000000,
            0.915622825897,
            0.915622825897,
            f64::NAN,
            0.915622825897,
            0.915622825897,
            0.915622825897,
            0.915622825897,
            0.915622825897,
        ];

        let got = spatial_fdr(&p_values, &connectivity).expect("spatial_fdr failed");

        for (g, w) in got.iter().zip(want.iter()) {
            if w.is_nan() {
                assert!(g.is_nan(), "a missing p-value must stay missing");
            } else {
                assert_relative_eq!(*g, *w, max_relative = 1e-10);
            }
        }
    }

    /// The closed form has to agree with the product it replaces.
    #[test]
    fn test_nhood_overlap_matches_the_crossproduct() {
        let (rows, cols) = nhood_coo();
        let n_nhoods = 3;
        let n_cells = 5;

        // `t(N) %*% N` with the diagonal zeroed, row summed. The definition,
        // written out.
        let mut membership = vec![false; n_nhoods * n_cells];
        for (&cell, &nhood) in rows.iter().zip(cols.iter()) {
            membership[nhood * n_cells + cell] = true;
        }
        let want: Vec<f64> = (0..n_nhoods)
            .map(|i| {
                (0..n_nhoods)
                    .filter(|&j| j != i)
                    .map(|j| {
                        (0..n_cells)
                            .filter(|&c| membership[i * n_cells + c] && membership[j * n_cells + c])
                            .count() as f64
                    })
                    .sum()
            })
            .collect();

        let got = nhood_overlap(&rows, &cols, n_nhoods, n_cells).expect("overlap failed");
        assert_eq!(got, want);
    }

    #[test]
    fn test_nhood_overlap_counts_a_repeated_cell_once() {
        let (mut rows, mut cols) = nhood_coo();
        rows.insert(1, 0);
        cols.insert(1, 0);

        let got = nhood_overlap(&rows, &cols, 3, 5).expect("overlap failed");
        assert_eq!(got, vec![2.0, 2.0, 0.0]);
    }

    /// Ties, which R breaks by position, and a run that the monotone pass has
    /// to flatten.
    #[test]
    fn test_spatial_fdr_handles_ties_the_way_r_does() {
        let p_values = [0.01, 0.01, 0.5, 0.5, 0.9];
        let connectivity = [1.0, 2.0, 0.5, 4.0, 1.5];
        let want = [
            0.029444444444,
            0.029444444444,
            0.588888888889,
            0.588888888889,
            0.900000000000,
        ];

        let got = spatial_fdr(&p_values, &connectivity).expect("spatial_fdr failed");

        for (g, w) in got.iter().zip(want.iter()) {
            assert_relative_eq!(*g, *w, max_relative = 1e-10);
        }
    }
    #[test]
    fn test_spatial_fdr_rejects_mismatched_lengths() {
        assert!(spatial_fdr(&[0.1, 0.2], &[1.0]).is_err());
    }
}
