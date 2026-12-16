//! Milo neighbourhoods, differential abundance, grouping and differential expression.
//!
//! Build membership, count cells per sample with [`count_nhood_cells`], fit
//! differential abundance with [`run_edger_ql`](bixverse_methods::methods::dge_bulk::run_edger_ql)
//! (`filter: false`), then correct with [`spatial_fdr`]. Use [`group_nhoods`]
//! for DA-guided communities or [`de_nhoods`] for donor-level MiloDE.
//! See the `milo_de_mouse_embryo` example for the complete workflow.

use ann_search_rs::cpu::{
    annoy::AnnoyIndex, exhaustive::ExhaustiveIndex, hnsw::HnswIndex, nndescent::NNDescent,
};
use ann_search_rs::utils::dist::{Dist, parse_ann_dist};
use faer::MatRef;
use rand::prelude::*;
use rand::rngs::StdRng;
use rayon::prelude::*;
use serde::{Deserialize, Deserializer, de::Error as _};

use crate::prelude::*;
use bixverse_core::core::math::vector_helpers::median;

mod nhoods;
pub use nhoods::{NhoodOrder, build_milo_nhoods, filter_redundant_nhoods};

mod da;
pub use da::{count_nhood_cells, nhood_overlap, spatial_fdr};

mod grouping;
pub use grouping::{
    MiloNhoodGraph, MiloNhoodGroup, MiloNhoodGroups, build_nhood_graph, group_nhoods,
};

mod de;
pub use de::{DeDesign, MiloDeGene, MiloDeNhood, MiloDeParams, MiloDeStatus, de_nhoods};

mod group_dge;
pub use group_dge::{MiloGroupDgeRes, nhood_group_dge, nhood_group_markers};

/////////////
// Helpers //
/////////////

/// Deserialise a refinement strategy name, checked through
/// [parse_refinement_strategy]
///
/// ### Params
///
/// * `d` - The deserialiser, holding a string
///
/// ### Returns
///
/// The name as given, or an error naming the unrecognised value.
pub fn de_refinement_strategy<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    let s = String::deserialize(d)?;
    match parse_refinement_strategy(&s) {
        Some(_) => Ok(s),
        None => Err(D::Error::custom(format!(
            "refinement_strategy must be one of 'approximate', 'bruteforce' or 'index', \
             got '{s}'"
        ))),
    }
}

/// Deserialise a kNN index type name, checked through [parse_index_type]
///
/// ### Params
///
/// * `d` - The deserialiser, holding a string
///
/// ### Returns
///
/// The name as given, or an error naming the unrecognised value.
pub fn de_index_type<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    let s = String::deserialize(d)?;
    match parse_index_type(&s) {
        Some(_) => Ok(s),
        None => Err(D::Error::custom(format!(
            "index_type must be one of 'exhaustive', 'annoy', 'hnsw' or 'nndescent', \
             got '{s}'"
        ))),
    }
}

/// Structure for MiloR algorithm parameters
///
/// Deserialises from the flat R `params_sc_miloR()` list, the kNN keys
/// included; missing keys take the R constructor's defaults.
///
/// ### Fields
///
/// **MiloR params**
///
/// * `prop` - Proportion of cells to sample as neighbourhood indices
/// * `k_refine` - Number of neighbours to use for refinement
/// * `refinement_strategy` - Strategy for refining sampled indices
///   (`"approximate"`, `"bruteforce"`, or `"index"`)
/// * `index_type` - Type of kNN index to use (`"exhaustive"`, `"annoy"`,
///   `"hnsw"` or `"nndescent"`)
/// * `knn_params` - The knnParams via the `KnnParams` structure.
#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct MiloRParams {
    /// Proportion of cells to sample as neighbourhood indices
    pub prop: f64,
    /// Number of neighbours to use for refinement
    pub k_refine: usize,
    /// Strategy for refining sampled indices (`"approximate"`, `"bruteforce"`,
    /// or `"index"`)
    #[serde(deserialize_with = "de_refinement_strategy")]
    pub refinement_strategy: String,
    /// Type of kNN index to use (`"exhaustive"`, `"annoy"`, `"hnsw"` or
    /// `"nndescent"`)
    #[serde(deserialize_with = "de_index_type")]
    pub index_type: String,
    /// [KnnParams] for the various approximate nearest neighbour searches
    /// in ann-search-rs. `self.knn_params.knn_method` is ignored in favour of
    /// `self.index_type`.
    #[serde(flatten)]
    pub knn_params: KnnParams,
}

impl Default for MiloRParams {
    /// The R `params_sc_miloR()` defaults.
    ///
    /// ### Returns
    ///
    /// The defaults.
    fn default() -> Self {
        Self {
            prop: 0.2,
            k_refine: 20,
            refinement_strategy: "index".to_string(),
            index_type: "nndescent".to_string(),
            knn_params: KnnParams::default(),
        }
    }
}

/// The neighbourhoods of a [make_milor_nhoods] run
///
/// The membership matrix is a COO over cells x neighbourhoods; each
/// neighbourhood's entries are contiguous.
#[derive(Clone, Debug)]
pub struct MiloRNhoods {
    /// The anchor cell in each neighbourhood column. Sampled anchors are ascending.
    pub index_cells: Vec<usize>,
    /// Cell per non-zero of the membership matrix, the index cell included
    pub nhoods_i: Vec<usize>,
    /// Neighbourhood per non-zero
    pub nhoods_j: Vec<usize>,
    /// Value per non-zero, always `1.0`
    pub nhoods_x: Vec<f64>,
    /// Number of cells, the rows of the membership matrix
    pub n_cells: usize,
    /// Euclidean (not squared) distance of each index cell to its last kNN
    /// neighbour, the `"k-distance"` weighting of the spatial FDR
    pub kth_distances: Vec<f64>,
    /// Cells per neighbourhood and sample, row-major `n_nhoods * n_samples`
    pub sample_counts: Vec<f64>,
    /// Cells each neighbourhood shares with all the others, the
    /// `"graph-overlap"` weighting of the spatial FDR
    pub nhood_overlap: Vec<f64>,
}

/// Enum specifying which kNN index type to use
#[allow(clippy::enum_variant_names)]
#[derive(Debug, Default)]
pub enum KnnIndexType {
    /// Exhaustive
    #[default]
    ExhaustiveIndex,
    /// Annoy
    AnnoyIndex,
    /// HNSW
    HnswIndex,
    /// NNDescent
    NNDescentIndex,
}

/// Enum wrapper for different kNN index implementations
pub enum KnnIndex {
    /// Exhaustive
    Exhaustive(ExhaustiveIndex<f32>),
    /// The Annoy index
    Annoy(AnnoyIndex<f32>),
    /// The HNSW index
    Hnsw(HnswIndex<f32>),
    /// NNDescent
    NNDescent(NNDescent<f32>),
}

impl KnnIndex {
    /// Generate a new instance of the kNN index
    ///
    /// ### Params
    ///
    /// * `embd` - The embedding matrix of cells x features
    /// * `index_type` - Which index to build
    /// * `knn_params` - The KnnParams with distance type, number of trees, etc.
    /// * `seed` - Random seed for reproducibility
    /// * `verbose` - Controls verbosity
    ///
    /// ### Returns
    ///
    /// Initialised `KnnIndex`.
    pub fn new(
        embd: MatRef<f32>,
        index_type: KnnIndexType,
        knn_params: &KnnParams,
        seed: usize,
        verbose: bool,
    ) -> Result<Self, ScErrors> {
        let dist = ann_search_rs::utils::dist::parse_ann_dist(&knn_params.ann_dist)
            .unwrap_or_else(|| {
                println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
                Dist::default()
            });

        let verbosity = verbosity_from_flag(verbose);

        match index_type {
            KnnIndexType::AnnoyIndex => Ok(KnnIndex::Annoy(AnnoyIndex::new(
                embd,
                knn_params.n_tree,
                dist,
                seed,
                verbosity,
            )?)),
            KnnIndexType::HnswIndex => Ok(KnnIndex::Hnsw(HnswIndex::build(
                embd,
                knn_params.m,
                knn_params.ef_construction,
                &dist,
                seed,
                verbosity,
            ))),
            KnnIndexType::NNDescentIndex => Ok(KnnIndex::NNDescent(NNDescent::new(
                embd,
                dist,
                None,
                None,
                None,
                None,
                knn_params.delta,
                knn_params.diversify_prob,
                seed,
                verbosity,
            )?)),
            KnnIndexType::ExhaustiveIndex => Ok(KnnIndex::Exhaustive(ExhaustiveIndex::new(
                embd, dist, verbosity,
            ))),
        }
    }

    /// Query for k nearest neighbours of a single point
    ///
    /// ### Params
    ///
    /// * `query_point` - The slice of values defining the query point
    /// * `knn_params` - The KnnParams with distance type, search budget, etc.
    /// * `k` - Number of neighbours to return
    ///
    /// ### Returns
    ///
    /// Tuple of `(neighbour indices, true distances to neighbours)`
    pub fn query_single(
        &self,
        query_point: &[f32],
        knn_params: &KnnParams,
        k: usize,
    ) -> Result<(Vec<usize>, Vec<f32>), ScErrors> {
        let (indices, mut distances) = match self {
            KnnIndex::Annoy(index) => index.query(query_point, k, knn_params.search_budget)?,
            KnnIndex::Hnsw(index) => index.query(query_point, k, knn_params.ef_search)?,
            KnnIndex::NNDescent(index) => index.query(query_point, k, None)?,
            KnnIndex::Exhaustive(index) => index.query(query_point, k)?,
        };

        // One row, so it borrows as a single-element batch rather than needing
        // its own helper.
        to_true_distances(std::slice::from_mut(&mut distances), &knn_params.ann_dist);

        Ok((indices, distances))
    }
}

//////////////
// Sampling //
//////////////

/// Enum specifying the refinement strategy for neighbourhood sampling
#[derive(Debug, Clone, Copy)]
pub enum RefinementStrategy {
    /// Search within k neighbours only
    Approximate,
    /// Linear search through all cells
    BruteForce,
    /// Use existing kNN index for search
    IndexBased,
}

/// Helper function to parse the refinement strategy
///
/// ### Params
///
/// * `s` - String specifying the strategy to use
///
/// ### Returns
///
/// The Option of the chosen `RefinementStrategy`
pub fn parse_refinement_strategy(s: &str) -> Option<RefinementStrategy> {
    match s.to_lowercase().as_str() {
        "approximate" => Some(RefinementStrategy::Approximate),
        "bruteforce" => Some(RefinementStrategy::BruteForce),
        "index" => Some(RefinementStrategy::IndexBased),
        _ => None,
    }
}

/// Helper function to parse the kNN index type
///
/// ### Params
///
/// * `s` - String specifying which kNN index to use
///
/// ### Returns
///
/// The Option of the chosen `KnnIndexType`
pub fn parse_index_type(s: &str) -> Option<KnnIndexType> {
    match s.to_lowercase().as_str() {
        "exhaustive" => Some(KnnIndexType::ExhaustiveIndex),
        "annoy" => Some(KnnIndexType::AnnoyIndex),
        "hnsw" => Some(KnnIndexType::HnswIndex),
        "nndescent" => Some(KnnIndexType::NNDescentIndex),
        _ => None,
    }
}

/// Helper function to compute the median positions
///
/// ### Params
///
/// * `embd` - The embedding matrix that was used for the generation of the kNN
///   graph.
/// * `neighbours` - Slice of indices for the neighbours
/// * `values` - Reused scratch buffer
///
/// ### Returns
///
/// Vector of median features
fn compute_median_position(
    embd: MatRef<f32>,
    neighbours: &[usize],
    values: &mut Vec<f32>,
) -> Vec<f32> {
    let n_feature = embd.ncols();

    let mut median_point = vec![0.0f32; n_feature];
    for feat_idx in 0..n_feature {
        values.clear();
        values.extend(neighbours.iter().map(|&nb_idx| embd[(nb_idx, feat_idx)]));

        median_point[feat_idx] = median(values).unwrap_or(0_f32);
    }

    median_point
}

/// Find the cell nearest to a median position within a subset of candidates
///
/// ### Params
///
/// * `embd` - The embedding matrix
/// * `median_point` - The median position to query
/// * `candidates` - Indices of candidate cells to search within
/// * `metric` - Distance metric to use
///
/// ### Returns
///
/// Index of the nearest cell within the candidate subset
fn find_nearest_in_subset(
    embd: MatRef<f32>,
    median_point: &[f32],
    candidates: &[usize],
    metric: &Dist,
) -> usize {
    let median_row = MatRef::from_row_major_slice(median_point, 1, embd.ncols()).row(0);

    candidates
        .iter()
        .map(|&idx| {
            let dist = compute_distance_knn(median_row, embd.row(idx), metric);
            (idx, dist)
        })
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .unwrap()
        .0
}

/// Find the cell nearest to a median position using brute force search
///
/// ### Params
///
/// * `embd` - The embedding matrix
/// * `median_point` - The median position to query
/// * `metric` - Distance metric to use
///
/// ### Returns
///
/// Index of the nearest cell in the entire dataset
fn find_nearest_bruteforce(embd: MatRef<f32>, median_point: &[f32], metric: &Dist) -> usize {
    let median_row = MatRef::from_row_major_slice(median_point, 1, embd.ncols()).row(0);

    (0..embd.nrows())
        .into_par_iter()
        .map(|idx| {
            let dist = compute_distance_knn(median_row, embd.row(idx), metric);
            (idx, dist)
        })
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .unwrap()
        .0
}

/// Find the cell nearest to a median position using the kNN index
///
/// ### Params
///
/// * `index` - The kNN index to query
/// * `knn_params` - Parameters for the kNN search
/// * `median_point` - The median position to query
///
/// ### Returns
///
/// Index of the nearest cell
fn find_nearest_with_index(
    index: &KnnIndex,
    knn_params: &KnnParams,
    median_point: &[f32],
) -> Result<usize, ScErrors> {
    let (indices, _) = index.query_single(median_point, knn_params, 1)?;

    Ok(indices[0])
}

/// Refine neighbourhood sampling by shifting indices towards local median
/// positions
///
/// ### Params
///
/// * `embd` - The embedding matrix
/// * `knn_indices` - The kNN graph as adjacency list
/// * `sampled_indices` - Initial sampled cell indices
/// * `k_refine` - Number of neighbours to use for computing median
/// * `knn_params` - Parameters for distance calculation
/// * `strategy` - Refinement strategy to use
/// * `knn_index` - Optional kNN index for index-based strategy
/// * `verbose` - If `0` -> silent or `1` for normal verbosity, `2` for
///   detailed verbosity.
///
/// ### Returns
///
/// Refined cell indices after shifting to nearest median positions
#[allow(clippy::too_many_arguments)]
pub fn refine_sampling_with_strategy(
    embd: MatRef<f32>,
    knn_indices: &[Vec<usize>],
    sampled_indices: &[usize],
    k_refine: usize,
    knn_params: &KnnParams,
    strategy: &RefinementStrategy,
    knn_index: Option<&KnnIndex>,
    verbose: usize,
) -> Result<Vec<usize>, ScErrors> {
    let verbosity = parse_verbosity_level(verbose);

    if verbosity.normal_verbosity() {
        println!("Running refined sampling");
    }

    let dist_metric = parse_ann_dist(&knn_params.ann_dist).unwrap_or_default();
    let n_neighbours = k_refine.min(knn_indices[0].len());

    let median_of = |sample_idx: usize, values: &mut Vec<f32>| -> (Vec<usize>, Vec<f32>) {
        let neighbours = knn_indices[sample_idx][..n_neighbours].to_vec();
        let median_point = compute_median_position(embd, &neighbours, values);
        (neighbours, median_point)
    };

    match (strategy, knn_index) {
        // Per-sample work is small: parallelise over samples, scan sequentially
        (RefinementStrategy::Approximate, _) => Ok(sampled_indices
            .par_iter()
            .map_init(Vec::new, |values, &sample_idx| {
                let (neighbours, median_point) = median_of(sample_idx, values);
                find_nearest_in_subset(embd, &median_point, &neighbours, &dist_metric)
            })
            .collect()),
        (RefinementStrategy::IndexBased, Some(index)) => sampled_indices
            .par_iter()
            .map_init(Vec::new, |values, &sample_idx| {
                let (_, median_point) = median_of(sample_idx, values);
                find_nearest_with_index(index, knn_params, &median_point)
            })
            .collect(),
        // The scan over all cells is the parallel part here
        _ => {
            let mut values = Vec::new();
            Ok(sampled_indices
                .iter()
                .map(|&sample_idx| {
                    let (_, median_point) = median_of(sample_idx, &mut values);
                    find_nearest_bruteforce(embd, &median_point, &dist_metric)
                })
                .collect())
        }
    }
}

/// Compute distances to the k-th nearest neighbour for each index cell
///
/// ### Params
///
/// * `embd` - The embedding matrix
/// * `knn_indices` - The kNN graph as adjacency list
/// * `index_cells` - Indices of neighbourhood centre cells
/// * `kth_col` - Which neighbour to compute distance to (0-indexed)
///
/// ### Returns
///
/// Vector of distances to k-th neighbour for each index cell
pub fn compute_kth_distances_from_matrix(
    embd: MatRef<f32>,
    knn_indices: &[Vec<usize>],
    index_cells: &[usize],
    kth_col: usize,
) -> Vec<f64> {
    index_cells
        .par_iter()
        .map(|&cell_idx| {
            let kth_neighbour = knn_indices[cell_idx][kth_col];

            compute_distance_knn(
                embd.row(cell_idx),
                embd.row(kth_neighbour),
                &Dist::SquaredEuclidean,
            ) as f64
        })
        .collect()
}

/// Build sparse neighbourhood matrix in COO (triplet) format
///
/// Each neighbourhood is the index cell plus its neighbours in the symmetrised
/// kNN graph: the cells it lists and the cells that list it. This is Milo's
/// definition, since `buildGraph()` makes the graph undirected before
/// `makeNhoods()` reads it. Sizes therefore vary, hubs in dense regions get
/// larger neighbourhoods. Each cell appears at most once per neighbourhood and
/// the entries are neighbourhood-contiguous.
///
/// ### Params
///
/// * `knn_indices` - The kNN graph as adjacency list
/// * `index_cells` - Indices of neighbourhood centre cells
///
/// ### Returns
///
/// Tuple of `(row_indices, col_indices, values)` in COO format where
/// each neighbourhood is a column and non-zero entries indicate membership
pub fn build_nhood_matrix(
    knn_indices: &[Vec<usize>],
    index_cells: &[usize],
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    nhoods::build_membership(knn_indices, index_cells, NhoodOrder::First)
}

/// Sample, refine and count the Milo neighbourhoods
///
/// Draws `floor(prop * n_cells)` cells at random, moves each to the cell
/// nearest the median position of its first `k_refine` neighbours (by
/// `refinement_strategy`), deduplicates, builds the membership matrix with
/// [build_nhood_matrix] and takes everything the test needs from it: the
/// counts per sample and both spatial FDR weightings.
///
/// ### Params
///
/// * `embd` - The embedding the kNN graph was built on, cells x features
/// * `knn_indices` - The kNN graph, one row per cell, without self
/// * `sample_ids` - Sample label per cell, values in `0..n_samples`
/// * `n_samples` - Number of samples
/// * `params` - See [MiloRParams]
/// * `seed` - Seed for the sampling and the index build
/// * `verbose` - If `0` -> silent or `1` for normal verbosity, `2` for
///   detailed verbosity.
///
/// ### Returns
///
/// The [MiloRNhoods], or an error on an unknown strategy or index type, an
/// empty graph, or labels out of range.
///
/// ### References
///
/// Dann et al., Nature Biotechnology 40, 245, 2022
pub fn make_milor_nhoods(
    embd: MatRef<f32>,
    knn_indices: &[Vec<usize>],
    sample_ids: &[usize],
    n_samples: usize,
    params: &MiloRParams,
    seed: usize,
    verbose: usize,
) -> Result<MiloRNhoods, ScErrors> {
    let verbosity = parse_verbosity_level(verbose);
    let n_cells = embd.nrows();
    if knn_indices.len() != n_cells || knn_indices.first().is_none_or(|r| r.is_empty()) {
        return Err(CoreErrors::InvalidArgument(format!(
            "the kNN graph needs one non-empty row per cell ({n_cells})."
        ))
        .into());
    }

    let strategy = parse_refinement_strategy(&params.refinement_strategy).ok_or_else(|| {
        CoreErrors::InvalidArgument(format!(
            "unknown refinement strategy '{}'.",
            params.refinement_strategy
        ))
    })?;
    let knn_idx = match strategy {
        RefinementStrategy::IndexBased => {
            let index_type = parse_index_type(&params.index_type).ok_or_else(|| {
                CoreErrors::InvalidArgument(format!("unknown index type '{}'.", params.index_type))
            })?;
            Some(KnnIndex::new(
                embd,
                index_type,
                &params.knn_params,
                seed,
                verbosity.detailed_verbosity(),
            )?)
        }
        _ => None,
    };

    let n_sample = ((n_cells as f64) * params.prop).floor() as usize;
    let mut rng = StdRng::seed_from_u64(seed as u64);
    let mut random_indices: Vec<usize> = (0..n_cells).collect();
    random_indices.shuffle(&mut rng);
    random_indices.truncate(n_sample);

    if verbosity.normal_verbosity() {
        println!("Sampled {} vertices from {} cells", n_sample, n_cells);
    }

    let mut index_cells = refine_sampling_with_strategy(
        embd,
        knn_indices,
        &random_indices,
        params.k_refine,
        &params.knn_params,
        &strategy,
        knn_idx.as_ref(),
        verbose,
    )?;
    index_cells.sort_unstable();
    index_cells.dedup();
    let n_nhoods = index_cells.len();

    if verbosity.normal_verbosity() {
        println!("Refined to {} unique neighbourhood indices", n_nhoods);
    }

    let (nhoods_i, nhoods_j, nhoods_x) = build_nhood_matrix(knn_indices, &index_cells);
    let kth_distances = compute_kth_distances_from_matrix(
        embd,
        knn_indices,
        &index_cells,
        knn_indices[0].len() - 1,
    );
    let sample_counts = count_nhood_cells(&nhoods_i, &nhoods_j, sample_ids, n_nhoods, n_samples)?;
    let nhood_overlap = nhood_overlap(&nhoods_i, &nhoods_j, n_nhoods, n_cells)?;

    Ok(MiloRNhoods {
        index_cells,
        nhoods_i,
        nhoods_j,
        nhoods_x,
        n_cells,
        kth_distances,
        sample_counts,
        nhood_overlap,
    })
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    /// Cell 3 lists cell 0 without cell 0 listing it back, so it only enters
    /// neighbourhood 0 through the symmetrisation. Cell 1 is mutual and must
    /// not be emitted twice.
    #[test]
    fn test_build_nhood_matrix_symmetrises_the_knn_graph() {
        let knn = vec![vec![1, 2], vec![0, 2], vec![1, 0], vec![0, 2]];

        let (rows, cols, values) = build_nhood_matrix(&knn, &[0, 3]);

        assert_eq!(rows, vec![0, 1, 2, 3, 3, 0, 2]);
        assert_eq!(cols, vec![0, 0, 0, 0, 1, 1, 1]);
        assert!(values.iter().all(|&v| v == 1.0));
    }
}
