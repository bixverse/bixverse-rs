//! Weighted gene co-expression network analysis for prepared expression
//! matrices.
//!
//! Follows WGCNA (Langfelder and Horvath, BMC Bioinformatics 2008) as hdWGCNA
//! calls it: a soft-power table, an adjacency and topological overlap matrix,
//! average linkage, the dynamic tree cut, module trimming, an iterative
//! eigengene merge and kME. The WGCNA 1.74 and hdWGCNA 0.4.13 R packages are
//! the reference the parity fixtures were generated with.

use bixverse_core::core::base::cors_similarity::{TomType, calc_tom, column_pairwise_cor};
use bixverse_core::core::math::matrix_helpers::{
    col_means, mirror_lower_to_upper, scale_matrix_col,
};
use bixverse_core::core::math::pca_svd::dense_covariance_svd;
use bixverse_core::core::math::vector_helpers::{mad, mean_sd_f64, median, pearson_correlation};
use bixverse_core::errors::CoreErrors;
use bixverse_core::ml::clustering::hierarchical::{LinkageMethod, linkage};
use bixverse_core::utils::faer_parallelism;
use bixverse_core::utils::gemm::gram;
use bixverse_core::utils::traits::BixverseFloat;
use bixverse_core::utils::vec_utils::{array_max, array_max_min};
use faer::linalg::matmul::triangular::BlockStructure;
use faer::{Accum, Mat, MatRef};
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use super::dynamic_tree_cut::{MAX_DEEP_SPLIT, TreeCutParams, dynamic_tree_cut_hybrid};
use super::module_programmes::{eigengene_linkage, kme_matrix, module_gene_sets};
use crate::errors::MethodsErrors;
use crate::graph::graph_structures::UnionFind;

////////////
// Consts //
////////////

/// Auto-selection never returns a power at or below this value, as in hdWGCNA's
/// `ConstructNetwork`.
const MIN_POWER: u32 = 3;

/// Largest power WGCNA accepts (`blockwiseConsensusModules`: "power must be
/// between 1 and 50").
const MAX_POWER: u32 = 50;

/// Connectivity bins of WGCNA's `scaleFreeFitIndex`.
const N_BREAKS: usize = 10;

/// Fraction of the connectivity range by which `cut()` widens the outer bin
/// edges.
const BIN_EDGE_PAD_FRACTION: f64 = 0.001;

/// Offset added to a bin frequency before the logarithm, as in
/// `scaleFreeFitIndex`.
const FREQUENCY_OFFSET: f64 = 1e-9;

/// Tuning constant of the biweight midcorrelation (`u = (x - median) / (9 *
/// MAD)`).
const BICOR_TUNING_CONSTANT: f64 = 9.0;

/// A module is deleted when fewer than `min_module_size /
/// MIN_CORE_SIZE_DIVISOR` genes have a kME above [`MIN_CORE_KME`] (WGCNA's
/// `minCoreKMESize`).
const MIN_CORE_SIZE_DIVISOR: f64 = 3.0;

/// kME a gene needs to count towards a module's core (WGCNA's `minCoreKME`).
const MIN_CORE_KME: f64 = 0.5;

/// kME below which a gene is removed from its module (WGCNA's `minKMEtoStay`).
const MIN_KME_TO_STAY: f64 = 0.2;

/// Relative variance tolerance of WGCNA's `goodGenes`: a gene is kept when its
/// sample variance exceeds `(GOOD_GENES_TOLERANCE * max|x|)^2`.
const GOOD_GENES_TOLERANCE: f64 = 1e-10;

/// Samples a network needs (`..minNSamples` in WGCNA).
const MIN_NETWORK_SAMPLES: usize = 4;

/// Eligible genes a network needs (`..minNGenes` in WGCNA).
const MIN_NETWORK_GENES: usize = 4;

///////////
// Enums //
///////////

/// Adjacency transformation applied to correlation values.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum NetworkType {
    /// Shift correlation to `[0, 1]` before raising it to the selected power.
    #[default]
    Signed,
    /// Raise absolute correlation to the selected power.
    Unsigned,
    /// Raise positive correlation to the selected power and discard negative
    /// values.
    SignedHybrid,
}

/// Correlation method used for gene-pair similarities.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum CorrelationMethod {
    /// Pearson product-moment correlation.
    #[default]
    Pearson,
    /// Pearson correlation of column ranks.
    Spearman,
    /// Tukey biweight midcorrelation with tuning constant nine.
    Bicor,
}

/// How the soft-thresholding power is chosen.
///
/// `Auto` builds the power table with bicor on the whole expression matrix,
/// whatever `network_correlation` is: hdWGCNA's `TestSoftPowers` defaults to
/// bicor while `ConstructNetwork` defaults to Pearson, and selecting with
/// Pearson can move the chosen power. The candidate range and the lower bound
/// are fixed to R's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SoftPower {
    /// Lowest candidate power above 3 whose scale-free fit R² reaches
    /// `scale_free_fit_cut`.
    Auto {
        /// Minimum scale-free fit R² accepted, from -1 to 1.
        scale_free_fit_cut: f64,
    },
    /// Use this power directly, from 1 to 50 as WGCNA requires.
    Fixed(u32),
}

impl Default for SoftPower {
    /// Auto selection at hdWGCNA's default fit cut of 0.8.
    ///
    /// ### Returns
    ///
    /// The default rule.
    fn default() -> Self {
        Self::Auto {
            scale_free_fit_cut: 0.8,
        }
    }
}

////////////
// Params //
////////////

/// Parameters for a single-block hdWGCNA network construction.
#[derive(Debug, Clone, PartialEq)]
pub struct HdWgcnaParams {
    /// Soft-thresholding power, given or selected.
    pub soft_power: SoftPower,
    /// Correlation-to-adjacency transformation.
    pub network_type: NetworkType,
    /// Correlation method used to build the gene network.
    pub network_correlation: CorrelationMethod,
    /// Minimum number of genes retained in a module.
    pub min_module_size: usize,
    /// Branch-splitting sensitivity from 0 through 4.
    pub deep_split: u8,
    /// Absolute dissimilarity height that forces tree branches to split.
    pub detect_cut_height: f64,
    /// Eigengene dissimilarity cutoff for merging modules, from 0 to 1 as in
    /// R's `mergeCloseModules`.
    pub merge_cut_height: f64,
}

impl Default for HdWgcnaParams {
    /// hdWGCNA's `ConstructNetwork` defaults: signed network, Pearson, 50 genes
    /// per module, deep split 4.
    ///
    /// ### Returns
    ///
    /// The defaults.
    fn default() -> Self {
        Self {
            soft_power: SoftPower::default(),
            network_type: NetworkType::Signed,
            network_correlation: CorrelationMethod::Pearson,
            min_module_size: 50,
            deep_split: 4,
            detect_cut_height: 0.995,
            merge_cut_height: 0.2,
        }
    }
}

/////////////
// Results //
/////////////

/// Scale-free topology and connectivity metrics for one soft-thresholding
/// power.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PowerFit {
    /// Soft-thresholding power.
    pub power: u32,
    /// Coefficient of determination (unsigned) of log connectivity frequencies,
    /// as WGCNA reports it.
    pub scale_free_fit_r_squared: f64,
    /// Slope of log frequency against log connectivity.
    pub slope: f64,
    /// Mean node connectivity after soft-thresholding.
    pub mean_connectivity: f64,
    /// Median node connectivity after soft-thresholding.
    pub median_connectivity: f64,
    /// Maximum node connectivity after soft-thresholding.
    pub max_connectivity: f64,
}

/// Network result with labels, eigengenes and per-gene module membership.
#[derive(Debug, Clone)]
pub struct HdWgcnaResult<T> {
    /// Selected soft-thresholding power.
    pub selected_power: u32,
    /// Power diagnostics; empty when an explicit power was supplied.
    pub power_fits: Vec<PowerFit>,
    /// Module ID per gene; zero denotes the grey module. Modules are numbered
    /// by their lowest gene index, not by size as in R.
    pub module_labels: Vec<usize>,
    /// First principal component per module, samples by modules.
    pub module_eigengenes: Mat<T>,
    /// Pearson correlation of each gene to each module eigengene, genes by
    /// modules. Column `k` is label `k + 1`, the layout
    /// `module_programmes::reassign_modules` and `hub_genes` take.
    pub kme: Mat<T>,
}

/////////////
// Helpers //
/////////////

/// Candidate powers of the auto-selection, hdWGCNA's `TestSoftPowers` default:
/// 1 to 10, then 12 to 30 by 2.
///
/// ### Returns
///
/// The candidate powers in increasing order.
fn candidate_powers() -> Vec<u32> {
    (1..=10).chain((12..=30).step_by(2)).collect()
}

/// The power to build with, and the power table when it was selected (empty for
/// `Fixed`).
///
/// ### Params
///
/// * `expr` - Samples x genes
/// * `params` - Network parameters; only `soft_power` and `network_type` are
///   read
///
/// ### Returns
///
/// The power and its table.
fn resolve_soft_power<T: BixverseFloat>(
    expr: MatRef<'_, T>,
    params: &HdWgcnaParams,
) -> Result<(u32, Vec<PowerFit>), MethodsErrors> {
    match params.soft_power {
        SoftPower::Fixed(power) => Ok((power, Vec::new())),
        SoftPower::Auto { scale_free_fit_cut } => pick_power(
            expr,
            params.network_type,
            &candidate_powers(),
            MIN_POWER,
            scale_free_fit_cut,
        ),
    }
}

/// Power table by bicor on `powers`, and the lowest power above `min_power`
/// that reaches the cut.
///
/// ### Params
///
/// * `expr` - Samples x genes
/// * `network_type` - Adjacency transformation
/// * `powers` - Candidate powers
/// * `min_power` - Powers at or below this are never selected
/// * `scale_free_fit_cut` - Minimum scale-free fit R² accepted
///
/// ### Returns
///
/// The selected power and the table it was selected from.
fn pick_power<T: BixverseFloat>(
    expr: MatRef<'_, T>,
    network_type: NetworkType,
    powers: &[u32],
    min_power: u32,
    scale_free_fit_cut: f64,
) -> Result<(u32, Vec<PowerFit>), MethodsErrors> {
    let fits = test_soft_powers(expr, powers, network_type, CorrelationMethod::Bicor)?;
    Ok((select_power(&fits, min_power, scale_free_fit_cut)?, fits))
}

/// R-squared and slope of `log10(p + 1e-9)` on `log10(mean k)` over ten
/// equal-width connectivity bins, matching WGCNA's `scaleFreeFitIndex`.
///
/// Bin edges follow R's `cut(k, 10)`: ten equal intervals over the range,
/// closed on the right, with the outer edges widened by 0.1 % of the range.
/// R-squared is unsigned; the slope carries the sign. WGCNA keeps every bin: an
/// empty bin, or one whose mean is zero, sits at the histogram midpoint of the
/// unadjusted breaks, and an empty bin has frequency zero.
///
/// ### Params
///
/// * `connectivity` - Connectivity of every gene
///
/// ### Returns
///
/// `(r_squared, slope)`; both zero when the connectivity has no spread.
fn scale_free_fit(connectivity: &[f64]) -> (f64, f64) {
    let n = connectivity.len() as f64;
    let (max, min) = array_max_min(connectivity);
    let range = max - min;
    if range <= 0.0 || range.is_nan() {
        return (0.0, 0.0);
    }
    let mut edges: Vec<f64> = (0..=N_BREAKS)
        .map(|i| min + range * i as f64 / N_BREAKS as f64)
        .collect();
    edges[0] -= range * BIN_EDGE_PAD_FRACTION;
    edges[N_BREAKS] += range * BIN_EDGE_PAD_FRACTION;

    let mut sums = [0.0; N_BREAKS];
    let mut counts = [0usize; N_BREAKS];
    for &value in connectivity {
        let bin = edges[1..]
            .partition_point(|&edge| edge < value)
            .min(N_BREAKS - 1);
        sums[bin] += value;
        counts[bin] += 1;
    }

    let (x, y): (Vec<f64>, Vec<f64>) = (0..N_BREAKS)
        .map(|bin| {
            let mid = min + range * (bin as f64 + 0.5) / N_BREAKS as f64;
            let mean_k = if counts[bin] == 0 {
                0.0
            } else {
                sums[bin] / counts[bin] as f64
            };
            let x = if mean_k == 0.0 { mid } else { mean_k };
            (
                x.log10(),
                (counts[bin] as f64 / n + FREQUENCY_OFFSET).log10(),
            )
        })
        .unzip();
    let Some(r) = pearson_correlation(&x, &y) else {
        return (0.0, 0.0);
    };
    // Centred moments: `linear_regression` uses raw ones, which cancel when the
    // bins lie close together.
    (r * r, r * mean_sd_f64(y).1 / mean_sd_f64(x).1)
}

/// Adjacency of one gene pair from its correlation.
///
/// ### Params
///
/// * `correlation` - Correlation of the pair, in `[-1, 1]`
/// * `power` - Soft-thresholding power
/// * `network_type` - Adjacency transformation
///
/// ### Returns
///
/// The adjacency in `[0, 1]`.
#[inline]
fn adjacency<T: BixverseFloat>(correlation: T, power: u32, network_type: NetworkType) -> T {
    let base = match network_type {
        NetworkType::Signed => (correlation + T::one()) * T::from_f64(0.5).unwrap(),
        NetworkType::Unsigned => correlation.abs(),
        NetworkType::SignedHybrid => correlation.max(T::zero()),
    };
    base.powi(power as i32)
}

/// Refuses a matrix with fewer than three samples or two genes, or any
/// non-finite value.
///
/// ### Params
///
/// * `expr` - Samples x genes
///
/// ### Returns
///
/// `Ok(())` when the matrix can be analysed.
fn validate_expression<T: BixverseFloat>(expr: MatRef<'_, T>) -> Result<(), MethodsErrors> {
    if expr.nrows() < 3 || expr.ncols() < 2 {
        return Err(CoreErrors::InvalidArgument(
            "hdWGCNA needs at least three samples and two genes".to_owned(),
        )
        .into());
    }
    if !expr.is_all_finite() {
        return Err(CoreErrors::InvalidArgument(
            "hdWGCNA expression must contain only finite values".to_owned(),
        )
        .into());
    }
    Ok(())
}

/// Refuses an empty power list or a zero power.
///
/// ### Params
///
/// * `powers` - Soft-thresholding powers
///
/// ### Returns
///
/// `Ok(())` when every power is at least one.
fn validate_powers(powers: &[u32]) -> Result<(), MethodsErrors> {
    if powers.is_empty() || powers.contains(&0) {
        return Err(CoreErrors::InvalidArgument(
            "hdWGCNA powers must be non-empty and greater than zero".to_owned(),
        )
        .into());
    }
    Ok(())
}

/// Refuses parameters WGCNA would reject.
///
/// ### Params
///
/// * `params` - Network parameters
///
/// ### Returns
///
/// `Ok(())` when every parameter is in range.
fn validate_params(params: &HdWgcnaParams) -> Result<(), MethodsErrors> {
    match params.soft_power {
        SoftPower::Fixed(power) if !(1..=MAX_POWER).contains(&power) => {
            return Err(CoreErrors::InvalidArgument(format!(
                "hdWGCNA soft power must be between 1 and {MAX_POWER}, as WGCNA requires, got {power}"
            ))
            .into());
        }
        SoftPower::Auto { scale_free_fit_cut } if !(-1.0..=1.0).contains(&scale_free_fit_cut) => {
            // also catches NaN, which no range contains
            return Err(CoreErrors::InvalidArgument(
                "hdWGCNA scale_free_fit_cut must be between -1 and 1".to_owned(),
            )
            .into());
        }
        _ => {}
    }
    if params.min_module_size == 0 {
        return Err(CoreErrors::InvalidArgument(
            "hdWGCNA min_module_size must be greater than zero".to_owned(),
        )
        .into());
    }
    if params.deep_split > MAX_DEEP_SPLIT {
        return Err(CoreErrors::InvalidArgument(
            "hdWGCNA deep_split must be between zero and four".to_owned(),
        )
        .into());
    }
    if !(0.0..=1.0).contains(&params.detect_cut_height) || !params.detect_cut_height.is_finite() {
        return Err(CoreErrors::InvalidArgument(
            "hdWGCNA detect_cut_height must be between zero and one".to_owned(),
        )
        .into());
    }
    if !(0.0..=1.0).contains(&params.merge_cut_height) || !params.merge_cut_height.is_finite() {
        return Err(CoreErrors::InvalidArgument(
            "hdWGCNA merge_cut_height must be between zero and one".to_owned(),
        )
        .into());
    }
    Ok(())
}

/// Gene-gene correlation matrix with a unit diagonal, entries clamped to `[-1,
/// 1]` and non-finite entries (a constant gene) set to zero.
///
/// ### Params
///
/// * `expr` - Samples x genes
/// * `method` - Correlation method
///
/// ### Returns
///
/// The symmetric genes x genes matrix.
fn correlation_matrix<T: BixverseFloat>(expr: MatRef<'_, T>, method: CorrelationMethod) -> Mat<T> {
    let mut result = match method {
        CorrelationMethod::Pearson => column_pairwise_cor(&expr, false),
        CorrelationMethod::Spearman => column_pairwise_cor(&expr, true),
        CorrelationMethod::Bicor => biweight_correlation_matrix(expr),
    };

    // Both sources are exactly symmetric, so cleaning each entry keeps the
    // matrix symmetric.
    result
        .par_col_iter_mut()
        .enumerate()
        .for_each(|(j, mut column)| {
            for i in 0..column.nrows() {
                let value = column[i];
                column[i] = if i == j {
                    T::one()
                } else if value.is_finite() {
                    value.clamp(-T::one(), T::one())
                } else {
                    T::zero()
                };
            }
        });
    result
}

/// Biweight vector of one gene, scaled to unit norm.
///
/// A column with zero MAD has no biweight scale, so it falls back to its own
/// mean-centred values (WGCNA's `pearsonFallback = "individual"`, confirmed
/// against the R oracle). A constant column (all values equal) has no direction
/// and returns zeros, so its correlation with anything is zero.
///
/// ### Params
///
/// * `values` - Expression of one gene across samples
///
/// ### Returns
///
/// The unit-norm biweight vector, or zeros for a constant column.
fn biweight_vector<T: BixverseFloat>(values: &[T]) -> Vec<T> {
    let centre = median(values).expect("at least three samples are validated");
    let scale = mad(values, None).expect("at least three samples are validated");
    let mut vector: Vec<T> = if scale == T::zero() {
        let mean = T::from_f64(mean_sd_f64(values.iter().map(|v| v.to_f64().unwrap())).0).unwrap();
        values.iter().map(|&value| value - mean).collect()
    } else {
        let width = T::from_f64(BICOR_TUNING_CONSTANT).unwrap() * scale;
        values
            .iter()
            .map(|&value| {
                let u = (value - centre) / width;
                if u.abs() < T::one() {
                    (value - centre) * (T::one() - u * u).powi(2)
                } else {
                    T::zero()
                }
            })
            .collect()
    };
    let norm = vector
        .iter()
        .fold(T::zero(), |sum, &value| sum + value * value)
        .sqrt();
    if norm > T::zero() {
        vector.iter_mut().for_each(|value| *value /= norm);
    }
    vector
}

/// Biweight midcorrelation (`maxPOutliers = 1`, as hdWGCNA calls it) of every
/// gene pair.
///
/// The unit-norm biweight vectors form the columns of one samples x genes
/// matrix `W`, and the correlation matrix is `WᵀW`, a single symmetric GEMM
/// instead of a scalar loop over gene pairs. Two zero-MAD columns therefore
/// give plain Pearson, as in WGCNA.
///
/// ### Params
///
/// * `expr` - Samples x genes
///
/// ### Returns
///
/// The symmetric genes x genes matrix with the diagonal left as the product
/// gives it.
fn biweight_correlation_matrix<T: BixverseFloat>(expr: MatRef<'_, T>) -> Mat<T> {
    let n_genes = expr.ncols();
    let columns: Vec<Vec<T>> = (0..n_genes)
        .into_par_iter()
        .map(|gene| biweight_vector(&expr.col(gene).iter().copied().collect::<Vec<_>>()))
        .collect();
    let weighted = Mat::from_fn(expr.nrows(), n_genes, |sample, gene| columns[gene][sample]);
    drop(columns);

    let mut result = Mat::<T>::zeros(n_genes, n_genes);
    gram(
        result.as_mut(),
        BlockStructure::TriangularLower,
        Accum::Replace,
        weighted.transpose(),
        weighted.as_ref(),
        T::one(),
        faer_parallelism(),
    );
    mirror_lower_to_upper(result.as_mut());
    result
}

/// Indices of genes WGCNA's `goodGenes` would keep for complete data: sample
/// variance above `(1e-10 * max|x|)^2`.
///
/// ### Params
///
/// * `expr` - Samples x genes
///
/// ### Returns
///
/// The eligible gene indices in increasing order.
fn eligible_genes<T: BixverseFloat>(expr: MatRef<'_, T>) -> Vec<usize> {
    let tolerance = GOOD_GENES_TOLERANCE * expr.norm_max().to_f64().unwrap();
    (0..expr.ncols())
        .into_par_iter()
        .filter(|&gene| {
            let values: Vec<f64> = expr.col(gene).iter().map(|v| v.to_f64().unwrap()).collect();
            let (_, sd) = mean_sd_f64(values);
            sd * sd > tolerance * tolerance
        })
        .collect()
}

/// Builds the network on the eligible genes and expands labels and kME back to
/// every gene.
///
/// ### Params
///
/// * `expr` - Samples x all genes
/// * `kept` - Indices of the eligible genes
/// * `params` - Network parameters
/// * `selected_power` - Soft-thresholding power to build with
///
/// ### Returns
///
/// The result over all genes; ineligible genes have label zero and a zero kME
/// row.
fn build_filtered_network<T: BixverseFloat + std::iter::Sum>(
    expr: MatRef<'_, T>,
    kept: &[usize],
    params: &HdWgcnaParams,
    selected_power: u32,
) -> Result<HdWgcnaResult<T>, MethodsErrors> {
    let subset = Mat::from_fn(expr.nrows(), kept.len(), |sample, index| {
        expr[(sample, kept[index])]
    });
    let mut result = build_network(subset.as_ref(), params, selected_power)?;
    let mut labels = vec![0; expr.ncols()];
    let mut kme = Mat::<T>::zeros(expr.ncols(), result.kme.ncols());
    for (index, &gene) in kept.iter().enumerate() {
        labels[gene] = result.module_labels[index];
        for module in 0..kme.ncols() {
            kme[(gene, module)] = result.kme[(index, module)];
        }
    }
    result.module_labels = labels;
    result.kme = kme;
    Ok(result)
}

/// Builds the network on a matrix whose genes are all eligible.
///
/// Correlation, adjacency, TOM, dissimilarity, average linkage, tree cut,
/// trimming and the iterative merge, in that order. The correlation buffer is
/// turned into the adjacency in place, and each large matrix is dropped as soon
/// as the next stage no longer needs it.
///
/// ### Params
///
/// * `expr` - Samples x eligible genes
/// * `params` - Network parameters; `soft_power` is not read
/// * `selected_power` - Soft-thresholding power to build with
///
/// ### Returns
///
/// Labels, eigengenes and kME for the given genes; `power_fits` is left empty.
fn build_network<T: BixverseFloat + std::iter::Sum>(
    expr: MatRef<'_, T>,
    params: &HdWgcnaParams,
    selected_power: u32,
) -> Result<HdWgcnaResult<T>, MethodsErrors> {
    let n_genes = expr.ncols();
    let mut adjacency_matrix = correlation_matrix(expr, params.network_correlation);
    adjacency_matrix
        .par_col_iter_mut()
        .enumerate()
        .for_each(|(j, mut column)| {
            for i in 0..column.nrows() {
                column[i] = if i == j {
                    T::zero()
                } else {
                    adjacency(column[i], selected_power, params.network_type)
                };
            }
        });

    // `signed` only changes the denominator for negative adjacency; a signed
    // network has none, so this equals R's TOMType = "signed".
    let tom = calc_tom(adjacency_matrix.as_ref(), false, TomType::Version1);
    drop(adjacency_matrix);
    let distances = tom_dissimilarity(tom.as_ref());
    drop(tom);

    let steps = linkage(&distances, n_genes, LinkageMethod::Average)?;
    let labels = dynamic_tree_cut_hybrid(
        &steps,
        n_genes,
        &distances,
        &TreeCutParams {
            cut_height: Some(params.detect_cut_height),
            deep_split: params.deep_split,
            min_cluster_size: params.min_module_size,
        },
    )?;
    drop(distances);
    let mut modules = module_gene_sets(&labels, array_max(&labels) + 1)?;
    modules.remove(0); // grey
    modules.sort_unstable_by_key(|genes| genes[0]);
    let modules = trim_modules(expr, modules, params)?;
    let (modules, module_eigengenes) = merge_modules(expr, modules, params.merge_cut_height)?;

    let module_labels = module_labels(n_genes, &modules);
    let kme = kme_matrix(expr, module_eigengenes.as_ref())?;

    Ok(HdWgcnaResult {
        selected_power,
        power_fits: Vec::new(),
        module_labels,
        module_eigengenes,
        kme,
    })
}

/// Condensed `1 - TOM`, clamped to `[0, 1]`; a pair whose overlap is not finite
/// gets the largest distance.
///
/// ### Params
///
/// * `tom` - Symmetric genes x genes overlap
///
/// ### Returns
///
/// The pairs `(i, j)`, `i < j`, in row order, as [`linkage`] takes them.
fn tom_dissimilarity<T: BixverseFloat>(tom: MatRef<'_, T>) -> Vec<T> {
    let n = tom.ncols();
    // filled in place: collecting from rayon would hold the values twice
    let mut distances = vec![T::one(); n * (n - 1) / 2];
    let mut rows = Vec::with_capacity(n - 1);
    let mut rest = distances.as_mut_slice();
    for i in 0..n - 1 {
        let (row, tail) = rest.split_at_mut(n - 1 - i);
        rows.push((i, row));
        rest = tail;
    }
    rows.into_par_iter().for_each(|(i, row)| {
        // symmetric, so column `i` stands in for row `i`
        let overlaps = tom.col(i).subrows(i + 1, n - 1 - i);
        for (distance, &overlap) in row.iter_mut().zip(overlaps.iter()) {
            let d = T::one() - overlap;
            if d.is_finite() {
                *distance = d.clamp(T::zero(), T::one());
            }
        }
    });
    distances
}

/// WGCNA's module trimming. A module is deleted when fewer than
/// `min_module_size / 3` genes (a real-valued bound) have kME above 0.5;
/// otherwise genes with kME below 0.2 are removed and the module is deleted if
/// fewer than `min_module_size` genes remain. kME is taken against the
/// untrimmed eigengene, and is absolute only for unsigned networks.
///
/// ### Params
///
/// * `expr` - Samples x genes
/// * `modules` - Gene indices of every module
/// * `params` - Network parameters; `min_module_size` and `network_type` are
///   read
///
/// ### Returns
///
/// The surviving modules with their trimmed gene lists.
fn trim_modules<T: BixverseFloat>(
    expr: MatRef<'_, T>,
    modules: Vec<Vec<usize>>,
    params: &HdWgcnaParams,
) -> Result<Vec<Vec<usize>>, MethodsErrors> {
    let kme = kme_matrix(expr, module_eigengenes(expr, &modules)?.as_ref())?;
    let unsigned = params.network_type == NetworkType::Unsigned;
    let min_core_size = params.min_module_size as f64 / MIN_CORE_SIZE_DIVISOR;
    Ok(modules
        .into_iter()
        .enumerate()
        .filter_map(|(module, genes)| {
            let strength = |gene: usize| {
                let value = kme[(gene, module)].to_f64().unwrap();
                if unsigned { value.abs() } else { value }
            };
            let core = genes
                .iter()
                .filter(|&&gene| strength(gene) > MIN_CORE_KME)
                .count();
            if (core as f64) < min_core_size {
                return None;
            }
            let n_genes = genes.len();
            let kept: Vec<_> = genes
                .into_iter()
                .filter(|&gene| strength(gene) >= MIN_KME_TO_STAY)
                .collect();
            // WGCNA re-checks the size only when genes were removed.
            (kept.len() == n_genes || kept.len() >= params.min_module_size).then_some(kept)
        })
        .collect())
}

/// The eigengene of one module: the first left singular vector of its
/// standardised expression.
///
/// The SVD runs in `f64` whatever `T` is: it goes through the cross-product,
/// which squares the condition number. Unit norm, as WGCNA's `moduleEigengenes`
/// returns it; its sign is fixed against the mean of the standardised module
/// expression.
///
/// ### Params
///
/// * `expr` - Samples x genes
/// * `genes` - Gene indices of the module
///
/// ### Returns
///
/// One value per sample.
fn module_eigengene<T: BixverseFloat>(
    expr: MatRef<'_, T>,
    genes: &[usize],
) -> Result<Vec<T>, MethodsErrors> {
    let n_samples = expr.nrows();
    let module_expr = Mat::from_fn(n_samples, genes.len(), |sample, index| {
        expr[(sample, genes[index])].to_f64().unwrap()
    });
    let standardised = scale_matrix_col(&module_expr.as_ref(), true);
    let decomposition = dense_covariance_svd(standardised.as_ref(), 1)?;
    let mut eigengene: Vec<f64> = (0..n_samples)
        .map(|sample| decomposition.u[(sample, 0)])
        .collect();
    let mean_expression = col_means(standardised.as_ref().transpose());
    if pearson_correlation(&eigengene, &mean_expression).unwrap_or(0.0) < 0.0 {
        eigengene.iter_mut().for_each(|value| *value = -*value);
    }
    Ok(eigengene
        .into_iter()
        .map(|value| T::from_f64(value).unwrap())
        .collect())
}

/// Eigengenes of every module, one SVD per module, in parallel over modules.
///
/// ### Params
///
/// * `expr` - Samples x genes
/// * `modules` - Gene indices of every module
///
/// ### Returns
///
/// Samples x modules.
fn module_eigengenes<T: BixverseFloat>(
    expr: MatRef<'_, T>,
    modules: &[Vec<usize>],
) -> Result<Mat<T>, MethodsErrors> {
    let eigengenes: Vec<Vec<T>> = modules
        .par_iter()
        .map(|genes| module_eigengene(expr, genes))
        .collect::<Result<_, _>>()?;
    Ok(Mat::from_fn(
        expr.nrows(),
        modules.len(),
        |sample, module| eigengenes[module][sample],
    ))
}

/// WGCNA's iterative module merge: merge modules whose eigengene dissimilarity
/// is at most `cut_height`, recompute the eigengenes, and repeat until nothing
/// merges.
///
/// ### Params
///
/// * `expr` - Samples x genes
/// * `modules` - Gene indices of every module
/// * `cut_height` - Eigengene dissimilarity up to which modules merge
///
/// ### Returns
///
/// The merged modules and their eigengenes.
fn merge_modules<T: BixverseFloat>(
    expr: MatRef<'_, T>,
    mut modules: Vec<Vec<usize>>,
    cut_height: f64,
) -> Result<(Vec<Vec<usize>>, Mat<T>), MethodsErrors> {
    loop {
        let eigengenes = module_eigengenes(expr, &modules)?;
        if modules.len() < 2 {
            return Ok((modules, eigengenes));
        }
        let merged = merge_modules_once(&modules, eigengenes.as_ref(), cut_height)?;
        if merged.len() == modules.len() {
            return Ok((modules, eigengenes));
        }
        modules = merged;
    }
}

/// One merge round: average linkage on `1 - cor` of the eigengenes, cut at
/// `merge_cut_height`.
///
/// ### Params
///
/// * `modules` - Gene indices of every module
/// * `eigengenes` - Samples x modules
/// * `merge_cut_height` - Eigengene dissimilarity up to which modules merge
///
/// ### Returns
///
/// The modules after one round, each sorted by gene index and ordered by first
/// gene.
fn merge_modules_once<T: BixverseFloat>(
    modules: &[Vec<usize>],
    eigengenes: MatRef<'_, T>,
    merge_cut_height: f64,
) -> Result<Vec<Vec<usize>>, MethodsErrors> {
    let steps = eigengene_linkage(eigengenes)?;
    let n_modules = modules.len();
    let mut sets = UnionFind::new(n_modules);
    let mut first_leaf: Vec<_> = (0..(2 * n_modules - 1))
        .map(|node| if node < n_modules { node } else { 0 })
        .collect();
    for (index, step) in steps.iter().enumerate() {
        let left = first_leaf[step.left];
        let right = first_leaf[step.right];
        first_leaf[n_modules + index] = left.min(right);
        if step.distance.to_f64().unwrap() <= merge_cut_height {
            sets.union(left as u32, right as u32);
        }
    }

    let mut merged = FxHashMap::<u32, Vec<usize>>::default();
    for (module_index, genes) in modules.iter().enumerate() {
        let root = sets.find(module_index as u32);
        merged.entry(root).or_default().extend_from_slice(genes);
    }
    let mut result: Vec<_> = merged.into_values().collect();
    for genes in &mut result {
        genes.sort_unstable();
    }
    result.sort_by_key(|genes| genes[0]);
    Ok(result)
}

/// Module label of every gene.
///
/// ### Params
///
/// * `n_genes` - Number of genes
/// * `modules` - Gene indices of every module
///
/// ### Returns
///
/// Label `k + 1` for the genes of module `k`, zero (grey) for the rest.
fn module_labels(n_genes: usize, modules: &[Vec<usize>]) -> Vec<usize> {
    let mut labels = vec![0; n_genes];
    for (module_index, genes) in modules.iter().enumerate() {
        for &gene in genes {
            labels[gene] = module_index + 1;
        }
    }
    labels
}

//////////
// Main //
//////////

/// Evaluate scale-free fit and mean connectivity at each candidate power.
///
/// `expr` has samples in rows and genes in columns. Adjacency diagonals are
/// excluded from connectivity. Constant genes stay in every summary with zero
/// connectivity. The correlation matrix is built once; each gene's connectivity
/// at every power is then summed in parallel over genes, in gene order, so the
/// result does not depend on the thread count.
///
/// ### Params
///
/// * `expr` - Samples x genes, finite values only
/// * `powers` - Soft-thresholding powers to evaluate, each at least one
/// * `network_type` - Adjacency transformation
/// * `correlation` - Gene-pair correlation method
///
/// ### Returns
///
/// One [`PowerFit`] per requested power, in the order requested.
pub fn test_soft_powers<T: BixverseFloat>(
    expr: MatRef<'_, T>,
    powers: &[u32],
    network_type: NetworkType,
    correlation: CorrelationMethod,
) -> Result<Vec<PowerFit>, MethodsErrors> {
    validate_expression(expr)?;
    validate_powers(powers)?;

    let correlations = correlation_matrix(expr, correlation);
    let n_genes = expr.ncols();
    // WGCNA's pickSoftThreshold keeps constant genes in every summary but their
    // correlation is NA, which adds no adjacency (not the 0.5^power a zero
    // signed correlation would give).
    let constant: Vec<bool> = (0..n_genes)
        .map(|gene| (1..expr.nrows()).all(|s| expr[(s, gene)] == expr[(0, gene)]))
        .collect();

    // `correlations` is symmetric, so column `i` stands in for row `i` and the
    // reads are contiguous.
    let connectivity_by_gene: Vec<Vec<f64>> = (0..n_genes)
        .into_par_iter()
        .map(|i| {
            powers
                .iter()
                .map(|&power| {
                    if constant[i] {
                        return 0.0;
                    }
                    (0..n_genes)
                        .filter(|&j| j != i && !constant[j])
                        .fold(0.0, |sum, j| {
                            sum + adjacency(correlations[(j, i)], power, network_type)
                                .to_f64()
                                .unwrap()
                        })
                })
                .collect()
        })
        .collect();

    Ok(powers
        .iter()
        .enumerate()
        .map(|(index, &power)| {
            let connectivity: Vec<f64> = connectivity_by_gene.iter().map(|k| k[index]).collect();
            let (scale_free_fit_r_squared, slope) = scale_free_fit(&connectivity);
            PowerFit {
                power,
                scale_free_fit_r_squared,
                slope,
                mean_connectivity: connectivity.iter().sum::<f64>() / n_genes as f64,
                median_connectivity: median(&connectivity)
                    .expect("at least two genes are validated"),
                max_connectivity: array_max(&connectivity),
            }
        })
        .collect())
}

/// Lowest power above `min_power` whose scale-free fit reaches
/// `scale_free_fit_cut`.
///
/// hdWGCNA's rule in `ConstructNetwork`: `subset(SFT.R.sq >= cut & Power >
/// min_power)`, then the minimum. When nothing qualifies R takes `min()` of an
/// empty vector (`Inf`, with a warning), prints "Using soft_power = Inf" and
/// `WGCNA::blockwiseConsensusModules` stops with "power must be between 1 and
/// 50"; this errors at the selection instead, naming the best fit reached above
/// `min_power`.
///
/// ### Params
///
/// * `fits` - Power table from [`test_soft_powers`]
/// * `min_power` - Powers at or below this are never selected
/// * `scale_free_fit_cut` - Minimum scale-free fit R² accepted
///
/// ### Returns
///
/// The selected power, or an error naming the best fit reached when none
/// qualifies.
pub fn select_power(
    fits: &[PowerFit],
    min_power: u32,
    scale_free_fit_cut: f64,
) -> Result<u32, MethodsErrors> {
    let eligible = || fits.iter().filter(|fit| fit.power > min_power);
    eligible()
        .filter(|fit| fit.scale_free_fit_r_squared >= scale_free_fit_cut)
        .map(|fit| fit.power)
        .min()
        .ok_or_else(|| {
            let best = eligible()
                .filter(|fit| !fit.scale_free_fit_r_squared.is_nan())
                .fold(None::<&PowerFit>, |best, fit| match best {
                    Some(b) if b.scale_free_fit_r_squared >= fit.scale_free_fit_r_squared => best,
                    _ => Some(fit),
                });
            let reached = best.map_or_else(
                || format!("no power above {min_power} was evaluated"),
                |b| {
                    format!(
                        "the best fit reached was R2 {:.3} at power {}",
                        b.scale_free_fit_r_squared, b.power
                    )
                },
            );
            CoreErrors::InvalidArgument(format!(
                "hdWGCNA found no power above {min_power} with a scale-free fit R2 of at least \
                 {scale_free_fit_cut}; {reached}"
            ))
            .into()
        })
}

/// Construct a one-block gene network and summarise its retained modules.
///
/// Follows hdWGCNA's call to WGCNA's single-set `blockwiseConsensusModules`:
/// eligible genes (see [`eligible_genes`]) are clustered on TOM v1
/// dissimilarity with average linkage, cut with the hybrid tree cut, trimmed by
/// kME (`minCoreKME = 0.5`, `minCoreKMESize = min_module_size / 3`,
/// `minKMEtoStay = 0.2`), then merged by eigengene dissimilarity. Ineligible
/// and trimmed genes receive label zero and, if ineligible, a zero kME row.
///
/// WGCNA's consensus kME reassignment (`reassignThresholdPS`) is not ported: at
/// every threshold up to 1, including hdWGCNA's default `1e-4`, it cannot move
/// a gene (a candidate scores higher in another module, so its log-p difference
/// is at least 0 and never below `log(threshold)`). The trimming kME is Pearson
/// for every `network_correlation`, which matches WGCNA only for `corType =
/// "pearson"`, hdWGCNA's default.
///
/// ### Params
///
/// * `expr` - Samples x genes, finite values only
/// * `params` - Network parameters
///
/// ### Returns
///
/// Labels, eigengenes and kME for every gene, with the power table when the
/// power was selected.
pub fn construct_network<T: BixverseFloat + std::iter::Sum>(
    expr: MatRef<'_, T>,
    params: &HdWgcnaParams,
) -> Result<HdWgcnaResult<T>, MethodsErrors> {
    validate_expression(expr)?;
    validate_params(params)?;

    let kept = eligible_genes(expr);
    if expr.nrows() < MIN_NETWORK_SAMPLES || kept.len() < MIN_NETWORK_GENES {
        return Err(CoreErrors::InvalidArgument(
            "hdWGCNA needs at least four samples and four genes with non-constant expression"
                .to_owned(),
        )
        .into());
    }
    // The power is chosen on the whole matrix, as hdWGCNA's TestSoftPowers sees
    // datExpr before WGCNA drops constant genes.
    let (selected_power, power_fits) = resolve_soft_power(expr, params)?;
    let mut result = if kept.len() == expr.ncols() {
        build_network(expr, params, selected_power)?
    } else {
        build_filtered_network(expr, &kept, params, selected_power)?
    };
    result.power_fits = power_fits;
    Ok(result)
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    /// Identical genes all reach the maximum connectivity and give no
    /// scale-free fit.
    #[test]
    fn test_soft_powers_reports_uniform_connectivity() {
        let expression = Mat::from_fn(4, 4, |i, _| (i + 1) as f64);
        let fits = test_soft_powers(
            expression.as_ref(),
            &[1],
            NetworkType::Signed,
            CorrelationMethod::Pearson,
        )
        .unwrap();

        assert_eq!(fits.len(), 1);
        assert_eq!(fits[0].power, 1);
        assert!((fits[0].mean_connectivity - 3.0).abs() < 1e-12);
        assert_eq!(fits[0].scale_free_fit_r_squared, 0.0);
        assert_eq!(fits[0].slope, 0.0);
    }

    /// An empty connectivity bin stays in the fit, as in `scaleFreeFitIndex`.
    #[test]
    fn test_scale_free_fit_keeps_empty_bins_like_scale_free_fit_index() {
        let mut connectivity = Vec::new();
        for (degree, count) in [
            (1.0, 100),
            (2.0, 25),
            (3.0, 11),
            (4.0, 6),
            (5.0, 4),
            (6.0, 3),
            (7.0, 2),
            (8.0, 2),
            (9.0, 1),
        ] {
            connectivity.extend(std::iter::repeat_n(degree, count));
        }

        let (r_squared, slope) = scale_free_fit(&connectivity);

        // Nine integer degrees in ten bins leave one empty bin that
        // scaleFreeFitIndex keeps (R: Rsquared.SFT 0.125942998607081, slope.SFT
        // -2.95184217914314).
        assert!((r_squared - 0.12594299860708094).abs() < 1e-12);
        assert!((slope + 2.951842179143143).abs() < 1e-12);
    }

    /// Each network type treats an anti-correlated pair its own way.
    #[test]
    fn test_soft_powers_applies_network_type_transform() {
        let expression = Mat::from_fn(4, 2, |i, j| if j == 0 { i as f64 } else { (3 - i) as f64 });
        let fits = [
            NetworkType::Signed,
            NetworkType::Unsigned,
            NetworkType::SignedHybrid,
        ]
        .map(|network_type| {
            test_soft_powers(
                expression.as_ref(),
                &[1],
                network_type,
                CorrelationMethod::Pearson,
            )
            .unwrap()[0]
                .mean_connectivity
        });

        assert_eq!(fits[0], 0.0);
        assert!((fits[1] - 1.0).abs() < 1e-12);
        assert_eq!(fits[2], 0.0);
    }

    /// The table follows the order of the requested powers.
    #[test]
    fn test_soft_powers_preserves_requested_power_order() {
        let expression = Mat::from_fn(4, 3, |i, _| (i + 1) as f64);
        let fits = test_soft_powers(
            expression.as_ref(),
            &[2, 1],
            NetworkType::Signed,
            CorrelationMethod::Pearson,
        )
        .unwrap();

        assert_eq!(fits.iter().map(|fit| fit.power).collect::<Vec<_>>(), [2, 1]);
    }

    /// One outlier flips the sign of Pearson but not of bicor.
    #[test]
    fn test_bicor_resists_an_outlier_that_reverses_pearson() {
        let x: Vec<_> = (0..100).map(f64::from).chain([10_000.0]).collect();
        let y: Vec<_> = (1..=100).map(f64::from).chain([-10_000.0]).collect();
        let expression = Mat::from_fn(x.len(), 2, |i, j| if j == 0 { x[i] } else { y[i] });
        let pearson = correlation_matrix(expression.as_ref(), CorrelationMethod::Pearson);
        let bicor = correlation_matrix(expression.as_ref(), CorrelationMethod::Bicor);

        assert!(pearson[(0, 1)] < 0.0);
        assert!(bicor[(0, 1)] > 0.99);
    }

    /// A constant gene adds no adjacency.
    #[test]
    fn test_soft_powers_constant_gene_has_zero_connectivity() {
        let expression = Mat::from_fn(4, 2, |i, j| if j == 0 { 5.0 } else { i as f64 });
        let fits = test_soft_powers(
            expression.as_ref(),
            &[1],
            NetworkType::Unsigned,
            CorrelationMethod::Pearson,
        )
        .unwrap();

        assert_eq!(fits[0].mean_connectivity, 0.0);
        assert_eq!(fits[0].scale_free_fit_r_squared, 0.0);
    }

    /// A NaN in the expression is an error.
    #[test]
    fn test_soft_powers_rejects_nonfinite_expression() {
        let expression = Mat::from_fn(
            3,
            2,
            |i, j| {
                if i == 1 && j == 1 { f64::NAN } else { i as f64 }
            },
        );

        assert!(
            test_soft_powers(
                expression.as_ref(),
                &[1],
                NetworkType::Signed,
                CorrelationMethod::Pearson,
            )
            .is_err()
        );
    }

    /// Too few samples or genes is an error.
    #[test]
    fn test_soft_powers_requires_three_samples_and_two_genes() {
        let too_few_samples = Mat::from_fn(2, 2, |i, j| (i + j) as f64);
        let too_few_genes = Mat::from_fn(3, 1, |i, _| i as f64);

        assert!(
            test_soft_powers(
                too_few_samples.as_ref(),
                &[1],
                NetworkType::Signed,
                CorrelationMethod::Pearson,
            )
            .is_err()
        );
        assert!(
            test_soft_powers(
                too_few_genes.as_ref(),
                &[1],
                NetworkType::Signed,
                CorrelationMethod::Pearson,
            )
            .is_err()
        );
    }

    /// An empty power list or a zero power is an error.
    #[test]
    fn test_soft_powers_rejects_empty_and_zero_powers() {
        let expression = Mat::from_fn(3, 2, |i, j| (i + j) as f64);

        assert!(
            test_soft_powers(
                expression.as_ref(),
                &[],
                NetworkType::Signed,
                CorrelationMethod::Pearson,
            )
            .is_err()
        );
        assert!(
            test_soft_powers(
                expression.as_ref(),
                &[0],
                NetworkType::Signed,
                CorrelationMethod::Pearson,
            )
            .is_err()
        );
    }

    /// Selection takes the lowest qualifying power strictly above the minimum.
    #[test]
    fn test_auto_power_selects_lowest_qualifying_power_above_minimum() {
        let fits = [
            PowerFit {
                power: 3,
                scale_free_fit_r_squared: 0.9,
                slope: -1.0,
                mean_connectivity: 2.0,
                median_connectivity: 2.0,
                max_connectivity: 2.0,
            },
            PowerFit {
                power: 4,
                scale_free_fit_r_squared: 0.79,
                slope: -1.0,
                mean_connectivity: 1.5,
                median_connectivity: 1.5,
                max_connectivity: 1.5,
            },
            PowerFit {
                power: 6,
                scale_free_fit_r_squared: 0.8,
                slope: -1.0,
                mean_connectivity: 1.0,
                median_connectivity: 1.0,
                max_connectivity: 1.0,
            },
            PowerFit {
                power: 8,
                scale_free_fit_r_squared: 0.9,
                slope: -1.0,
                mean_connectivity: 0.5,
                median_connectivity: 0.5,
                max_connectivity: 0.5,
            },
        ];

        assert_eq!(select_power(&fits, 3, 0.8).unwrap(), 6);
    }

    /// The error names the best fit reached above the minimum power.
    #[test]
    fn test_auto_power_errors_when_no_candidate_meets_fit_cutoff() {
        let fit = |power, r2| PowerFit {
            power,
            scale_free_fit_r_squared: r2,
            slope: -1.0,
            mean_connectivity: 1.5,
            median_connectivity: 1.5,
            max_connectivity: 1.5,
        };
        // power 3 is not above the minimum, so its R2 of 0.95 must not count as
        // reached
        let fits = [fit(3, 0.95), fit(4, 0.79), fit(5, 0.6), fit(6, f64::NAN)];

        let message = select_power(&fits, 3, 0.8).unwrap_err().to_string();
        assert!(message.contains("R2 0.790 at power 4"), "{message}");
        let message = select_power(&fits[..1], 3, 0.8).unwrap_err().to_string();
        assert!(
            message.contains("no power above 3 was evaluated"),
            "{message}"
        );
        // the minimum is exclusive, as in `Power > min_power`
        assert_eq!(select_power(&fits, 2, 0.8).unwrap(), 3);
    }

    /// A fixed power outside 1 to 50 is an error.
    #[test]
    fn test_fixed_power_above_fifty_is_rejected_like_wgcna() {
        // WGCNA: "power must be between 1 and 50."
        let expression = two_block_expression();
        let with = |power| HdWgcnaParams {
            soft_power: SoftPower::Fixed(power),
            min_module_size: 2,
            ..HdWgcnaParams::default()
        };
        for power in [0, 51, u32::MAX] {
            let message = construct_network(expression.as_ref(), &with(power))
                .unwrap_err()
                .to_string();
            assert!(message.contains("between 1 and 50"), "{power}: {message}");
        }
        for power in [1, 50] {
            assert_eq!(
                construct_network(expression.as_ref(), &with(power))
                    .unwrap()
                    .selected_power,
                power
            );
        }
    }

    /// An unreachable fit cut is an error.
    #[test]
    fn test_auto_power_without_a_qualifying_power_is_an_error_not_a_fallback() {
        // R would continue with power Inf and fail later; an unreachable cut
        // must not pick a power
        let expression = two_block_expression();
        let params = HdWgcnaParams {
            soft_power: SoftPower::Auto {
                scale_free_fit_cut: 1.0,
            },
            min_module_size: 2,
            ..HdWgcnaParams::default()
        };
        let message = construct_network(expression.as_ref(), &params)
            .unwrap_err()
            .to_string();
        assert!(message.contains("best fit reached"), "{message}");
    }

    /// Eight samples, three genes on a cosine and three on a sine: two
    /// perfectly separated blocks.
    ///
    /// ### Returns
    ///
    /// Samples x genes.
    fn two_block_expression() -> Mat<f64> {
        Mat::from_fn(8, 6, |i, j| {
            let angle = std::f64::consts::TAU * i as f64 / 8.0;
            if j < 3 { angle.cos() } else { angle.sin() }
        })
    }

    /// Two uncorrelated gene blocks come out as two modules.
    #[test]
    fn test_construct_network_separates_correlated_gene_blocks() {
        let expression = two_block_expression();
        let params = HdWgcnaParams {
            soft_power: SoftPower::Fixed(1),
            network_type: NetworkType::Unsigned,
            min_module_size: 2,
            merge_cut_height: 0.2,
            ..HdWgcnaParams::default()
        };
        let result = construct_network(expression.as_ref(), &params).unwrap();

        assert_eq!(result.selected_power, 1);
        assert!(
            result.module_labels[..3]
                .iter()
                .all(|label| *label == result.module_labels[0])
        );
        assert!(
            result.module_labels[3..]
                .iter()
                .all(|label| *label == result.module_labels[3])
        );
        assert_ne!(result.module_labels[0], result.module_labels[3]);
        assert!(result.module_labels.iter().all(|label| *label > 0));
        assert_eq!(result.module_eigengenes.nrows(), 8);
        assert_eq!(result.module_eigengenes.ncols(), 2);
        assert_eq!(result.kme.nrows(), 6);
        assert_eq!(result.kme.ncols(), 2);
        assert!(result.kme[(0, 0)] > 0.9);
        assert!(result.kme[(0, 1)].abs() < 0.1);
        assert!(result.power_fits.is_empty());
    }

    /// A constant gene is grey and does not shift the other genes.
    #[test]
    fn test_construct_network_excludes_constant_genes_and_keeps_alignment() {
        let base = two_block_expression();
        // A constant gene is spliced in at position 2, shifting later genes by
        // one.
        let expression = Mat::from_fn(8, 7, |i, j| match j {
            0..=1 => base[(i, j)],
            2 => 3.0,
            _ => base[(i, j - 1)],
        });
        let params = HdWgcnaParams {
            soft_power: SoftPower::Fixed(1),
            network_type: NetworkType::Unsigned,
            min_module_size: 2,
            merge_cut_height: 0.2,
            ..HdWgcnaParams::default()
        };
        let reference = construct_network(base.as_ref(), &params).unwrap();
        let result = construct_network(expression.as_ref(), &params).unwrap();

        let expected = [0, 1, 2, 3, 4, 5, 6].map(|j| match j {
            2 => 0,
            j => reference.module_labels[if j < 2 { j } else { j - 1 }],
        });
        assert_eq!(result.module_labels, expected);
        assert_eq!(result.kme.nrows(), 7);
        assert_eq!(result.kme[(2, 0)], 0.0);
        assert_eq!(result.kme[(3, 0)], reference.kme[(2, 0)]);
        assert_eq!(
            result.module_eigengenes.ncols(),
            reference.module_eigengenes.ncols()
        );
    }

    /// Modules below the minimum size leave every gene grey.
    #[test]
    fn test_construct_network_filters_undersized_modules_to_grey() {
        let expression = two_block_expression();
        let params = HdWgcnaParams {
            soft_power: SoftPower::Fixed(1),
            network_type: NetworkType::Unsigned,
            min_module_size: 5,
            ..HdWgcnaParams::default()
        };
        let result = construct_network(expression.as_ref(), &params).unwrap();

        assert_eq!(result.module_labels, vec![0; 6]);
        assert_eq!(result.module_eigengenes.nrows(), 8);
        assert_eq!(result.module_eigengenes.ncols(), 0);
        assert_eq!(result.kme.nrows(), 6);
        assert_eq!(result.kme.ncols(), 0);
    }

    /// A merge height of one merges both modules.
    #[test]
    fn test_construct_network_merges_modules_at_me_distance_cutoff() {
        let expression = two_block_expression();
        let params = HdWgcnaParams {
            soft_power: SoftPower::Fixed(1),
            network_type: NetworkType::Unsigned,
            min_module_size: 2,
            merge_cut_height: 1.0,
            ..HdWgcnaParams::default()
        };
        let result = construct_network(expression.as_ref(), &params).unwrap();

        assert!(result.module_labels.iter().all(|label| *label == 1));
        assert_eq!(result.module_eigengenes.ncols(), 1);
    }

    /// Eigengenes correlate positively with their genes and kME columns follow
    /// the labels.
    #[test]
    fn test_construct_network_orients_eigengene_and_aligns_kme() {
        let expression = two_block_expression();
        let params = HdWgcnaParams {
            soft_power: SoftPower::Fixed(1),
            network_type: NetworkType::Unsigned,
            min_module_size: 2,
            merge_cut_height: 0.2,
            ..HdWgcnaParams::default()
        };
        let result = construct_network(expression.as_ref(), &params).unwrap();
        let mean_expression: Vec<_> = (0..expression.nrows())
            .map(|sample| expression[(sample, 0)])
            .collect();
        let eigengene: Vec<_> = (0..result.module_eigengenes.nrows())
            .map(|sample| result.module_eigengenes[(sample, 0)])
            .collect();

        assert!(pearson_correlation(&mean_expression, &eigengene).unwrap() > 0.0);
        assert!(result.kme[(3, 1)] > 0.9);
    }

    /// Auto selection uses the bicor table whatever the network correlation.
    #[test]
    fn test_construct_network_selects_power_from_diagnostics() {
        let expression = two_block_expression();
        let params = HdWgcnaParams {
            soft_power: SoftPower::Auto {
                scale_free_fit_cut: -1.0,
            },
            network_type: NetworkType::Unsigned,
            network_correlation: CorrelationMethod::Pearson,
            min_module_size: 2,
            merge_cut_height: 0.2,
            ..HdWgcnaParams::default()
        };
        let result = construct_network(expression.as_ref(), &params).unwrap();

        // every candidate meets a cut of -1, so the answer is the first one
        // above the fixed minimum
        assert_eq!(result.selected_power, MIN_POWER + 1);
        assert_eq!(result.power_fits.len(), candidate_powers().len());
        // the table is bicor's although the network correlation is Pearson
        let bicor = test_soft_powers(
            expression.as_ref(),
            &candidate_powers(),
            NetworkType::Unsigned,
            CorrelationMethod::Bicor,
        )
        .unwrap();
        assert_eq!(result.power_fits, bicor);
    }

    /// Every out-of-range parameter is an error.
    #[test]
    fn test_construct_network_rejects_invalid_parameters() {
        let expression = two_block_expression();
        let invalid_params = [
            HdWgcnaParams {
                soft_power: SoftPower::Fixed(0),
                ..HdWgcnaParams::default()
            },
            HdWgcnaParams {
                min_module_size: 0,
                ..HdWgcnaParams::default()
            },
            HdWgcnaParams {
                deep_split: 5,
                ..HdWgcnaParams::default()
            },
            HdWgcnaParams {
                soft_power: SoftPower::Auto {
                    scale_free_fit_cut: f64::NAN,
                },
                ..HdWgcnaParams::default()
            },
            HdWgcnaParams {
                soft_power: SoftPower::Auto {
                    scale_free_fit_cut: 1.5,
                },
                ..HdWgcnaParams::default()
            },
            HdWgcnaParams {
                detect_cut_height: 1.01,
                ..HdWgcnaParams::default()
            },
            HdWgcnaParams {
                merge_cut_height: 1.01,
                ..HdWgcnaParams::default()
            },
        ];

        for params in invalid_params {
            assert!(construct_network(expression.as_ref(), &params).is_err());
        }
    }

    /// A merge height of exactly one is valid, anything above is not.
    #[test]
    fn test_construct_network_merge_cut_height_accepts_one_and_rejects_above() {
        let expression = two_block_expression();
        let params = |merge_cut_height| HdWgcnaParams {
            soft_power: SoftPower::Fixed(1),
            network_type: NetworkType::Unsigned,
            min_module_size: 2,
            merge_cut_height,
            ..HdWgcnaParams::default()
        };

        assert!(construct_network(expression.as_ref(), &params(1.0)).is_ok());
        assert!(construct_network(expression.as_ref(), &params(1.0 + f64::EPSILON)).is_err());
    }

    /// A single gene joining a branch below the cut stays in its module.
    #[test]
    fn test_construct_network_keeps_singleton_joining_basic_branch_below_cut() {
        let expression = Mat::from_fn(8, 11, |sample, gene| {
            let angle = std::f64::consts::TAU * sample as f64 / 8.0;
            let core = angle.cos();
            if gene < 10 {
                core
            } else {
                0.5 * core + 0.75_f64.sqrt() * angle.sin()
            }
        });
        let params = HdWgcnaParams {
            soft_power: SoftPower::Fixed(1),
            network_type: NetworkType::Unsigned,
            min_module_size: 10,
            ..HdWgcnaParams::default()
        };
        let result = construct_network(expression.as_ref(), &params).unwrap();

        assert_eq!(result.module_labels, vec![1; 11]);
    }
}

/// Parity against R WGCNA 1.74 (`dev/gen_hdwgcna_fixtures.R`). Each stage is
/// checked on its own so a mismatch points at one component.
#[cfg(test)]
mod oracle_parity {
    use super::*;
    use crate::methods::test_lcg::Lcg;

    #[allow(dead_code, clippy::excessive_precision, clippy::large_const_arrays)]
    mod fx {
        include!("../../tests/hdwgcna_fixtures/mod.rs");
    }

    /// Rebuilds the seeded planted-module matrix of
    /// `dev/gen_hdwgcna_fixtures.R`.
    ///
    /// ### Returns
    ///
    /// Samples x genes with three modules of `fx::SIZES`.
    fn planted_expression() -> Mat<f64> {
        let mut rng = Lcg(fx::LCG_SEED);
        let factors: Vec<Vec<f64>> = (0..3)
            .map(|_| (0..fx::N_SAMPLES).map(|_| rng.gauss()).collect())
            .collect();
        let n_genes: usize = fx::SIZES.iter().sum();
        let mut x = Mat::<f64>::zeros(fx::N_SAMPLES, n_genes);
        let mut gene = 0;
        for (module, &size) in fx::SIZES.iter().enumerate() {
            for _ in 0..size {
                let loading = 0.8 + 0.6 * rng.unif();
                for sample in 0..fx::N_SAMPLES {
                    x[(sample, gene)] = loading * factors[module][sample] + rng.gauss();
                }
                gene += 1;
            }
        }
        x
    }

    /// Gene indices of the planted modules of [`planted_expression`].
    ///
    /// ### Returns
    ///
    /// One index list per module.
    fn planted_modules() -> Vec<Vec<usize>> {
        let mut start = 0;
        fx::SIZES
            .iter()
            .map(|&size| {
                let genes = (start..start + size).collect();
                start += size;
                genes
            })
            .collect()
    }

    /// Asserts `actual` is within `tolerance` of the R value, relative above
    /// one and absolute below.
    ///
    /// ### Params
    ///
    /// * `actual` - Value computed here
    /// * `expected` - Value R returned
    /// * `tolerance` - Allowed difference, scaled by `max(|expected|, 1)`
    /// * `what` - Label for the failure message
    fn assert_close(actual: f64, expected: f64, tolerance: f64, what: &str) {
        let scale = expected.abs().max(1.0);
        assert!(
            (actual - expected).abs() <= tolerance * scale,
            "{what}: {actual:.17} vs R {expected:.17}"
        );
    }

    #[allow(dead_code, clippy::excessive_precision, clippy::large_const_arrays)]
    mod trimming_fx {
        include!("../../tests/hdwgcna_trimming_fixtures/mod.rs");
    }

    /// Rebuilds the seeded planted-module data of
    /// `dev/gen_hdwgcna_trimming_fixtures.R`.
    ///
    /// ### Params
    ///
    /// * `seed` - Seed of the generator
    /// * `n_samples` - Number of samples
    /// * `sizes` - Genes per planted module
    /// * `lo` - Smallest factor loading
    /// * `hi` - Upper bound of the factor loading
    /// * `n_noise` - Genes without a factor, appended last
    ///
    /// ### Returns
    ///
    /// Samples x genes.
    fn trimming_expression(
        (seed, n_samples, sizes, lo, hi, n_noise): (u64, usize, [usize; 3], f64, f64, usize),
    ) -> Mat<f64> {
        let mut rng = Lcg(seed);
        let factors: Vec<Vec<f64>> = sizes
            .iter()
            .map(|_| (0..n_samples).map(|_| rng.gauss()).collect())
            .collect();
        let mut x = Mat::<f64>::zeros(n_samples, sizes.iter().sum::<usize>() + n_noise);
        let mut gene = 0;
        for (module, &size) in sizes.iter().enumerate() {
            for _ in 0..size {
                let loading = lo + (hi - lo) * rng.unif();
                for sample in 0..n_samples {
                    x[(sample, gene)] = loading * factors[module][sample] + rng.gauss();
                }
                gene += 1;
            }
        }
        for _ in 0..n_noise {
            for sample in 0..n_samples {
                x[(sample, gene)] = rng.gauss();
            }
            gene += 1;
        }
        x
    }

    /// Asserts two labellings group the genes identically, whatever the label
    /// numbers.
    ///
    /// ### Params
    ///
    /// * `labels` - Labels computed here
    /// * `expected` - Labels R returned
    fn assert_same_partition(labels: &[usize], expected: &[u8]) {
        assert_eq!(labels.len(), expected.len());
        for a in 0..labels.len() {
            for b in 0..labels.len() {
                assert_eq!(labels[a] == labels[b], expected[a] == expected[b]);
            }
        }
    }

    /// Builds one trimming scenario, runs the network and checks the partition
    /// against R.
    ///
    /// ### Params
    ///
    /// * `spec` - Seed, samples, module sizes, loading range and noise genes of
    ///   the scenario
    /// * `trimmed` - R's labels after trimming
    ///
    /// ### Returns
    ///
    /// The labels computed here.
    fn trimming_case(
        spec: (u64, usize, [usize; 3], f64, f64, usize),
        trimmed: &[u8],
    ) -> Vec<usize> {
        let x = trimming_expression(spec);
        let params = HdWgcnaParams {
            soft_power: SoftPower::Fixed(3),
            min_module_size: 12,
            merge_cut_height: 0.0,
            ..HdWgcnaParams::default()
        };
        let labels = construct_network(x.as_ref(), &params)
            .unwrap()
            .module_labels;
        assert_same_partition(&labels, trimmed);
        labels
    }

    /// kME trimming removes the same genes as WGCNA.
    #[test]
    fn test_trimming_removes_genes_like_wgcna() {
        let labels = trimming_case(
            (12, 40, [30, 24, 18], 0.15, 1.3, 12),
            &trimming_fx::A_TRIMMED,
        );
        assert_eq!(labels.iter().filter(|&&l| l > 0).max(), Some(&2));
    }

    /// kME trimming dissolves the same module as WGCNA.
    #[test]
    fn test_trimming_dissolves_module_like_wgcna() {
        let labels = trimming_case(
            (46, 36, [26, 20, 16], 0.05, 0.9, 10),
            &trimming_fx::B_TRIMMED,
        );
        assert_eq!(labels.iter().filter(|&&l| l > 0).max(), Some(&2));
    }

    /// The power table matches WGCNA for Pearson and bicor.
    #[test]
    fn test_power_table_matches_wgcna() {
        let x = planted_expression();
        let powers = [1, 2, 3, 6, 10];
        for (method, r2, slope, mean, median, max) in [
            (
                CorrelationMethod::Pearson,
                &fx::COR_R2,
                &fx::COR_SLOPE,
                &fx::COR_MEAN_K,
                &fx::COR_MEDIAN_K,
                &fx::COR_MAX_K,
            ),
            (
                CorrelationMethod::Bicor,
                &fx::BICOR_R2,
                &fx::BICOR_SLOPE,
                &fx::BICOR_MEAN_K,
                &fx::BICOR_MEDIAN_K,
                &fx::BICOR_MAX_K,
            ),
        ] {
            let fits = test_soft_powers(x.as_ref(), &powers, NetworkType::Signed, method).unwrap();
            for (i, fit) in fits.iter().enumerate() {
                assert_close(fit.scale_free_fit_r_squared, r2[i], 1e-9, "R2");
                assert_close(fit.slope, slope[i], 1e-9, "slope");
                assert_close(fit.mean_connectivity, mean[i], 1e-10, "mean k");
                assert_close(fit.median_connectivity, median[i], 1e-10, "median k");
                assert_close(fit.max_connectivity, max[i], 1e-10, "max k");
            }
        }
    }

    #[allow(dead_code, clippy::excessive_precision, clippy::large_const_arrays)]
    mod softpower_fx {
        include!("../../tests/hdwgcna_softpower_fixtures/mod.rs");
    }

    /// Rebuilds the seeded matrix of `dev/gen_hdwgcna_softpower_fixtures.R`:
    /// one factor on 25 of 40 genes, three constant genes and one zero-MAD
    /// gene.
    ///
    /// ### Returns
    ///
    /// Samples x genes.
    fn softpower_expression() -> Mat<f64> {
        let (ns, ng) = (30, 40);
        let mut rng = Lcg(99);
        let factor: Vec<f64> = (0..ns).map(|_| rng.gauss()).collect();
        let mut x = Mat::<f64>::zeros(ns, ng + 4);
        for g in 0..ng {
            for s in 0..ns {
                x[(s, g)] = if g < 25 { 0.8 * factor[s] } else { 0.0 } + rng.gauss();
            }
        }
        for s in 0..ns {
            x[(s, ng)] = 5.0;
            x[(s, ng + 1)] = 5.0;
            x[(s, ng + 2)] = 2.0;
        }
        let tail = rng.gauss();
        for s in 0..ns {
            x[(s, ng + 3)] = match s {
                0..20 => 0.0,
                _ => tail + (s - 19) as f64 * 0.3,
            };
        }
        x
    }

    /// The power table matches WGCNA with constant and zero-MAD genes.
    #[test]
    fn test_power_table_with_constant_genes_matches_wgcna() {
        let x = softpower_expression();
        for (method, r2, slope, mean, median, max) in [
            (
                CorrelationMethod::Pearson,
                &softpower_fx::COR_R2,
                &softpower_fx::COR_SLOPE,
                &softpower_fx::COR_MEAN_K,
                &softpower_fx::COR_MEDIAN_K,
                &softpower_fx::COR_MAX_K,
            ),
            (
                CorrelationMethod::Bicor,
                &softpower_fx::BICOR_R2,
                &softpower_fx::BICOR_SLOPE,
                &softpower_fx::BICOR_MEAN_K,
                &softpower_fx::BICOR_MEDIAN_K,
                &softpower_fx::BICOR_MAX_K,
            ),
        ] {
            let fits = test_soft_powers(x.as_ref(), &[1, 2, 3, 6, 10], NetworkType::Signed, method)
                .unwrap();
            for (i, fit) in fits.iter().enumerate() {
                assert_close(fit.scale_free_fit_r_squared, r2[i], 1e-9, "R2");
                assert_close(fit.slope, slope[i], 1e-9, "slope");
                assert_close(fit.mean_connectivity, mean[i], 1e-10, "mean k");
                assert_close(fit.median_connectivity, median[i], 1e-10, "median k");
                assert_close(fit.max_connectivity, max[i], 1e-10, "max k");
            }
        }
    }

    /// Selection sees every gene, constant ones included.
    #[test]
    fn test_auto_power_is_selected_on_all_genes_like_hdwgcna() {
        // hdWGCNA runs TestSoftPowers on the whole datExpr; WGCNA drops
        // constant genes only afterwards.
        let x = softpower_expression();
        // bicor table on the fixture powers, whatever the network correlation;
        // the first power above the minimum that reaches the cut is 2 (R2
        // 0.151)
        let (power, fits) =
            pick_power(x.as_ref(), NetworkType::Signed, &[1, 2, 3, 6, 10], 0, 0.15).unwrap();
        assert_eq!(power, 2);
        assert_eq!(fits.len(), 5);
        assert_close(
            fits[4].scale_free_fit_r_squared,
            softpower_fx::BICOR_R2[4],
            1e-9,
            "R2",
        );
    }

    /// Bicor matches WGCNA with outliers and a zero-MAD column.
    #[test]
    fn test_bicor_with_outliers_and_zero_mad_matches_wgcna() {
        let mut rng = Lcg(fx::EDGE_SEED);
        let (ns, ng) = (fx::EDGE_N_SAMPLES, fx::EDGE_N_GENES);
        let base: Vec<f64> = (0..ns).map(|_| rng.gauss()).collect();
        let mut x = Mat::<f64>::zeros(ns, ng);
        for j in 0..ng {
            for s in 0..ns {
                let shared = if [0, 4, 5].contains(&j) {
                    1.2 * base[s]
                } else {
                    0.0
                };
                x[(s, j)] = rng.gauss() + shared;
            }
        }
        x[(2, 0)] += 15.0;
        x[(6, 1)] -= 12.0;
        x[(10, 2)] += 20.0;
        (0..20).for_each(|s| x[(s, 3)] = 1.0);
        let bicor = correlation_matrix(x.as_ref(), CorrelationMethod::Bicor);
        for j in 0..ng {
            for i in 0..ng {
                assert_close(
                    bicor[(i, j)],
                    fx::BICOR_EDGE_COLMAJOR[j * ng + i],
                    1e-10,
                    "bicor",
                );
            }
        }
    }

    /// TOM, linkage heights and tree cut match R stage by stage.
    #[test]
    fn test_tom_and_average_linkage_match_wgcna() {
        let x = planted_expression();
        let n = x.ncols();
        let correlation = column_pairwise_cor(&x.as_ref(), false);
        let adjacency_matrix = Mat::from_fn(n, n, |i, j| {
            if i == j {
                0.0
            } else {
                adjacency(correlation[(i, j)], fx::POWER, NetworkType::Signed)
            }
        });
        let tom = calc_tom(adjacency_matrix.as_ref(), false, TomType::Version1);
        let mut distances = Vec::new();
        let mut upper = fx::TOM_UPPER.iter();
        for j in 1..n {
            for i in 0..j {
                assert_close(tom[(i, j)], *upper.next().unwrap(), 1e-12, "TOM");
            }
        }
        for j in 0..n {
            for i in (j + 1)..n {
                distances.push(1.0 - tom[(j, i)]);
            }
        }
        let steps = linkage(&distances, n, LinkageMethod::Average).unwrap();
        let labels = dynamic_tree_cut_hybrid(
            &steps,
            n,
            &distances,
            &TreeCutParams {
                cut_height: Some(0.995),
                min_cluster_size: 10,
                deep_split: 4,
            },
        )
        .unwrap();
        assert_tom_cut_partition(&labels);

        // Heights, not merge order: tied distances may merge in a different
        // order.
        let mut heights: Vec<f64> = steps.iter().map(|step| step.distance).collect();
        heights.sort_by(f64::total_cmp);
        for (height, expected) in heights.iter().zip(fx::HCLUST_HEIGHTS_SORTED) {
            assert_close(*height, expected, 1e-12, "hclust height");
        }
    }

    /// The iterative merge matches `mergeCloseModules` from a fixed partition.
    #[test]
    #[allow(clippy::excessive_precision)]
    fn test_fixed_partition_iterative_merge_matches_wgcna() {
        // WGCNA 1.74 mergeCloseModules: the first merge exposes a second
        // only after PCA is recomputed. The correlated grey gene stays grey.
        let a = [1., 1., 1., 1., -1., -1., -1., -1.];
        let b = [1., 1., -1., -1., 1., 1., -1., -1.];
        let c = [1., -1., 1., -1., 1., -1., 1., -1.];
        let x = Mat::from_fn(8, 7, |i, j| match j {
            0 | 1 => 3. * a[i] + b[i],
            2 | 3 => 3. * a[i] - b[i],
            4 | 5 => 4. * a[i] + 3. * c[i],
            _ => a[i],
        });
        let initial = vec![vec![0, 1], vec![2, 3], vec![4, 5]];
        for (height, expected) in [(0.19, [1, 1, 2, 2, 3, 3, 0]), (0.21, [1, 1, 1, 1, 1, 1, 0])] {
            let (modules, eigengenes) = merge_modules(x.as_ref(), initial.clone(), height).unwrap();
            assert_eq!(module_labels(7, &modules), expected);
            if height == 0.21 {
                for (i, expected) in [
                    0.42116774826987713,
                    0.26947676674860432,
                    0.42116774826987691,
                    0.26947676674860421,
                    -0.26947676674860421,
                    -0.42116774826987691,
                    -0.26947676674860438,
                    -0.42116774826987702,
                ]
                .into_iter()
                .enumerate()
                {
                    assert_close(eigengenes[(i, 0)], expected, 1e-10, "merged eigengene");
                }
            }
        }
        let orthogonal = Mat::from_fn(8, 5, |i, j| if j == 2 || j == 3 { b[i] } else { a[i] });
        let (modules, _) =
            merge_modules(orthogonal.as_ref(), vec![vec![0, 1], vec![2, 3]], 1.0).unwrap();
        assert_eq!(module_labels(5, &modules), [1, 1, 1, 1, 0]);
    }

    /// Without merging the network gives R's tree cut.
    #[test]
    fn test_construct_network_matches_cut_only_oracle_without_merging() {
        let x = planted_expression();
        let result = construct_network(
            x.as_ref(),
            &HdWgcnaParams {
                soft_power: SoftPower::Fixed(fx::POWER),
                min_module_size: 10,
                merge_cut_height: 0.0,
                ..HdWgcnaParams::default()
            },
        )
        .unwrap();
        assert_tom_cut_partition(&result.module_labels);
    }

    /// Asserts `labels` match R's tree cut of the TOM, up to label numbering,
    /// grey genes included.
    ///
    /// ### Params
    ///
    /// * `labels` - Labels computed here
    fn assert_tom_cut_partition(labels: &[usize]) {
        assert_eq!(labels.len(), fx::TOM_CUT_LABELS.len());
        for (i, &label) in labels.iter().enumerate() {
            assert_eq!(label == 0, fx::TOM_CUT_LABELS[i] == 0, "grey gene {i}");
            for (j, &other) in labels[..i].iter().enumerate() {
                assert_eq!(
                    label == other,
                    fx::TOM_CUT_LABELS[i] == fx::TOM_CUT_LABELS[j],
                    "genes {i} and {j}"
                );
            }
        }
    }

    /// Eigengenes and kME match WGCNA for the planted labels.
    #[test]
    fn test_eigengenes_and_kme_match_wgcna_for_given_labels() {
        let x = planted_expression();
        let eigengenes = module_eigengenes(x.as_ref(), &planted_modules()).unwrap();
        for module in 0..3 {
            for sample in 0..fx::N_SAMPLES {
                assert_close(
                    eigengenes[(sample, module)],
                    fx::ME_COLMAJOR[module * fx::N_SAMPLES + sample],
                    1e-10,
                    "eigengene",
                );
            }
        }
        let n_genes = x.ncols();
        let kme = kme_matrix(x.as_ref(), eigengenes.as_ref()).unwrap();
        for module in 0..3 {
            for gene in 0..n_genes {
                assert_close(
                    kme[(gene, module)],
                    fx::KME_COLMAJOR[module * n_genes + gene],
                    1e-10,
                    "kME",
                );
            }
        }
    }

    /// The full network partition matches R's.
    #[test]
    fn test_construct_network_partition_matches_wgcna() {
        let x = planted_expression();
        let params = HdWgcnaParams {
            soft_power: SoftPower::Fixed(fx::POWER),
            min_module_size: 10,
            ..HdWgcnaParams::default()
        };
        let labels = construct_network(x.as_ref(), &params)
            .unwrap()
            .module_labels;
        // Partition equality up to label permutation.
        for a in 0..labels.len() {
            for b in 0..labels.len() {
                assert_eq!(
                    labels[a] == labels[b],
                    fx::NET_LABELS[a] == fx::NET_LABELS[b]
                );
            }
        }
    }
}
