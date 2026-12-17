//! Weighted gene co-expression network analysis for prepared expression matrices.

use bixverse_core::core::base::cors_similarity::{TomType, calc_tom, column_pairwise_cor};
use bixverse_core::core::math::pca_svd::dense_covariance_svd;
use bixverse_core::errors::CoreErrors;
use bixverse_core::ml::clustering::hierarchical::{LinkageMethod, linkage};

use super::dynamic_tree_cut::{TreeCutParams, dynamic_tree_cut_hybrid};
use faer::{Mat, MatRef};

use super::module_programmes::{column_statistics, kme_matrix};
use crate::errors::MethodsErrors;

/// Adjacency transformation applied to correlation values.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum NetworkType {
    /// Shift correlation to `[0, 1]` before raising it to the selected power.
    #[default]
    Signed,
    /// Raise absolute correlation to the selected power.
    Unsigned,
    /// Raise positive correlation to the selected power and discard negative values.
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

/// Scale-free topology and connectivity metrics for one soft-thresholding power.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PowerFit {
    /// Soft-thresholding power.
    pub power: u32,
    /// Coefficient of determination (unsigned) of log connectivity frequencies, as WGCNA reports it.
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
/// Auto-selection never returns a power at or below this value, as in hdWGCNA's `ConstructNetwork`.
const MIN_POWER: u32 = 3;

/// Largest power WGCNA accepts (`blockwiseConsensusModules`: "power must be between 1 and 50").
const MAX_POWER: u32 = 50;

/// Candidate powers of the auto-selection, hdWGCNA's `TestSoftPowers` default: 1 to 10, then 12 to 30 by 2.
fn candidate_powers() -> Vec<u32> {
    (1..=10).chain((12..=30).step_by(2)).collect()
}

/// How the soft-thresholding power is chosen.
///
/// `Auto` builds the power table with bicor on the whole expression matrix, whatever
/// `network_correlation` is: hdWGCNA's `TestSoftPowers` defaults to bicor while `ConstructNetwork`
/// defaults to Pearson, and selecting with Pearson moved the power on one of the five Zhou references
/// (7 instead of R's 8). The candidate range and the lower bound are fixed to R's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SoftPower {
    /// Lowest candidate power above 3 whose scale-free fit R² reaches `scale_free_fit_cut`.
    Auto {
        /// Minimum scale-free fit R² accepted, from -1 to 1.
        scale_free_fit_cut: f64,
    },
    /// Use this power directly, from 1 to 50 as WGCNA requires.
    Fixed(u32),
}

impl Default for SoftPower {
    fn default() -> Self {
        Self::Auto {
            scale_free_fit_cut: 0.8,
        }
    }
}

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
    /// Eigengene dissimilarity cutoff for merging modules, from 0 to 1 as in R's `mergeCloseModules`.
    pub merge_cut_height: f64,
}

impl Default for HdWgcnaParams {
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

/// Network result with labels, eigengenes and per-gene module membership.
#[derive(Debug, Clone)]
pub struct HdWgcnaResult {
    /// Selected soft-thresholding power.
    pub selected_power: u32,
    /// Power diagnostics; empty when an explicit power was supplied.
    pub power_fits: Vec<PowerFit>,
    /// Module ID per gene; zero denotes the grey module.
    pub module_labels: Vec<usize>,
    /// First principal component per module, samples by modules.
    pub module_eigengenes: Mat<f64>,
    /// Pearson correlation of each gene to each module eigengene, genes by modules.
    pub kme: Mat<f64>,
}

/// Evaluate scale-free fit and mean connectivity at each candidate power.
///
/// `expr` has samples in rows and genes in columns. Adjacency diagonals are
/// excluded from connectivity. Constant genes stay in every summary with zero connectivity.
pub fn test_soft_powers(
    expr: MatRef<'_, f64>,
    powers: &[u32],
    network_type: NetworkType,
    correlation: CorrelationMethod,
) -> Result<Vec<PowerFit>, MethodsErrors> {
    validate_expression(expr)?;
    validate_powers(powers)?;

    let correlations = correlation_matrix(expr, correlation);
    let n_genes = expr.ncols();
    // WGCNA's pickSoftThreshold keeps constant genes in every summary but their correlation is NA,
    // which adds no adjacency (not the 0.5^power a zero signed correlation would give).
    let constant: Vec<bool> = (0..n_genes)
        .map(|gene| (1..expr.nrows()).all(|s| expr[(s, gene)] == expr[(0, gene)]))
        .collect();
    let mut fits = Vec::with_capacity(powers.len());

    for &power in powers {
        let mut connectivity = vec![0.0; n_genes];
        for i in 0..n_genes {
            for j in 0..n_genes {
                if i != j && !constant[i] && !constant[j] {
                    connectivity[i] += adjacency(correlations[(i, j)], power, network_type);
                }
            }
        }

        let (scale_free_fit_r_squared, slope) = scale_free_fit(&connectivity);
        let mean_connectivity = connectivity.iter().sum::<f64>() / n_genes as f64;
        fits.push(PowerFit {
            power,
            scale_free_fit_r_squared,
            slope,
            mean_connectivity,
            median_connectivity: median(&connectivity),
            max_connectivity: connectivity
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max),
        });
    }

    Ok(fits)
}

fn validate_expression(expr: MatRef<'_, f64>) -> Result<(), MethodsErrors> {
    if expr.nrows() < 3 || expr.ncols() < 2 {
        return Err(CoreErrors::InvalidArgument(
            "hdWGCNA needs at least three samples and two genes".to_owned(),
        )
        .into());
    }
    if (0..expr.nrows()).any(|i| (0..expr.ncols()).any(|j| !expr[(i, j)].is_finite())) {
        return Err(CoreErrors::InvalidArgument(
            "hdWGCNA expression must contain only finite values".to_owned(),
        )
        .into());
    }
    Ok(())
}

fn validate_powers(powers: &[u32]) -> Result<(), MethodsErrors> {
    if powers.is_empty() || powers.contains(&0) {
        return Err(CoreErrors::InvalidArgument(
            "hdWGCNA powers must be non-empty and greater than zero".to_owned(),
        )
        .into());
    }
    Ok(())
}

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
    if params.deep_split > 4 {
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

fn correlation_matrix(expr: MatRef<'_, f64>, method: CorrelationMethod) -> Mat<f64> {
    let n_genes = expr.ncols();
    let mut result = match method {
        CorrelationMethod::Pearson => column_pairwise_cor(&expr, false),
        CorrelationMethod::Spearman => column_pairwise_cor(&expr, true),
        CorrelationMethod::Bicor => biweight_correlation_matrix(expr),
    };

    for i in 0..n_genes {
        result[(i, i)] = 1.0;
        for j in (i + 1)..n_genes {
            let value = result[(i, j)];
            let value = if value.is_finite() {
                value.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            result[(i, j)] = value;
            result[(j, i)] = value;
        }
    }

    result
}

/// Biweight midcorrelation (`maxPOutliers = 1`, as hdWGCNA calls it).
///
/// A column with zero MAD has no biweight scale, so it falls back to its own mean-centred
/// values while its partner keeps the biweight vector (WGCNA's `pearsonFallback = "individual"`,
/// confirmed against the R oracle). Two such columns therefore give plain Pearson.
fn biweight_correlation_matrix(expr: MatRef<'_, f64>) -> Mat<f64> {
    let n_samples = expr.nrows();
    let n_genes = expr.ncols();
    let columns: Vec<(Vec<f64>, f64)> = (0..n_genes)
        .map(|j| {
            let values: Vec<_> = (0..n_samples).map(|i| expr[(i, j)]).collect();
            let center = median(&values);
            let deviations: Vec<_> = values.iter().map(|value| (value - center).abs()).collect();
            let mad = median(&deviations);
            let vector: Vec<f64> = if mad == 0.0 {
                let mean = values.iter().sum::<f64>() / n_samples as f64;
                values.iter().map(|value| value - mean).collect()
            } else {
                values
                    .iter()
                    .map(|value| {
                        let u = (value - center) / (9.0 * mad);
                        if u.abs() < 1.0 {
                            (value - center) * (1.0 - u * u).powi(2)
                        } else {
                            0.0
                        }
                    })
                    .collect()
            };
            let norm = vector.iter().map(|value| value * value).sum::<f64>().sqrt();
            (vector, norm)
        })
        .collect();

    let mut result = Mat::<f64>::zeros(n_genes, n_genes);
    for i in 0..n_genes {
        result[(i, i)] = 1.0;
        for j in (i + 1)..n_genes {
            let (vx, nx) = &columns[i];
            let (vy, ny) = &columns[j];
            let value = vx.iter().zip(vy).map(|(a, b)| a * b).sum::<f64>() / (nx * ny);
            result[(i, j)] = value;
            result[(j, i)] = value;
        }
    }
    result
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        (sorted[middle - 1] + sorted[middle]) * 0.5
    } else {
        sorted[middle]
    }
}

fn adjacency(correlation: f64, power: u32, network_type: NetworkType) -> f64 {
    let base = match network_type {
        NetworkType::Signed => (correlation + 1.0) * 0.5,
        NetworkType::Unsigned => correlation.abs(),
        NetworkType::SignedHybrid => correlation.max(0.0),
    };
    base.powf(f64::from(power))
}

/// R-squared and slope of `log10(p + 1e-9)` on `log10(mean k)` over ten equal-width
/// connectivity bins, matching WGCNA's `scaleFreeFitIndex`.
///
/// Bin edges follow R's `cut(k, 10)`: ten equal intervals over the range, closed on the
/// right, with the outer edges widened by 0.1 % of the range. Empty bins are dropped.
/// R-squared is unsigned; the slope carries the sign.
fn scale_free_fit(connectivity: &[f64]) -> (f64, f64) {
    const N_BREAKS: usize = 10;
    let n = connectivity.len() as f64;
    let min = connectivity.iter().copied().fold(f64::INFINITY, f64::min);
    let max = connectivity
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let range = max - min;
    if range <= 0.0 || range.is_nan() {
        return (0.0, 0.0);
    }
    let mut edges: Vec<f64> = (0..=N_BREAKS)
        .map(|i| min + range * i as f64 / N_BREAKS as f64)
        .collect();
    edges[0] -= range / 1000.0;
    edges[N_BREAKS] += range / 1000.0;

    let mut sums = [0.0; N_BREAKS];
    let mut counts = [0usize; N_BREAKS];
    for &value in connectivity {
        let bin = edges[1..]
            .partition_point(|&edge| edge < value)
            .min(N_BREAKS - 1);
        sums[bin] += value;
        counts[bin] += 1;
    }

    // WGCNA::scaleFreeFitIndex keeps every bin: an empty bin, or one whose mean is zero, sits at the
    // histogram midpoint of the unadjusted breaks, and an empty bin has frequency zero.
    let points: Vec<(f64, f64)> = (0..N_BREAKS)
        .map(|bin| {
            let mid = min + range * (bin as f64 + 0.5) / N_BREAKS as f64;
            let mean_k = if counts[bin] == 0 {
                0.0
            } else {
                sums[bin] / counts[bin] as f64
            };
            let x = if mean_k == 0.0 { mid } else { mean_k };
            (x.log10(), (counts[bin] as f64 / n + 1e-9).log10())
        })
        .collect();
    let m = points.len() as f64;
    let mean_x = points.iter().map(|p| p.0).sum::<f64>() / m;
    let mean_y = points.iter().map(|p| p.1).sum::<f64>() / m;
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for &(x, y) in &points {
        sxy += (x - mean_x) * (y - mean_y);
        sxx += (x - mean_x) * (x - mean_x);
        syy += (y - mean_y) * (y - mean_y);
    }
    if sxx == 0.0 || syy == 0.0 {
        return (0.0, 0.0);
    }
    (sxy * sxy / (sxx * syy), sxy / sxx)
}

/// Lowest power above `min_power` whose scale-free fit reaches `scale_free_fit_cut`.
///
/// hdWGCNA's rule in `ConstructNetwork`: `subset(SFT.R.sq >= cut & Power > min_power)`, then the
/// minimum. When nothing qualifies R takes `min()` of an empty vector (`Inf`, with a warning), prints
/// "Using soft_power = Inf" and `WGCNA::blockwiseConsensusModules` stops with "power must be between 1
/// and 50"; this errors at the selection instead, naming the best fit reached above `min_power`.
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

/// The power to build with, and the power table when it was selected (empty for `Fixed`).
fn resolve_soft_power(
    expr: MatRef<'_, f64>,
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

/// Power table by bicor on `powers`, and the lowest power above `min_power` that reaches the cut.
fn pick_power(
    expr: MatRef<'_, f64>,
    network_type: NetworkType,
    powers: &[u32],
    min_power: u32,
    scale_free_fit_cut: f64,
) -> Result<(u32, Vec<PowerFit>), MethodsErrors> {
    let fits = test_soft_powers(expr, powers, network_type, CorrelationMethod::Bicor)?;
    Ok((select_power(&fits, min_power, scale_free_fit_cut)?, fits))
}

/// Construct a one-block gene network and summarize its retained modules.
///
/// Follows hdWGCNA's call to WGCNA's single-set `blockwiseConsensusModules`: eligible genes
/// (see [`eligible_genes`]) are clustered on TOM v1 dissimilarity with average linkage, cut
/// with the hybrid tree cut, trimmed by kME (`minCoreKME = 0.5`, `minCoreKMESize =
/// min_module_size / 3`, `minKMEtoStay = 0.2`), then merged by eigengene dissimilarity.
/// Ineligible and trimmed genes receive label zero and, if ineligible, a zero kME row.
///
/// WGCNA's consensus kME reassignment (`reassignThresholdPS`) is not ported: at every
/// threshold up to 1, including hdWGCNA's default `1e-4`, it cannot move a gene (see
/// the hdWGCNA validation record). The trimming kME is Pearson for every `network_correlation`, which
/// matches WGCNA only for `corType = "pearson"`, hdWGCNA's default.
pub fn construct_network(
    expr: MatRef<'_, f64>,
    params: &HdWgcnaParams,
) -> Result<HdWgcnaResult, MethodsErrors> {
    validate_expression(expr)?;
    validate_params(params)?;

    // WGCNA stops below four samples or four eligible genes (`..minNSamples`, `..minNGenes`).
    let kept = eligible_genes(expr);
    if expr.nrows() < 4 || kept.len() < 4 {
        return Err(CoreErrors::InvalidArgument(
            "hdWGCNA needs at least four samples and four genes with non-constant expression"
                .to_owned(),
        )
        .into());
    }
    // The power is chosen on the whole matrix, as hdWGCNA's TestSoftPowers sees datExpr before
    // WGCNA drops constant genes.
    let (selected_power, power_fits) = resolve_soft_power(expr, params)?;
    let params = &HdWgcnaParams {
        soft_power: SoftPower::Fixed(selected_power),
        ..params.clone()
    };
    let mut result = if kept.len() == expr.ncols() {
        build_network(expr, params)?
    } else {
        build_filtered_network(expr, &kept, params)?
    };
    result.power_fits = power_fits;
    Ok(result)
}

/// Builds the network on the eligible genes and expands labels and kME back to every gene.
fn build_filtered_network(
    expr: MatRef<'_, f64>,
    kept: &[usize],
    params: &HdWgcnaParams,
) -> Result<HdWgcnaResult, MethodsErrors> {
    let subset = Mat::from_fn(expr.nrows(), kept.len(), |sample, index| {
        expr[(sample, kept[index])]
    });
    let mut result = build_network(subset.as_ref(), params)?;
    let mut labels = vec![0; expr.ncols()];
    let mut kme = Mat::<f64>::zeros(expr.ncols(), result.kme.ncols());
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

/// Indices of genes WGCNA's `goodGenes` would keep for complete data: sample variance above
/// `(1e-10 * max|x|)^2`.
fn eligible_genes(expr: MatRef<'_, f64>) -> Vec<usize> {
    let tolerance = 1e-10
        * (0..expr.ncols())
            .flat_map(|gene| (0..expr.nrows()).map(move |sample| (sample, gene)))
            .fold(0.0_f64, |max, (sample, gene)| {
                max.max(expr[(sample, gene)].abs())
            });
    (0..expr.ncols())
        .filter(|&gene| {
            let norm = column_statistics(expr.nrows(), |sample| expr[(sample, gene)]).1;
            norm * norm / (expr.nrows() - 1) as f64 > tolerance * tolerance
        })
        .collect()
}

fn build_network(
    expr: MatRef<'_, f64>,
    params: &HdWgcnaParams,
) -> Result<HdWgcnaResult, MethodsErrors> {
    let (selected_power, power_fits) = resolve_soft_power(expr, params)?;

    let n_genes = expr.ncols();
    let correlations = correlation_matrix(expr, params.network_correlation);
    let mut adjacency_matrix = Mat::<f64>::zeros(n_genes, n_genes);
    for i in 0..n_genes {
        for j in (i + 1)..n_genes {
            let value = adjacency(correlations[(i, j)], selected_power, params.network_type);
            adjacency_matrix[(i, j)] = value;
            adjacency_matrix[(j, i)] = value;
        }
    }
    drop(correlations);

    // `signed` only changes the denominator for negative adjacency; a signed network has none, so this equals R's TOMType = "signed".
    let tom = calc_tom(adjacency_matrix.as_ref(), false, TomType::Version1);
    drop(adjacency_matrix);
    let mut distances = Vec::with_capacity(n_genes * (n_genes - 1) / 2);
    for i in 0..n_genes {
        for j in (i + 1)..n_genes {
            let distance = 1.0 - tom[(i, j)];
            distances.push(if distance.is_finite() {
                distance.clamp(0.0, 1.0)
            } else {
                1.0
            });
        }
    }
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
    let mut modules = vec![Vec::new(); labels.iter().copied().max().unwrap_or(0)];
    for (gene, label) in labels.into_iter().enumerate() {
        if label != 0 {
            modules[label - 1].push(gene);
        }
    }
    modules.sort_unstable_by_key(|genes| genes[0]);
    let modules = trim_modules(expr, modules, params)?;
    let (modules, module_eigengenes) = merge_modules(expr, modules, params.merge_cut_height)?;

    let module_labels = module_labels(n_genes, &modules);
    let kme = kme_matrix(expr, module_eigengenes.as_ref())?;

    Ok(HdWgcnaResult {
        selected_power,
        power_fits,
        module_labels,
        module_eigengenes,
        kme,
    })
}

/// WGCNA's module trimming. A module is deleted when fewer than `min_module_size / 3` genes
/// (a real-valued bound) have kME above 0.5; otherwise genes with kME below 0.2 are removed and
/// the module is deleted if fewer than `min_module_size` genes remain. kME is taken against the
/// untrimmed eigengene, and is absolute only for unsigned networks.
fn trim_modules(
    expr: MatRef<'_, f64>,
    modules: Vec<Vec<usize>>,
    params: &HdWgcnaParams,
) -> Result<Vec<Vec<usize>>, MethodsErrors> {
    let kme = kme_matrix(expr, module_eigengenes(expr, &modules)?.as_ref())?;
    let unsigned = params.network_type == NetworkType::Unsigned;
    let min_core_size = params.min_module_size as f64 / 3.0;
    Ok(modules
        .into_iter()
        .enumerate()
        .filter_map(|(module, genes)| {
            let strength = |gene: usize| {
                let value = kme[(gene, module)];
                if unsigned { value.abs() } else { value }
            };
            let core = genes.iter().filter(|&&gene| strength(gene) > 0.5).count();
            if (core as f64) < min_core_size {
                return None;
            }
            let n_genes = genes.len();
            let kept: Vec<_> = genes
                .into_iter()
                .filter(|&gene| strength(gene) >= 0.2)
                .collect();
            // WGCNA re-checks the size only when genes were removed.
            (kept.len() == n_genes || kept.len() >= params.min_module_size).then_some(kept)
        })
        .collect())
}

fn module_eigengenes(
    expr: MatRef<'_, f64>,
    modules: &[Vec<usize>],
) -> Result<Mat<f64>, MethodsErrors> {
    let n_samples = expr.nrows();
    let mut result = Mat::<f64>::zeros(n_samples, modules.len());
    for (module_index, genes) in modules.iter().enumerate() {
        let means: Vec<_> = genes
            .iter()
            .map(|&gene| {
                (0..n_samples)
                    .map(|sample| expr[(sample, gene)])
                    .sum::<f64>()
                    / n_samples as f64
            })
            .collect();
        let scales: Vec<_> = genes
            .iter()
            .enumerate()
            .map(|(index, &gene)| {
                let sum_squares = (0..n_samples)
                    .map(|sample| {
                        let centered = expr[(sample, gene)] - means[index];
                        centered * centered
                    })
                    .sum::<f64>();
                let scale = (sum_squares / (n_samples - 1) as f64).sqrt();
                if scale == 0.0 { 1.0 } else { scale }
            })
            .collect();
        let standardized = Mat::from_fn(n_samples, genes.len(), |sample, index| {
            (expr[(sample, genes[index])] - means[index]) / scales[index]
        });
        let decomposition = dense_covariance_svd(standardized.as_ref(), 1)?;
        // Unit-norm left singular vector, as WGCNA's moduleEigengenes returns; its sign is
        // fixed against the mean of the standardised module expression.
        let mut eigengene: Vec<_> = (0..n_samples)
            .map(|sample| decomposition.u[(sample, 0)])
            .collect();
        let mean_expression: Vec<_> = (0..n_samples)
            .map(|sample| {
                (0..genes.len())
                    .map(|index| standardized[(sample, index)])
                    .sum::<f64>()
                    / genes.len() as f64
            })
            .collect();
        if pearson_correlation(&eigengene, &mean_expression) < 0.0 {
            eigengene.iter_mut().for_each(|value| *value = -*value);
        }
        for (sample, value) in eigengene.into_iter().enumerate() {
            result[(sample, module_index)] = value;
        }
    }
    Ok(result)
}

fn merge_modules(
    expr: MatRef<'_, f64>,
    mut modules: Vec<Vec<usize>>,
    cut_height: f64,
) -> Result<(Vec<Vec<usize>>, Mat<f64>), MethodsErrors> {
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

fn merge_modules_once(
    modules: &[Vec<usize>],
    eigengenes: MatRef<'_, f64>,
    merge_cut_height: f64,
) -> Result<Vec<Vec<usize>>, MethodsErrors> {
    let correlations = correlation_matrix(eigengenes, CorrelationMethod::Pearson);
    let mut distances = Vec::with_capacity(modules.len() * (modules.len() - 1) / 2);
    for i in 0..modules.len() {
        for j in (i + 1)..modules.len() {
            distances.push((1.0 - correlations[(i, j)]).clamp(0.0, 2.0));
        }
    }
    let steps = linkage(&distances, modules.len(), LinkageMethod::Average)?;
    let n_modules = modules.len();
    let mut parents: Vec<_> = (0..n_modules).collect();
    let mut first_leaf: Vec<_> = (0..(2 * n_modules - 1))
        .map(|node| if node < n_modules { node } else { 0 })
        .collect();
    for (index, step) in steps.iter().enumerate() {
        let left = first_leaf[step.left];
        let right = first_leaf[step.right];
        first_leaf[n_modules + index] = left.min(right);
        if step.distance <= merge_cut_height {
            union_sets(&mut parents, left, right);
        }
    }

    let mut merged = std::collections::BTreeMap::<usize, Vec<usize>>::new();
    for (module_index, genes) in modules.iter().enumerate() {
        let root = find_root(&mut parents, module_index);
        merged.entry(root).or_default().extend_from_slice(genes);
    }
    let mut result: Vec<_> = merged.into_values().collect();
    for genes in &mut result {
        genes.sort_unstable();
    }
    result.sort_by_key(|genes| genes[0]);
    Ok(result)
}

fn find_root(parents: &mut [usize], node: usize) -> usize {
    let mut root = node;
    while parents[root] != root {
        root = parents[root];
    }
    let mut current = node;
    while parents[current] != current {
        let next = parents[current];
        parents[current] = root;
        current = next;
    }
    root
}

fn union_sets(parents: &mut [usize], left: usize, right: usize) {
    let left_root = find_root(parents, left);
    let right_root = find_root(parents, right);
    if left_root != right_root {
        let (first, second) = if left_root < right_root {
            (left_root, right_root)
        } else {
            (right_root, left_root)
        };
        parents[second] = first;
    }
}

fn module_labels(n_genes: usize, modules: &[Vec<usize>]) -> Vec<usize> {
    let mut labels = vec![0; n_genes];
    for (module_index, genes) in modules.iter().enumerate() {
        for &gene in genes {
            labels[gene] = module_index + 1;
        }
    }
    labels
}

fn pearson_correlation(x: &[f64], y: &[f64]) -> f64 {
    if x.len() != y.len() || x.is_empty() {
        return 0.0;
    }
    let x_mean = x.iter().sum::<f64>() / x.len() as f64;
    let y_mean = y.iter().sum::<f64>() / y.len() as f64;
    let mut covariance = 0.0;
    let mut x_norm = 0.0;
    let mut y_norm = 0.0;
    for (&x_value, &y_value) in x.iter().zip(y) {
        let centered_x = x_value - x_mean;
        let centered_y = y_value - y_mean;
        covariance += centered_x * centered_y;
        x_norm += centered_x * centered_x;
        y_norm += centered_y * centered_y;
    }
    let denominator = (x_norm * y_norm).sqrt();
    if denominator == 0.0 || !denominator.is_finite() {
        0.0
    } else {
        (covariance / denominator).clamp(-1.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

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

        // Nine integer degrees in ten bins leave one empty bin that scaleFreeFitIndex keeps
        // (R: Rsquared.SFT 0.125942998607081, slope.SFT -2.95184217914314).
        assert!((r_squared - 0.12594299860708094).abs() < 1e-12);
        assert!((slope + 2.951842179143143).abs() < 1e-12);
    }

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
        // power 3 is not above the minimum, so its R2 of 0.95 must not count as reached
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

    #[test]
    fn test_auto_power_without_a_qualifying_power_is_an_error_not_a_fallback() {
        // R would continue with power Inf and fail later; an unreachable cut must not pick a power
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

    fn two_block_expression() -> Mat<f64> {
        Mat::from_fn(8, 6, |i, j| {
            let angle = std::f64::consts::TAU * i as f64 / 8.0;
            if j < 3 { angle.cos() } else { angle.sin() }
        })
    }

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

    #[test]
    fn test_construct_network_excludes_constant_genes_and_keeps_alignment() {
        let base = two_block_expression();
        // A constant gene is spliced in at position 2, shifting later genes by one.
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

        assert!(pearson_correlation(&mean_expression, &eigengene) > 0.0);
        assert!(result.kme[(3, 1)] > 0.9);
    }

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

        // every candidate meets a cut of -1, so the answer is the first one above the fixed minimum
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

/// Parity against R WGCNA 1.74 (`dev/gen_hdwgcna_fixtures.R`). Each stage is checked
/// on its own so a mismatch points at one component.
#[cfg(test)]
mod oracle_parity {
    use super::*;

    #[allow(dead_code, clippy::excessive_precision, clippy::large_const_arrays)]
    mod fx {
        include!("../../tests/hdwgcna_fixtures/mod.rs");
    }

    struct Lcg(u64);
    impl Lcg {
        fn unif(&mut self) -> f64 {
            self.0 = (1664525 * self.0 + 1013904223) % 4294967296;
            self.0 as f64 / 4294967296.0
        }
        fn gauss(&mut self) -> f64 {
            (0..12).map(|_| self.unif()).sum::<f64>() - 6.0
        }
    }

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

    /// Rebuilds the seeded planted-module data of `dev/gen_hdwgcna_trimming_fixtures.R`.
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

    fn assert_same_partition(labels: &[usize], expected: &[u8]) {
        assert_eq!(labels.len(), expected.len());
        for a in 0..labels.len() {
            for b in 0..labels.len() {
                assert_eq!(labels[a] == labels[b], expected[a] == expected[b]);
            }
        }
    }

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

    #[test]
    fn test_trimming_removes_genes_like_wgcna() {
        let labels = trimming_case(
            (12, 40, [30, 24, 18], 0.15, 1.3, 12),
            &trimming_fx::A_TRIMMED,
        );
        assert_eq!(labels.iter().filter(|&&l| l > 0).max(), Some(&2));
    }

    #[test]
    fn test_trimming_dissolves_module_like_wgcna() {
        let labels = trimming_case(
            (46, 36, [26, 20, 16], 0.05, 0.9, 10),
            &trimming_fx::B_TRIMMED,
        );
        assert_eq!(labels.iter().filter(|&&l| l > 0).max(), Some(&2));
    }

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

    /// Rebuilds the matrix of `dev/gen_hdwgcna_softpower_fixtures.R`: 25 factor-driven genes, 15 noise
    /// genes, three constant genes and one zero-MAD gene.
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

    #[test]
    fn test_auto_power_is_selected_on_all_genes_like_hdwgcna() {
        // hdWGCNA runs TestSoftPowers on the whole datExpr; WGCNA drops constant genes only afterwards.
        let x = softpower_expression();
        // bicor table on the fixture powers, whatever the network correlation; the first power
        // above the minimum that reaches the cut is 2 (R2 0.151)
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

        // Heights, not merge order: tied distances may merge in a different order.
        let mut heights: Vec<f64> = steps.iter().map(|step| step.distance).collect();
        heights.sort_by(f64::total_cmp);
        for (height, expected) in heights.iter().zip(fx::HCLUST_HEIGHTS_SORTED) {
            assert_close(*height, expected, 1e-12, "hclust height");
        }
    }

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
