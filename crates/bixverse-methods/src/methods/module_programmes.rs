//! Module (programme) characterisation from a gene partition: kME, eigengene
//! order, reassignment, naming and hub genes.
//!
//! Nothing here names hdWGCNA, a Seurat object or a store: the inputs are a
//! label vector over a local gene axis (`0` = grey, `k` = the k-th programme)
//! and, where needed, a genes x programmes kME matrix whose column `k - 1` is
//! programme `k`: grey has no kME. Any method that yields a partition (hdWGCNA,
//! CoReMo, Hotspot, cNMF) can use these functions.

use bixverse_core::core::base::cors_similarity::{column_pairwise_cor, cor_two_matrices};
use bixverse_core::ml::clustering::hierarchical::{LinkageMethod, LinkageStep, linkage};
use bixverse_core::utils::matrix_utils::faer_mat_to_upper_triangle;
use bixverse_core::utils::traits::BixverseFloat;
use faer::{Mat, MatRef};
use rayon::prelude::*;

use crate::errors::MethodsErrors;
use bixverse_core::errors::CoreErrors;

////////////
// Consts //
////////////

/// Largest dissimilarity `1 - correlation` between two eigengenes.
const MAX_EIGENGENE_DISSIMILARITY: f64 = 2.0;

/////////////
// Helpers //
/////////////

/// Refuses a matrix holding NaN or an infinity.
///
/// ### Params
///
/// * `name` - Matrix name for the message
/// * `matrix` - The matrix to scan
///
/// ### Returns
///
/// `Ok(())` when every entry is finite.
fn check_finite<T: BixverseFloat>(name: &str, matrix: MatRef<'_, T>) -> Result<(), MethodsErrors> {
    if !matrix.is_all_finite() {
        return Err(
            CoreErrors::InvalidArgument(format!("{name} must hold only finite values")).into(),
        );
    }
    Ok(())
}

/// Check that labels and kME describe the same genes and every non-grey label
/// has a kME column.
///
/// ### Params
///
/// * `labels` - Programme of every gene
/// * `kme` - Genes x programmes
///
/// ### Returns
///
/// `Ok` when consistent, `LengthMismatch` or `InvalidArgument` otherwise.
fn check_labels_and_kme<T: BixverseFloat>(
    labels: &[usize],
    kme: MatRef<'_, T>,
) -> Result<(), MethodsErrors> {
    if labels.len() != kme.nrows() {
        return Err(CoreErrors::LengthMismatch {
            name: "labels",
            expected: kme.nrows(),
            found: labels.len(),
        }
        .into());
    }
    check_finite("kme", kme)?;
    if let Some(&label) = labels.iter().find(|&&l| l > kme.ncols()) {
        return Err(CoreErrors::InvalidArgument(format!(
            "label {label} has no kME column (the matrix has {})",
            kme.ncols()
        ))
        .into());
    }
    Ok(())
}

/// Average linkage on `1 - cor` of the eigengenes. A constant eigengene has no
/// correlation and counts as uncorrelated with every other column.
///
/// ### Params
///
/// * `eigengenes` - Samples x programmes, at least two columns
///
/// ### Returns
///
/// The merges in ascending distance.
pub(crate) fn eigengene_linkage<T: BixverseFloat>(
    eigengenes: MatRef<'_, T>,
) -> Result<Vec<LinkageStep<T>>, MethodsErrors> {
    let cor = column_pairwise_cor(&eigengenes, false);
    let max_dissimilarity = T::from_f64(MAX_EIGENGENE_DISSIMILARITY).expect("2.0 is representable");
    let distances: Vec<T> = faer_mat_to_upper_triangle(cor.as_ref(), 1)
        .into_iter()
        .map(|c| {
            if c.is_finite() {
                (T::one() - c).clamp(T::zero(), max_dissimilarity)
            } else {
                T::one()
            }
        })
        .collect();
    Ok(linkage(
        &distances,
        eigengenes.ncols(),
        LinkageMethod::Average,
    )?)
}

//////////
// Main //
//////////

/// Module eigengene connectivity, the Pearson correlation of every gene with
/// every eigengene.
///
/// ### Params
///
/// * `expr` - Samples x genes
/// * `eigengenes` - Samples x programmes
///
/// ### Returns
///
/// Genes x programmes, from `cor_two_matrices` clamped to `[-1, 1]`. A constant
/// column, or one whose standard deviation is below the `scale_matrix_col`
/// floor, gives zero up to rounding noise. An error when the two matrices have
/// different sample counts or either holds a non-finite value (a NaN would
/// otherwise surface as a NaN kME, which the label functions below cannot
/// order).
pub fn kme_matrix<T: BixverseFloat>(
    expr: MatRef<'_, T>,
    eigengenes: MatRef<'_, T>,
) -> Result<Mat<T>, MethodsErrors> {
    if expr.nrows() != eigengenes.nrows() {
        return Err(CoreErrors::LengthMismatch {
            name: "eigengene samples",
            expected: expr.nrows(),
            found: eigengenes.nrows(),
        }
        .into());
    }
    check_finite("expr", expr)?;
    check_finite("eigengenes", eigengenes)?;
    let mut result = cor_two_matrices(&expr, &eigengenes, false);
    // `cor_two_matrices` does not clamp, so rounding can leave an entry just
    // outside [-1, 1].
    result.par_col_iter_mut().for_each(|mut column| {
        for i in 0..column.nrows() {
            column[i] = column[i].clamp(-T::one(), T::one());
        }
    });
    Ok(result)
}

/// Column order of WGCNA's `orderMEs`: average linkage on `1 - cor` of the
/// eigengenes, columns in dendrogram leaf order.
///
/// Leaf order follows the merge sequence of the last merge down: at every merge
/// the child that is a single column comes first (two single columns: the lower
/// index first), otherwise the child formed by the earlier merge. This is the
/// convention of R's `hclust` and `fastcluster`, and `linkage` (SciPy) produces
/// the same pairs, so a dendrogram without tied distances gives the same order.
/// Tied distances are resolved as SciPy does, which is not guaranteed to match
/// `fastcluster`.
///
/// hdWGCNA's eigengene columns carry module names, never WGCNA's `MEgrey`, so
/// `greyLast` has no effect there and every column, grey included, takes part.
/// A constant eigengene has no correlation (R's `orderMEs` stops with a NaN
/// dissimilarity); here it counts as uncorrelated with every other column.
///
/// ### Params
///
/// * `eigengenes` - Samples x programmes
///
/// ### Returns
///
/// Column indices in the order `orderMEs` returns them.
pub fn order_eigengenes<T: BixverseFloat>(
    eigengenes: MatRef<'_, T>,
) -> Result<Vec<usize>, MethodsErrors> {
    // R stops on a NaN dissimilarity; a non-finite eigengene is refused here
    // for the same reason, whereas a constant column (undefined correlation) is
    // the documented uncorrelated case below.
    check_finite("eigengenes", eigengenes)?;
    let n = eigengenes.ncols();
    if n < 2 {
        return Ok((0..n).collect());
    }
    let steps = eigengene_linkage(eigengenes)?;

    let mut order = Vec::with_capacity(n);
    let mut stack = vec![2 * n - 2];
    while let Some(node) = stack.pop() {
        if node < n {
            order.push(node);
        } else {
            let step = &steps[node - n];
            stack.push(step.right);
            stack.push(step.left);
        }
    }
    Ok(order)
}

/// `ReassignModules` (automatic): a gene whose kME to its own module is
/// negative moves to the non-grey module of highest kME, or to grey when that
/// kME is itself negative. Grey genes never move, a kME of exactly zero is not
/// negative, and nothing is recomputed, so a gene moves at most once.
///
/// Divergences from R, both deliberate: a tie for the highest kME goes to the
/// lowest module index (R fails in `strsplit`, because `sapply` returns a
/// ragged list); and no `length(levels) > 2` guard, which belongs to
/// `ModuleConnectivity` and so to the caller.
///
/// ### Params
///
/// * `labels` - Programme of every gene, `0` = grey
/// * `kme` - Genes x programmes, column `k - 1` for label `k`
///
/// ### Returns
///
/// The new labels.
pub fn reassign_modules<T: BixverseFloat>(
    labels: &[usize],
    kme: MatRef<'_, T>,
) -> Result<Vec<usize>, MethodsErrors> {
    check_labels_and_kme(labels, kme)?;
    Ok(labels
        .iter()
        .enumerate()
        .map(|(gene, &label)| {
            if label == 0 || kme[(gene, label - 1)] >= T::zero() {
                return label;
            }
            let mut best = (0, T::neg_infinity());
            for column in 0..kme.ncols() {
                if kme[(gene, column)] > best.1 {
                    best = (column + 1, kme[(gene, column)]);
                }
            }
            if best.1 < T::zero() { 0 } else { best.0 }
        })
        .collect())
}

/// `GetHubGenes`: per non-grey module in order, the `n_hubs` genes of highest
/// own-module kME, with ties at the cut kept (dplyr `slice_max`), highest first
/// and equal values in gene order. Reads the labels as given, so run
/// `reassign_modules` first for hdWGCNA's post-reassignment hubs.
///
/// ### Params
///
/// * `labels` - Programme of every gene, `0` = grey
/// * `kme` - Genes x programmes, column `k - 1` for label `k`
/// * `n_hubs` - Genes per module
///
/// ### Returns
///
/// `(gene, programme, kme)` rows in module order.
pub fn hub_genes<T: BixverseFloat>(
    labels: &[usize],
    kme: MatRef<'_, T>,
    n_hubs: usize,
) -> Result<Vec<(usize, usize, T)>, MethodsErrors> {
    check_labels_and_kme(labels, kme)?;
    if n_hubs == 0 {
        return Err(CoreErrors::InvalidArgument("n_hubs must be at least 1".to_owned()).into());
    }
    let mut members = module_gene_sets(labels, kme.ncols() + 1)?;
    let mut hubs = Vec::new();
    for (column, genes) in members.iter_mut().skip(1).enumerate() {
        // Stable sort: equal kME stay in gene order.
        genes.sort_by(|&a, &b| {
            kme[(b, column)]
                .partial_cmp(&kme[(a, column)])
                .expect("kME is finite, checked above")
        });
        let Some(&cut_gene) = genes.get(n_hubs - 1).or(genes.last()) else {
            continue;
        };
        let cut = kme[(cut_gene, column)];
        hubs.extend(
            genes
                .iter()
                .take_while(|&&g| kme[(g, column)] >= cut)
                .map(|&g| (g, column + 1, kme[(g, column)])),
        );
    }
    Ok(hubs)
}

/// `ResetModuleNames`: non-grey levels become `{prefix}1`, `{prefix}2`, ... in
/// level order, grey keeps its name and place. Only the literal level `"grey"`
/// is grey, as in hdWGCNA.
///
/// ### Params
///
/// * `levels` - Current level names in level order
/// * `prefix` - New name prefix
///
/// ### Returns
///
/// The new level names.
pub fn reset_module_names(levels: &[&str], prefix: &str) -> Vec<String> {
    let mut next = 0;
    levels
        .iter()
        .map(|&level| {
            if level == "grey" {
                level.to_owned()
            } else {
                next += 1;
                format!("{prefix}{next}")
            }
        })
        .collect()
}

/// Gene indices of every programme, grey (programme 0) first, in the form the
/// gene-set scorers (`calculate_aucell`, `calculate_ucell` signatures,
/// `calculate_module_scores_main`) take: pass `&sets[1..]` to score the
/// non-grey programmes. The indices address the same gene axis as `labels`; map
/// them to the store's gene axis before scoring if that differs.
///
/// ### Params
///
/// * `labels` - Programme of every gene, `0` = grey
/// * `n_programmes` - Number of programmes including grey
///
/// ### Returns
///
/// `n_programmes` index lists, each in gene order. An error when a label is not
/// below `n_programmes`.
pub fn module_gene_sets(
    labels: &[usize],
    n_programmes: usize,
) -> Result<Vec<Vec<usize>>, MethodsErrors> {
    if let Some(&label) = labels.iter().find(|&&label| label >= n_programmes) {
        return Err(CoreErrors::InvalidArgument(format!(
            "label {label} is not below the {n_programmes} programmes"
        ))
        .into());
    }
    let mut sizes = vec![0usize; n_programmes];
    for &label in labels {
        sizes[label] += 1;
    }
    let mut sets: Vec<Vec<usize>> = sizes.into_iter().map(Vec::with_capacity).collect();
    for (gene, &label) in labels.iter().enumerate() {
        sets[label].push(gene);
    }
    Ok(sets)
}
