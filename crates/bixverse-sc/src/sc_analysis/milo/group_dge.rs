//! Sample-replicated differential expression for groups of Milo neighbourhoods.

use super::MiloNhoodGroups;
use crate::prelude::*;
use crate::sc_analysis::pseudobulk_dge::pseudobulk_dge;
use bixverse_methods::methods::dge_bulk::{EdgeRDgeRes, EdgeRQlParams};
use edge_rs::glm::test::Tested;
use rustc_hash::FxHashMap;

/// One neighbourhood-group differential-expression test.
#[derive(Debug)]
pub struct MiloGroupDgeRes {
    /// Index into [MiloNhoodGroups::groups].
    pub group: usize,
    /// Biological sample IDs in ascending order, one per retained sample.
    pub sample_ids: Vec<usize>,
    /// Cells per pseudobulk column. For markers, reference columns come first,
    /// followed by target columns, both in `sample_ids` order.
    pub cell_counts: Vec<usize>,
    /// edgeR QL results, with the gene mask indexed against the input gene
    /// indices and BH adjustment over the retained genes in this test.
    pub dge: EdgeRDgeRes,
}

/// Tests for markers of one neighbourhood group versus a reference population.
///
/// Cells in multiple DA groups are excluded from both sides. A one-vs-rest
/// reference pools the exclusive cells of all other groups *within* each
/// sample. Only samples represented on both sides are used, with one raw
/// count sum per sample and side. The design includes a fixed effect for
/// every biological sample and a group effect. Sample-level covariates are
/// absorbed by the sample effects. Positive log fold changes favour `group`.
///
/// Treat results as exploratory when the groups were selected by DA on the
/// same dataset. The test assumes independent biological samples.
///
/// ### Params
/// * `reader` - Gene-major reader over the cells used to construct the groups
/// * `gene_indices` - Genes to aggregate and test
/// * `groups` - DA-guided neighbourhood groups
/// * `group` - Target group index
/// * `baseline` - Reference group index, or `None` to pool other groups
/// * `sample_ids` - Biological sample or donor ID per cell, in reader order
/// * `params` - edgeR filtering, normalisation and fitting settings
/// * `verbose` - Aggregation verbosity level
///
/// ### Returns
/// [MiloGroupDgeRes] for this contrast. Fewer than two complete sample pairs
/// is an error. BH is applied over tested genes within this contrast.
#[allow(clippy::too_many_arguments)]
pub fn nhood_group_markers<S: SingleCellReading>(
    reader: &S,
    gene_indices: &[usize],
    groups: &MiloNhoodGroups,
    group: usize,
    baseline: Option<usize>,
    sample_ids: &[usize],
    params: &EdgeRQlParams,
    verbose: usize,
) -> Result<MiloGroupDgeRes, ScErrors> {
    validate_sample_axis(reader, groups, sample_ids)?;
    if group >= groups.groups().len()
        || baseline.is_some_and(|b| b >= groups.groups().len() || b == group)
    {
        return Err(
            CoreErrors::InvalidArgument("invalid Milo target or reference group.".into()).into(),
        );
    }

    let target = &groups.groups()[group].exclusive_cells;
    let mut pairs = FxHashMap::<usize, [Vec<usize>; 2]>::default();
    for &cell in target {
        pairs.entry(sample_ids[cell]).or_default()[1].push(cell);
    }
    for (id, members) in groups.groups().iter().enumerate() {
        if id == group || baseline.is_some_and(|b| b != id) {
            continue;
        }
        for &cell in &members.exclusive_cells {
            if let Some(pair) = pairs.get_mut(&sample_ids[cell]) {
                pair[0].push(cell);
            }
        }
    }

    let mut pairs: Vec<_> = pairs
        .into_iter()
        .filter(|(_, [reference, _])| !reference.is_empty())
        .collect();
    pairs.sort_unstable_by_key(|(id, _)| *id);
    let n_pairs = pairs.len();
    if n_pairs < 2 {
        return Err(CoreErrors::InvalidArgument(
            "Milo group markers require at least two biological samples with cells on both sides."
                .into(),
        )
        .into());
    }

    let mut included = Vec::with_capacity(n_pairs);
    let mut reference = Vec::with_capacity(n_pairs);
    let mut target = Vec::with_capacity(n_pairs);
    for (id, [a, b]) in pairs {
        included.push(id);
        reference.push(a);
        target.push(b);
    }
    reference.extend(target);

    let n_coef = n_pairs + 1;
    let mut design = vec![0.0; reference.len() * n_coef];
    for (row, values) in design.chunks_exact_mut(n_coef).enumerate() {
        values[row % n_pairs] = 1.0;
        values[n_pairs] = (row / n_pairs) as f64;
    }
    let tested = Tested::Coef(vec![n_pairs]);
    let dge = pseudobulk_dge(
        reader,
        gene_indices,
        &reference,
        &design,
        n_coef,
        &tested,
        params,
        verbose,
    )?;
    let cell_counts = reference.iter().map(Vec::len).collect();
    Ok(MiloGroupDgeRes {
        group,
        sample_ids: included,
        cell_counts,
        dge,
    })
}

/// Tests condition-associated expression within one neighbourhood group.
///
/// Counts are summed over the union of cells in this group, once per cell.
/// Cells shared with another group can therefore enter another within-group
/// test, and results from different groups can be dependent. Each row of the
/// fit is a pseudobulk for one biological sample. Include any covariates or
/// blocking terms in the supplied design. The caller must ensure independent
/// replication for the tested effect among the samples represented in the group.
/// DA-guided tests on the same dataset are exploratory.
///
/// ### Params
/// * `reader`, `gene_indices`, `groups`, `group`, `params`, `verbose` - See
///   [nhood_group_markers]
/// * `sample_ids` - Zero-based design row index per cell, in reader order
/// * `design` - Row-major design with one row per biological sample. Rows for
///   samples without any cells in this group are omitted from the fit
/// * `n_coef` - Number of design columns
/// * `tested` - Existing edgeR coefficient or contrast specification
///
/// ### Returns
/// [MiloGroupDgeRes] with BH adjustment within this test. Insufficient residual
/// degrees of freedom and rank-deficient designs are errors.
#[allow(clippy::too_many_arguments)]
pub fn nhood_group_dge<S: SingleCellReading>(
    reader: &S,
    gene_indices: &[usize],
    groups: &MiloNhoodGroups,
    group: usize,
    sample_ids: &[usize],
    design: &[f64],
    n_coef: usize,
    tested: &Tested,
    params: &EdgeRQlParams,
    verbose: usize,
) -> Result<MiloGroupDgeRes, ScErrors> {
    validate_sample_axis(reader, groups, sample_ids)?;
    let members = groups.groups().get(group).ok_or_else(|| {
        CoreErrors::InvalidArgument(format!("Milo group {group} does not exist."))
    })?;
    if n_coef < 2 || !design.len().is_multiple_of(n_coef) {
        return Err(CoreErrors::InvalidArgument(
            "invalid shape for the sample-level Milo DE design.".into(),
        )
        .into());
    }
    let mut by_sample = FxHashMap::<usize, Vec<usize>>::default();
    for &cell in &members.cells {
        let id = sample_ids[cell];
        if id >= design.len() / n_coef {
            return Err(CoreErrors::InvalidArgument(format!(
                "Milo sample {id} has no design row."
            ))
            .into());
        }
        by_sample.entry(id).or_default().push(cell);
    }
    if by_sample.len() <= n_coef {
        return Err(CoreErrors::InvalidArgument(
            "Milo group DE requires more represented biological samples than design coefficients."
                .into(),
        )
        .into());
    }

    let mut samples: Vec<_> = by_sample.into_iter().collect();
    samples.sort_unstable_by_key(|(id, _)| *id);
    let (included, cells): (Vec<_>, Vec<_>) = samples.into_iter().unzip();
    let design: Vec<_> = included
        .iter()
        .flat_map(|&id| design[id * n_coef..(id + 1) * n_coef].iter().copied())
        .collect();
    let dge = pseudobulk_dge(
        reader,
        gene_indices,
        &cells,
        &design,
        n_coef,
        tested,
        params,
        verbose,
    )?;
    let cell_counts = cells.iter().map(Vec::len).collect();
    Ok(MiloGroupDgeRes {
        group,
        sample_ids: included,
        cell_counts,
        dge,
    })
}

/// Checks that the reader, sample IDs and neighbourhood groups share a cell axis.
///
/// ### Params
/// * `reader`, `groups`, `sample_ids` - See [nhood_group_markers]
///
/// ### Returns
/// An error if the cell counts disagree.
fn validate_sample_axis<S: SingleCellReading>(
    reader: &S,
    groups: &MiloNhoodGroups,
    sample_ids: &[usize],
) -> Result<(), ScErrors> {
    if groups.n_cells != sample_ids.len() || groups.n_cells != reader.dims().total_cells {
        return Err(CoreErrors::InvalidArgument(
            "Milo groups, sample IDs and count reader must have the same cell axis.".into(),
        )
        .into());
    }
    Ok(())
}
