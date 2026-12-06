
## Neighbourhood groups and differential expression

Grouping summarises overlapping neighbourhoods with concordant differential
abundance (DA). Edge weights count shared cells. Grouping uses unweighted
Louvain on edges with sufficient overlap between significant neighbourhoods
of the same DA direction. An optional limit on differences in log fold
change further prunes the graph. Significant isolates form singleton groups.
Non-significant, untested and empty neighbourhoods are unassigned.

Use independent biological samples or donors as replicates. Each group
reports the union of its member cells. For markers, cells shared between
groups are excluded from both sides, and each donor needs cells on both
sides to contribute to the paired edgeR test. For one-vs-rest markers,
reference counts are pooled within each donor. A within-group test instead
compares experimental conditions using one pseudobulk per sample and a
sample-level design with the desired covariates and contrast.

The example takes an embedding and its kNN indices, a gene-major raw-count
reader over the same cells, and a sample-level design. Rows are in sample-ID
order. Columns include an intercept, condition and any covariates. Use a
single coefficient or contrast for directional DA. Here, coefficient 1 is the
condition effect.

```no_run
use bixverse_methods::methods::dge_bulk::{EdgeRQlParams, run_edger_ql};
use bixverse_sc::prelude::{ScErrors, SingleCellReading};
use bixverse_sc::sc_analysis::milo_r::{
    MiloRParams, build_nhood_graph, group_nhoods, make_milor_nhoods,
    nhood_group_dge, nhood_group_markers, spatial_fdr,
};
use edge_rs::glm::test::Tested;
use faer::MatRef;

fn analyse<S: SingleCellReading>(
    embedding: MatRef<'_, f32>,
    neighbours: &[Vec<usize>],
    reader: &S,
    sample_ids: &[usize],
    genes: &[usize],
    design: &[f64],
    n_coef: usize,
) -> Result<(), ScErrors> {
    let n_samples = design.len() / n_coef;
    let tested = Tested::Coef(vec![1]);
    let nhoods = make_milor_nhoods(
        embedding, neighbours, sample_ids, n_samples,
        &MiloRParams::default(), 42, 0,
    )?;
    let n = nhoods.index_cells.len();
    let da = run_edger_ql(
        &nhoods.sample_counts, n, n_samples, design, n_coef, &tested,
        &EdgeRQlParams { filter: false, robust: true, legacy: true, ..Default::default() },
    )?;
    let mut log_fc = vec![f64::NAN; n];
    let mut p = vec![f64::NAN; n];
    for (row, hood) in (0..n).filter(|&hood| da.genes_to_keep[hood]).enumerate() {
        log_fc[hood] = da.log_fc[row];
        p[hood] = da.p_val[row];
    }
    let fdr = spatial_fdr(&p, &nhoods.kth_distances)?;
    let overlap = build_nhood_graph(&nhoods)?;
    let groups = group_nhoods(&overlap, &log_fc, &fdr, 0.1, 2, None, 42)?;
    for (id, group) in groups.groups().iter().enumerate() {
        println!("Group {id}: {} neighbourhoods, {} unique cells, {} exclusive cells",
            group.nhoods.len(), group.cells.len(), group.exclusive_cells.len());
    }

    let params = EdgeRQlParams::default();
    if groups.groups().len() >= 2 {
        // Use groups with adequate paired replication. This compares 0 to 1.
        let markers = nhood_group_markers(
            reader, genes, &groups, 0, Some(1), sample_ids, &params, 0,
        )?;
        let kept_genes = genes.iter().zip(&markers.dge.genes_to_keep)
            .filter_map(|(&gene, &keep)| keep.then_some(gene));
        for (row, gene) in kept_genes.enumerate() {
            if markers.dge.fdr[row] < 0.05 {
                println!("Marker gene {gene}, log2FC {}", markers.dge.log_fc[row]);
            }
        }
    }
    if !groups.groups().is_empty() {
        // Use a group with adequate replication for this condition contrast.
        let within = nhood_group_dge(
            reader, genes, &groups, 0, sample_ids, design, n_coef, &tested, &params, 0,
        )?;
        println!("Within-group DE used {} samples", within.sample_ids.len());
    }
    Ok(())
}
```

Marker log fold changes are target versus reference. Within-group log fold
changes follow the tested coefficient or contrast. Both paths use the
existing raw-count pseudobulk and edgeR quasi-likelihood pipeline. BH
adjustment covers retained genes in each contrast, with no adjustment across
groups or contrasts. It does not account for DA-guided selection. Treat
results from the same data used for DA as exploratory characterisation.

References: [Milo (Dann et al., 2022)](https://doi.org/10.1038/s41587-021-01033-z),
[miloR](https://github.com/MarioniLab/miloR),
[pertpy Milo](https://pertpy.scverse.org/en/stable/api/tools/pertpy.tools.Milo.html),
and [edgeR QL (Chen, Lun and Smyth, 2016)](https://doi.org/10.12688/f1000research.8987.2).

## Differential expression within individual neighbourhoods

MiloDE tests condition-associated expression within each selected
neighbourhood. Run it on existing Milo membership or construct membership
with a caller-supplied kNN graph and anchors. DA asks about the abundance
of that local cell state. Group markers and within-group DE use unions of
neighbourhoods.

```no_run
use bixverse_sc::prelude::{ScErrors, SingleCellReading};
use bixverse_sc::sc_analysis::milo_r::{MiloDeNhood, MiloDeParams, MiloRNhoods, de_nhoods};
use edge_rs::glm::test::Tested;

fn local_expression<S: SingleCellReading>(
    cells: &S,
    genes: &[usize],
    nhoods: &MiloRNhoods,
    sample_ids: &[usize],
    design: &[f64],
) -> Result<Vec<MiloDeNhood>, ScErrors> {
    // One design row per sample ID. Here the columns are intercept and condition.
    de_nhoods(
        cells, genes, nhoods, None, sample_ids, design, 2,
        &Tested::Coef(vec![1]), &MiloDeParams::default(),
    )
}
```

Pass a cell-major raw-count view, such as `InMemoryCounts::cells()`. Each
sample ID indexes a row of the design. Aggregate technical replicates under
the same ID and include donor blocking terms for paired observations. By
default a sample needs at least three cells in a neighbourhood. The fit
uses TMM and robust legacy edgeR QL. The `filterByExpr` defaults are
`min.count = 3` and `min.total.count = 4`, with each retained sample as
its own filter group as in R MiloDE. The supplied genes define the
library used for normalisation. Each result reports retained sample and
cell counts, a test status, and gene rows for tests that ran.

Both adjustments start from raw p-values. The first is BH across genes
within a neighbourhood. The second weights each neighbourhood by inverse
overlap summed across the neighbourhoods that tested the same gene,
including the neighbourhood itself. The overlap uses the full membership
of each neighbourhood. This follows the MarioniLab overlap rule.
Pertpy's `de_nhoods` uses k-th-neighbour distances for spatial adjustment.

For custom membership, choose a CPU backend with `KnnParams` and
`generate_knn_with_dist`, or supply adjacency generated on another backend.
`build_milo_nhoods` uses the undirected union of kNN edges.
`NhoodOrder::First` includes the anchor and its immediate neighbours.
`NhoodOrder::Second` adds cells reachable in two steps, counting each
cell once. Larger neighbourhoods can retain more samples and lose spatial
resolution. Existing `make_milor_nhoods` uses its original anchor
refinement and first-order membership.

`filter_redundant_nhoods` is optional. It returns original column indices
for a greedy cover, with ties going to the lowest column index. Passing
those indices to `de_nhoods` preserves anchor IDs and changes the
neighbourhoods contributing to spatial inference.

The mouse embryo example uses four biological samples from the data
distributed with [MarioniLab MiloDE](https://github.com/MarioniLab/miloDE).
From the workspace root, export the public raw counts and sample metadata
and run the native preprocessing, PCA, kNN, membership and DE:

```sh
Rscript dev/export_milo_embryo.R /path/to/miloDE/data/sce_mouseEmbryo.rda /tmp/milo-embryo
cargo run --release -p bixverse-sc --example milo_de_mouse_embryo -- /tmp/milo-embryo pipnn euclidean
```

Use `ivf cosine` to change the backend and distance. Append `da` to fit
abundance on the same neighbourhoods and compare the two sets of results.
The [original MiloDE preprint](https://doi.org/10.1101/2023.03.08.531744)
describes the local DE workflow.
