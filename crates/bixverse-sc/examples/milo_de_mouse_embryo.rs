//! Native MiloDE on the public Tal1 chimera data distributed with MarioniLab
//! MiloDE. Export its raw counts and sample metadata with
//! `Rscript dev/export_milo_embryo.R /path/to/sce_mouseEmbryo.rda /tmp/milo-embryo`.
//! Run with `cargo run --release -p bixverse-sc --example milo_de_mouse_embryo --
//! /tmp/milo-embryo pipnn euclidean`. Use `ivf euclidean` for the same metric
//! with a different backend, or add `da` after the metric to compare Milo DA
//! on the same second-order neighbourhoods (Milo itself tests first-order ones).

use std::{env, error::Error, fs, path::Path, time::Instant};

use bixverse_methods::methods::dge_bulk::{EdgeRQlParams, run_edger_ql};
use bixverse_sc::sc_analysis::milo::{
    DeDesign, MiloDeParams, NhoodOrder, build_milo_nhoods, build_nhood_graph, de_nhoods,
    filter_redundant_nhoods, spatial_fdr,
};
use bixverse_sc::sc_processing::{
    knn::{KnnParams, generate_knn_with_dist, parse_knn_method},
    pca::{SingleCellPcaParams, pca_on_sc_sparse},
};
use bixverse_sc_data::{
    mtx::MtxReader,
    store::{
        gene_file::write_gene_file, quality::MinCellQuality, reader::ParallelSparseReader,
        v4::ChunkCodec,
    },
};
use edge_rs::glm::test::Tested;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let dir = Path::new(args.first().ok_or("pass the exported data directory")?);
    let params = KnnParams {
        knn_method: args.get(1).map_or("pipnn", String::as_str).to_owned(),
        ann_dist: args.get(2).map_or("euclidean", String::as_str).to_owned(),
        k: 30,
        ..Default::default()
    };
    if parse_knn_method(&params.knn_method).is_none() {
        return Err("unrecognised kNN backend".into());
    }
    let test_da = args.get(3).is_some_and(|arg| arg == "da");
    let sample_ids = fs::read_to_string(dir.join("samples.txt"))?
        .split_whitespace()
        .map(str::parse::<usize>)
        .collect::<Result<Vec<_>, _>>()?;
    let design = fs::read_to_string(dir.join("design.txt"))?
        .split_whitespace()
        .map(str::parse::<f64>)
        .collect::<Result<Vec<_>, _>>()?;
    let gene_names = fs::read_to_string(dir.join("genes.txt"))?;
    let gene_names: Vec<_> = gene_names.lines().collect();
    let n_coef = 2;
    let n_samples = design.len() / n_coef;
    let tested = Tested::Coef(vec![1]);

    let cell_path = dir.join("cells.bin");
    let gene_path = dir.join("genes.bin");
    let cell_path = cell_path.to_str().ok_or("data path must be UTF-8")?;
    let gene_path = gene_path.to_str().ok_or("data path must be UTF-8")?;
    let quality = MinCellQuality {
        min_unique_genes: 1,
        min_lib_size: 1,
        min_cells: 1,
        target_size: 1e4,
    };
    let mut mtx = MtxReader::new(dir.join("counts.mtx"), quality, false)?;
    let quality = mtx.parse_mtx_quality(false)?;
    mtx.process_mtx_and_write_bin(cell_path, &quality, false)?;
    write_gene_file(cell_path, gene_path, None, ChunkCodec::Lz4, false)?;
    let cells = ParallelSparseReader::new(cell_path)?;
    let genes = ParallelSparseReader::new(gene_path)?;
    let sample_ids: Vec<_> = quality
        .cells_to_keep
        .iter()
        .map(|&cell| sample_ids[cell])
        .collect();
    let all_cells: Vec<_> = (0..sample_ids.len()).collect();
    let all_genes: Vec<_> = (0..quality.genes_to_keep.len()).collect();
    println!(
        "{} retained cells, {} genes, {} biological samples",
        all_cells.len(),
        all_genes.len(),
        n_samples
    );
    let start = Instant::now();
    let (pcs, _, _) = pca_on_sc_sparse(
        &genes,
        &all_cells,
        &all_genes,
        30,
        &SingleCellPcaParams::default(),
        None,
        42,
        0,
    )?;
    println!("Sparse PCA (30 components) {:?}", start.elapsed());

    let start = Instant::now();
    let (knn, _) = generate_knn_with_dist(pcs.as_ref(), &params, false, false, 42, false)?;
    println!(
        "{} {} kNN (k={}) {:?}",
        params.knn_method,
        params.ann_dist,
        params.k,
        start.elapsed()
    );
    // Use fixed anchors to make the comparison between backends reproducible.
    let anchors: Vec<_> = all_cells.iter().copied().step_by(5).collect();
    for order in [NhoodOrder::First, NhoodOrder::Second] {
        let start = Instant::now();
        let nhoods = build_milo_nhoods(&knn, &anchors, &sample_ids, n_samples, order)?;
        println!("{order:?} construction {:?}", start.elapsed());
        let start = Instant::now();
        let graph = build_nhood_graph(&nhoods)?;
        println!("Overlap graph {:?}", start.elapsed());
        let mut sizes = graph.sizes().to_vec();
        sizes.sort_unstable();
        println!(
            "{} neighbourhoods, size min/median/max {}/{}/{}",
            sizes.len(),
            sizes[0],
            sizes[sizes.len() / 2],
            sizes[sizes.len() - 1]
        );
        if order == NhoodOrder::First {
            continue;
        }
        let start = Instant::now();
        let selected = filter_redundant_nhoods(&nhoods)?;
        println!(
            "Greedy cover kept {} anchors in {:?}",
            selected.len(),
            start.elapsed()
        );

        // Per-neighbourhood DE requires only raw counts, memberships and the design.
        let start = Instant::now();
        let results = de_nhoods(
            &cells,
            &all_genes,
            &nhoods,
            Some(&selected),
            &sample_ids,
            &DeDesign {
                design: design.clone(),
                n_coef,
                tested: tested.clone(),
            },
            &MiloDeParams::default(),
        )?;
        let tested_count = results.iter().filter(|hood| !hood.genes.is_empty()).count();
        let pairs = results.iter().map(|hood| hood.genes.len()).sum::<usize>();
        println!(
            "MiloDE {:?}: {tested_count}/{} tested neighbourhoods, {pairs} gene tests",
            start.elapsed(),
            results.len()
        );
        if let Some((hood, gene)) = results
            .iter()
            .flat_map(|hood| hood.genes.iter().map(move |gene| (hood, gene)))
            .min_by(|(_, a), (_, b)| a.spatial_fdr.total_cmp(&b.spatial_fdr))
        {
            println!(
                "Smallest spatial FDR: anchor {:?}, {}, log2FC {:.3}, within-neighbourhood BH {:.3e}, spatial FDR {:.3e}",
                hood.anchor,
                gene_names[quality.genes_to_keep[gene.gene]],
                gene.log_fc,
                gene.fdr,
                gene.spatial_fdr
            );
        }
        if test_da {
            let da = run_edger_ql(
                &nhoods.sample_counts,
                anchors.len(),
                n_samples,
                &design,
                n_coef,
                &tested,
                &EdgeRQlParams {
                    filter: false,
                    ..Default::default()
                },
            )?;
            let da_spatial = spatial_fdr(&da.p_val, &nhoods.nhood_overlap)?;
            let (mut da_only, mut de_only, mut both) = (0, 0, 0);
            for hood in &results {
                let da_hit = da_spatial[hood.nhood] < 0.1;
                let de_hit = hood
                    .genes
                    .iter()
                    .any(|gene| gene.spatial_fdr < 0.1 && gene.fdr < 0.1);
                match (da_hit, de_hit) {
                    (true, false) => da_only += 1,
                    (false, true) => de_only += 1,
                    (true, true) => both += 1,
                    _ => {}
                }
            }
            println!(
                "Among selected neighbourhoods, {da_only} meet only the DA threshold, {de_only} only the DE thresholds, {both} both (0.1)"
            );
        }
    }

    Ok(())
}
