use super::local_de::adjust_spatial;
use super::*;

#[test]
fn milode_spatial_uses_only_tested_neighbours_and_includes_diagonal() {
    let nhoods = MiloRNhoods {
        index_cells: vec![0, 1, 3, 5],
        nhoods_i: vec![0, 1, 2, 1, 2, 3, 3, 4, 5],
        nhoods_j: vec![0, 0, 0, 1, 1, 1, 2, 2, 3],
        nhoods_x: vec![1.0; 9],
        n_cells: 6,
        kth_distances: vec![],
        sample_counts: vec![],
        nhood_overlap: vec![],
    };
    let gene = |gene, p_value| MiloDeGene {
        gene,
        p_value,
        log_fc: 1.0,
        f_stat: 2.0,
        fdr: 0.9,
        spatial_fdr: f64::NAN,
    };
    let mut a = vec![
        vec![gene(0, 0.01), gene(1, 0.01), gene(3, 0.15), gene(4, 0.0)],
        vec![gene(0, 0.03), gene(2, 0.7), gene(4, 0.0)],
        vec![gene(0, 0.9), gene(1, 0.4), gene(4, 0.5)],
        vec![gene(3, 0.15)],
    ];
    adjust_spatial(&build_nhood_graph(&nhoods).unwrap(), &mut a).unwrap();
    let expected = [
        vec![0.035, 0.025, 0.15, 0.0],
        vec![0.7 * 0.03 / (0.2 + 1.0 / 6.0), 0.7, 0.0],
        vec![0.9, 0.4, 0.5],
        vec![0.15],
    ];
    for (genes, expected) in a.iter().zip(expected) {
        for (res, want) in genes.iter().zip(expected) {
            assert!((res.spatial_fdr - want).abs() < 1e-14);
            assert_eq!(res.fdr, 0.9);
        }
    }
}

#[test]
fn milode_preserves_pairs_and_neighbourhood_status() {
    use bixverse_sc_data::store::in_memory::{InMemoryCounts, NormLayer};
    use edge_rs::glm::test::Tested;

    let n_samples = 12;
    let n_genes = 48;
    let n_cells = n_samples * 4;
    let mut rng = StdRng::seed_from_u64(42);
    let mut data = Vec::new();
    let mut indices = Vec::new();
    let mut offsets = vec![0u64];
    for cell in 0..n_cells {
        for gene in 0..n_genes - 1 {
            let count = rng.random_range(3..18) + gene as u32 % 4;
            let treated = (cell / 4) % 2 == 1;
            let count = if (gene == 0 && treated) || (gene == 1 && !treated) {
                5 * count
            } else {
                count
            };
            data.push(count);
            indices.push(gene as u32);
        }
        offsets.push(data.len() as u64);
    }
    let counts = CompressedSparseData2::<u32, f32>::from_parts(
        data,
        indices,
        offsets,
        None,
        CompressedSparseFormat::Csr,
        (n_cells, n_genes),
    );
    let store = InMemoryCounts::new(
        &counts.data,
        &counts.indices,
        counts.indptr.iter().map(|&p| p as usize).collect(),
        true,
        counts.shape,
        NormLayer::Derived { target_size: 1e4 },
        Some(1e4),
    )
    .unwrap();
    let reader = store.cells();
    let mut nhoods = MiloRNhoods {
        index_cells: vec![0, 1, 2, 0],
        nhoods_i: Vec::new(),
        nhoods_j: Vec::new(),
        nhoods_x: Vec::new(),
        n_cells,
        kth_distances: vec![],
        sample_counts: vec![],
        nhood_overlap: vec![],
    };
    for cell in (0..n_cells).rev() {
        for (hood, keep) in [
            (0, true),
            (1, cell / 4 < 1),
            (2, cell % 4 < if cell / 4 == 11 { 2 } else { 3 }),
        ] {
            if keep {
                nhoods.nhoods_i.extend([cell, cell]);
                nhoods.nhoods_j.extend([hood, hood]);
                nhoods.nhoods_x.extend([1.0, 1.0]);
            }
        }
    }

    let sample_ids: Vec<_> = (0..n_cells).map(|c| c / 4).collect();
    let n_coef = 7;
    let design: Vec<_> = (0..n_samples)
        .flat_map(|sample| {
            let mut row = [0.0; 7];
            row[sample / 2] = 1.0; // Donor indicator.
            row[6] = (sample % 2) as f64;
            row
        })
        .collect();
    let tested = Tested::Contrast {
        values: vec![0., 0., 0., 0., 0., 0., 1.],
        n_contrasts: 1,
    };
    let genes: Vec<_> = (0..n_genes).rev().collect();
    let params = MiloDeParams::default();
    let run = |selection: &[usize], test: &Tested| {
        de_nhoods(
            &reader,
            &genes,
            &nhoods,
            Some(selection),
            &sample_ids,
            &design,
            n_coef,
            test,
            &params,
        )
    };
    let out = run(&[3, 2, 0, 1], &tested).unwrap();
    assert_eq!(
        out.iter().map(|h| h.nhood).collect::<Vec<_>>(),
        [3, 2, 0, 1]
    );
    assert_eq!(out[0].status, MiloDeStatus::Empty);
    assert_eq!(out[3].status, MiloDeStatus::InsufficientSamples);
    assert_eq!(out[1].samples, (0..11).map(|s| (s, 3)).collect::<Vec<_>>());
    assert_eq!(out[1].status, MiloDeStatus::Tested);
    assert_eq!(out[2].status, MiloDeStatus::Tested);
    assert_eq!(out[2].genes.len(), n_genes - 1);
    assert!(out[2].genes[0].log_fc > 1.0 && out[2].genes[0].fdr < 0.05);
    assert!(out[2].genes[1].log_fc < -1.0 && out[2].genes[1].fdr < 0.05);
    let single = run(&[0], &tested).unwrap();
    assert_eq!(single[0].genes[0].p_value, out[2].genes[0].p_value);
    assert_eq!(single[0].genes[0].p_value, single[0].genes[0].spatial_fdr);
    assert!(run(&[0, 0], &tested).is_err());
    assert!(run(&[0], &Tested::Coef(vec![n_coef])).is_err());
}
