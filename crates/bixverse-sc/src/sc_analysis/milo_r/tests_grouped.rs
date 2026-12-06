use super::*;
use crate::sc_processing::knn::generate_knn_exhaustive;

/// Membership with overlap, an out-of-order duplicate, an isolate and an empty column.
fn fixture() -> MiloRNhoods {
    let nhoods_i = vec![0, 1, 2, 1, 2, 3, 2, 4, 5, 3, 6, 7, 1];
    let nhoods_j = vec![0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 0];
    MiloRNhoods {
        index_cells: vec![0, 1, 4, 6, 7, 8],
        nhoods_x: vec![1.0; nhoods_i.len()],
        nhoods_i,
        nhoods_j,
        n_cells: 9,
        kth_distances: vec![],
        sample_counts: vec![],
        nhood_overlap: vec![],
    }
}

/// Checks that overlap weights agree with DA under both kNN distance metrics.
#[test]
fn overlap_from_cosine_and_euclidean_knn() {
    let embedding = faer::mat![
        [1.0f32, 0.1],
        [1.0, 0.2],
        [1.0, 0.3],
        [0.1, 1.0],
        [0.2, 1.0],
        [0.3, 1.0],
    ];
    let mut params = MiloRParams {
        prop: 1.0,
        k_refine: 2,
        refinement_strategy: "approximate".into(),
        ..Default::default()
    };
    for metric in ["euclidean", "cosine"] {
        let knn = generate_knn_exhaustive(embedding.as_ref(), metric, 2, false).unwrap();
        params.knn_params.ann_dist = metric.into();
        let nhoods = make_milor_nhoods(
            embedding.as_ref(),
            &knn,
            &[0, 1, 2, 0, 1, 2],
            3,
            &params,
            42,
            0,
        )
        .unwrap();
        let graph = build_nhood_graph(&nhoods).unwrap();
        assert!(!graph.sizes().is_empty());
        for (hood, &expected) in nhoods.nhood_overlap.iter().enumerate() {
            let (_, weights) = graph.overlap().get_neighbours_raw(hood);
            assert_eq!(weights.iter().sum::<f64>(), expected);
        }
    }
}

#[test]
fn shared_cells_and_da_grouping() {
    let nhoods = fixture();
    let graph = build_nhood_graph(&nhoods).unwrap();
    assert_eq!(
        graph.overlap().get_neighbours(0),
        (vec![1, 2], &[2., 1.][..])
    );
    assert_eq!(graph.sizes(), &[3, 3, 3, 2, 1, 0]);

    let lfc = [1., 1.25, -2., 1., 2., 1.];
    let fdr = [0.01, 0.01, 0.01, 0.1, 0.01, 0.01];
    let groups = group_nhoods(&graph, &lfc, &fdr, 0.1, 1, Some(0.25), 42).unwrap();
    assert_eq!(
        groups.assignments(),
        &[Some(0), Some(0), Some(1), None, Some(2), None]
    );
    assert_eq!(
        groups.connectivity().get_neighbours(0),
        (vec![1], &[1.][..])
    );
    assert_eq!(groups.groups()[0].nhoods, [0, 1]);
    assert_eq!(groups.groups()[0].cells, [0, 1, 2, 3]);
    assert_eq!(groups.groups()[0].exclusive_cells, [0, 1, 3]);
    assert_eq!(groups.groups()[1].exclusive_cells, [4, 5]);
    assert_eq!(groups.da()[2], (-2., 0.01));

    let no_delta = group_nhoods(&graph, &lfc, &fdr, 0.1, 1, None, 42).unwrap();
    assert_eq!(no_delta.assignments(), groups.assignments());
    assert_eq!(no_delta.connectivity().get_edge_number(), 1);

    let pruned = group_nhoods(&graph, &lfc, &fdr, 0.1, 3, None, 42).unwrap();
    assert_ne!(pruned.assignments()[0], pruned.assignments()[1]);
    let pruned = group_nhoods(&graph, &lfc, &fdr, 0.1, 1, Some(0.24), 42).unwrap();
    assert_ne!(pruned.assignments()[0], pruned.assignments()[1]);
    assert!(
        group_nhoods(&graph, &lfc, &[f64::NAN; 6], 0.1, 1, None, 42)
            .unwrap()
            .groups()
            .is_empty()
    );
}
