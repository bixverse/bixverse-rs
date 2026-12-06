//! Gates the pseudobulk join, not edgeR.
//!
//! `tests/edger_bulk.rs` already checks the quasi-likelihood chain against
//! edgeR 4.8.2. What is left to pin here is that the cells are summed into the
//! samples the caller asked for, in the orientation the chain wants, and that
//! the design rows line up with the columns that come out. Getting the
//! transpose wrong still fits a model, it just fits the wrong one.

#![cfg(feature = "single-cell")]

use edge_rs::glm::test::Tested;
use rand::prelude::*;

use bixverse_rs::methods::dge_bulk::{EdgeRQlParams, run_edger_ql};
use bixverse_rs::prelude::*;
use bixverse_rs::single_cell::sc_analysis::milo_r::{
    MiloRNhoods, build_nhood_graph, group_nhoods, nhood_group_dge, nhood_group_markers,
};
use bixverse_rs::single_cell::sc_analysis::pseudobulk_dge::pseudobulk_dge;
use bixverse_rs::single_cell::sc_data::store::in_memory::InMemoryCounts;

////////////////
// Dimensions //
////////////////

/// Genes in the fixture.
const N_GENES: usize = 120;
/// Pseudobulk samples, six per group.
const N_SAMPLES: usize = 12;
/// Cells per sample.
const CELLS_PER_SAMPLE: usize = 40;
/// Total cells.
const N_CELLS: usize = N_SAMPLES * CELLS_PER_SAMPLE;
/// Intercept and group.
const N_COEF: usize = 2;
/// Every this-many-th gene carries the planted group effect.
const PLANTED_STRIDE: usize = 20;
/// Fixture seed.
const SEED: u64 = 3;
/// FDR cut-off a planted gene has to clear.
const FDR_CUTOFF: f64 = 0.05;

/////////////
// Fixture //
/////////////

/// A synthetic experiment plus the aggregate computed by hand.
struct Fixture {
    /// Counts as CSC over `(cells, genes)`.
    matrix: CompressedSparseData2<u32, f32>,
    /// Cell indices per pseudobulk sample.
    sample_cells: Vec<Vec<usize>>,
    /// Hand-summed counts, gene-major and row-major.
    aggregate: Vec<f64>,
    /// Design, row-major `N_SAMPLES * N_COEF`.
    design: Vec<f64>,
}

/// Builds the fixture.
///
/// Cells are handed to samples out of order, so a join that assumed the cells
/// were already grouped would sum the wrong ones.
///
/// ### Params
///
/// * `seed` - Seed for reproducibility
/// * `planted` - Whether to simulate a condition effect
///
/// ### Returns
///
/// The [Fixture].
fn build(seed: u64, planted: bool) -> Fixture {
    let mut rng = StdRng::seed_from_u64(seed);

    let mut order: Vec<usize> = (0..N_CELLS).collect();
    order.shuffle(&mut rng);
    let sample_cells: Vec<Vec<usize>> = order
        .chunks(CELLS_PER_SAMPLE)
        .map(|chunk| chunk.to_vec())
        .collect();

    let sample_of: Vec<usize> = {
        let mut out = vec![0; N_CELLS];
        for (sample, cells) in sample_cells.iter().enumerate() {
            for &cell in cells {
                out[cell] = sample;
            }
        }
        out
    };

    let mut dense = vec![0.0_f64; N_GENES * N_CELLS];
    for gene in 0..N_GENES {
        // Every `PLANTED_STRIDE`th gene is higher in the second group, the
        // rest is noise. Six of a hundred and twenty, deliberately: plant the effect in
        // a fifth of the panel instead and the extra counts move the library
        // sizes enough that TMM cannot fully undo it, at which point unaffected
        // genes come out looking down in the second group. That is real
        // compositional bias rather than a bug, but it is not what this test is
        // for.
        let base = 2 + (gene % 9);
        for cell in 0..N_CELLS {
            let group = sample_of[cell] / (N_SAMPLES / 2);
            let ceiling = if planted && gene % PLANTED_STRIDE == 0 && group == 1 {
                base * 5
            } else {
                base
            };
            dense[gene * N_CELLS + cell] = rng.random_range(0..ceiling) as f64;
        }
    }

    let mut data: Vec<u32> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut indptr: Vec<u64> = vec![0];
    for gene in 0..N_GENES {
        for cell in 0..N_CELLS {
            let count = dense[gene * N_CELLS + cell];
            if count > 0.0 {
                data.push(count as u32);
                indices.push(cell as u32);
            }
        }
        indptr.push(data.len() as u64);
    }

    let library: Vec<f64> = (0..N_CELLS)
        .map(|cell| (0..N_GENES).map(|g| dense[g * N_CELLS + cell]).sum())
        .collect();
    let data_2: Vec<f32> = indices
        .iter()
        .zip(data.iter())
        .map(|(&cell, &count)| {
            let lib = library[cell as usize].max(1.0);
            ((count as f64 / lib) * 1e4).ln_1p() as f32
        })
        .collect();

    let matrix = CompressedSparseData2::from_parts(
        data,
        indices,
        indptr,
        Some(data_2),
        CompressedSparseFormat::Csc,
        (N_CELLS, N_GENES),
    );

    let mut aggregate = vec![0.0_f64; N_GENES * N_SAMPLES];
    for gene in 0..N_GENES {
        for (sample, cells) in sample_cells.iter().enumerate() {
            aggregate[gene * N_SAMPLES + sample] =
                cells.iter().map(|&cell| dense[gene * N_CELLS + cell]).sum();
        }
    }

    let design: Vec<f64> = (0..N_SAMPLES)
        .flat_map(|s| [1.0, (s / (N_SAMPLES / 2)) as f64])
        .collect();

    Fixture {
        matrix,
        sample_cells,
        aggregate,
        design,
    }
}

///////////
// Tests //
///////////

/// The join is the aggregation and nothing else.
#[test]
fn test_pseudobulk_dge_matches_the_hand_aggregate() {
    let f = build(SEED, true);
    let in_memory = InMemoryCounts::from_sparse(&f.matrix, None).expect("reader failed");
    let reader = in_memory.genes();
    let genes: Vec<usize> = (0..N_GENES).collect();
    let params = EdgeRQlParams::default();
    let tested = Tested::Coef(vec![1]);

    let got = pseudobulk_dge(
        &reader,
        &genes,
        &f.sample_cells,
        &f.design,
        N_COEF,
        &tested,
        &params,
        0,
    )
    .expect("pseudobulk_dge failed");

    let want = run_edger_ql(
        &f.aggregate,
        N_GENES,
        N_SAMPLES,
        &f.design,
        N_COEF,
        &tested,
        &params,
    )
    .expect("run_edger_ql failed");

    assert_eq!(got.genes_to_keep, want.genes_to_keep);
    assert_eq!(got.log_fc, want.log_fc);
    assert_eq!(got.log_cpm, want.log_cpm);
    assert_eq!(got.f_stat, want.f_stat);
    assert_eq!(got.p_val, want.p_val);
    assert_eq!(got.fdr, want.fdr);
}

/// The planted genes are the ones that come out.
///
/// Not a power check, just enough to catch a transposed aggregate: a design
/// applied to the wrong axis would find nothing at all.
#[test]
fn test_pseudobulk_dge_finds_the_planted_genes() {
    let f = build(SEED, true);
    let in_memory = InMemoryCounts::from_sparse(&f.matrix, None).expect("reader failed");
    let reader = in_memory.genes();
    let genes: Vec<usize> = (0..N_GENES).collect();

    let got = pseudobulk_dge(
        &reader,
        &genes,
        &f.sample_cells,
        &f.design,
        N_COEF,
        &Tested::Coef(vec![1]),
        &EdgeRQlParams::default(),
        0,
    )
    .expect("pseudobulk_dge failed");

    let kept: Vec<usize> = got
        .genes_to_keep
        .iter()
        .enumerate()
        .filter(|(_, k)| **k)
        .map(|(gene, _)| gene)
        .collect();

    let hits: Vec<usize> = (0..kept.len())
        .filter(|&i| got.fdr[i] < FDR_CUTOFF)
        .map(|i| kept[i])
        .collect();

    let planted: Vec<usize> = (0..N_GENES).step_by(PLANTED_STRIDE).collect();
    for &gene in &planted {
        assert!(
            hits.contains(&gene),
            "planted gene {gene} was missed: {hits:?}"
        );
    }
    // A five per cent false discovery rate is a promise about the proportion of
    // hits that are wrong, not a promise that none of them are, so a stray gene
    // or two here is the method working rather than failing.
    assert!(
        hits.len() <= planted.len() + 2,
        "too many genes came out for the effect planted: {hits:?}"
    );
}

/// A design that does not match the samples has to say so.
#[test]
fn test_pseudobulk_dge_rejects_a_mismatched_design() {
    let f = build(SEED, true);
    let in_memory = InMemoryCounts::from_sparse(&f.matrix, None).expect("reader failed");
    let reader = in_memory.genes();
    let genes: Vec<usize> = (0..N_GENES).collect();

    assert!(matches!(
        pseudobulk_dge(
            &reader,
            &genes,
            &f.sample_cells,
            &f.design[..N_COEF],
            N_COEF,
            &Tested::Coef(vec![1]),
            &EdgeRQlParams::default(),
            0,
        ),
        Err(ScErrors::Methods(MethodsErrors::DgeShapeMismatch {
            name: "design",
            ..
        }))
    ));
}

/// Tests donor pairing and count sums against independently constructed inputs.
#[test]
fn milo_group_de_matches_hand_aggregated_counts() {
    check_milo_group_de(true);
}

/// Checks that the same paired and within-group designs yield no hits under a seeded null.
#[test]
fn milo_group_de_null() {
    check_milo_group_de(false);
}

/// Checks both grouping-to-edgeR joins on the synthetic fixture.
fn check_milo_group_de(planted: bool) {
    let f = build(SEED, planted);
    let half = N_SAMPLES / 2;
    let mut sample_of = vec![0; N_CELLS];
    let mut paired_ids = vec![0; N_CELLS];
    let mut nhoods_i = Vec::new();
    let mut nhoods_j = Vec::new();
    for (sample, cells) in f.sample_cells.iter().enumerate() {
        for &cell in cells {
            sample_of[cell] = sample;
            paired_ids[cell] = sample % half;
            // Each cell is found twice in its group of adjacent neighbourhoods.
            for hood in [2 * (sample / half), 2 * (sample / half) + 1] {
                nhoods_i.push(cell);
                nhoods_j.push(hood);
            }
        }
    }
    let nhoods = MiloRNhoods {
        index_cells: (0..4).collect(),
        nhoods_x: vec![1.0; nhoods_i.len()],
        nhoods_i,
        nhoods_j,
        n_cells: N_CELLS,
        kth_distances: vec![],
        sample_counts: vec![],
        nhood_overlap: vec![],
    };
    let graph = build_nhood_graph(&nhoods).unwrap();
    let groups = group_nhoods(
        &graph,
        &[-1., -1., 1., 1.],
        &[0.01; 4],
        0.1,
        1,
        None,
        SEED as usize,
    )
    .unwrap();
    let in_memory = InMemoryCounts::from_sparse(&f.matrix, None).unwrap();
    let reader = in_memory.genes();
    let genes: Vec<_> = (0..N_GENES).collect();
    let params = EdgeRQlParams::default();

    let got = nhood_group_markers(
        &reader,
        &genes,
        &groups,
        1,
        Some(0),
        &paired_ids,
        &params,
        0,
    )
    .unwrap();
    assert_eq!(got.sample_ids, (0..half).collect::<Vec<_>>());
    assert_eq!(got.cell_counts, vec![CELLS_PER_SAMPLE; N_SAMPLES]);

    let n_coef = half + 1;
    let mut design = vec![0.0; N_SAMPLES * n_coef];
    for row in 0..N_SAMPLES {
        design[row * n_coef + row % half] = 1.0;
        design[row * n_coef + half] = (row / half) as f64;
    }
    let want = run_edger_ql(
        &f.aggregate,
        N_GENES,
        N_SAMPLES,
        &design,
        n_coef,
        &Tested::Coef(vec![half]),
        &params,
    )
    .unwrap();
    assert_eq!(got.dge.genes_to_keep, want.genes_to_keep);
    for (got, want) in got.dge.log_fc.iter().zip(want.log_fc) {
        assert!((got - want).abs() < 1e-8);
    }
    for (got, want) in got.dge.p_val.iter().zip(want.p_val) {
        assert!((got - want).abs() < 1e-8);
    }
    for (i, gene) in (0..N_GENES)
        .filter(|&g| got.dge.genes_to_keep[g])
        .enumerate()
    {
        if planted && gene % PLANTED_STRIDE == 0 {
            assert!(got.dge.log_fc[i] > 1.0 && got.dge.fdr[i] < FDR_CUTOFF);
        }
    }
    assert!(
        nhood_group_markers(
            &reader,
            &genes,
            &groups,
            1,
            Some(0),
            &vec![0; N_CELLS],
            &params,
            0
        )
        .is_err()
    );

    if !planted {
        assert!(got.dge.fdr.iter().all(|&fdr| fdr >= FDR_CUTOFF));
    }

    // Combine all neighbourhoods into a single connected group for within-group DE.
    let mut whole = nhoods.clone();
    whole.index_cells = vec![0];
    whole.nhoods_j.fill(0);
    let graph = build_nhood_graph(&whole).unwrap();
    let groups = group_nhoods(&graph, &[1.0], &[0.01], 0.1, 1, None, SEED as usize).unwrap();
    let got = nhood_group_dge(
        &reader,
        &genes,
        &groups,
        0,
        &sample_of,
        &f.design,
        N_COEF,
        &Tested::Contrast {
            values: vec![0.0, 1.0],
            n_contrasts: 1,
        },
        &params,
        0,
    )
    .unwrap();
    assert_eq!(got.sample_ids.len(), N_SAMPLES);
    assert_eq!(got.cell_counts, vec![CELLS_PER_SAMPLE; N_SAMPLES]);
    if planted {
        assert!(got.dge.log_fc[0] > 1.0 && got.dge.fdr[0] < FDR_CUTOFF);
    } else {
        assert!(got.dge.fdr.iter().all(|&fdr| fdr >= FDR_CUTOFF));
    }
}
