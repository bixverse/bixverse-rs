//! hdWGCNA network preparation (gene selection, metacells, normalisation) against hdWGCNA 0.4.13.
//!
//! The toy data is rebuilt from the seeded LCG of `dev/gen_hdwgcna_prep_fixtures.R`. R draws the
//! metacells at random, so the fixture stores R's windows and what R computed from them; the
//! stages are checked one by one on that shared input.

use bixverse_methods::methods::coremo::intersection_size_sorted;
use bixverse_sc::mc_generation::cell_aggregation_utils::aggregate_meta_cells;
use bixverse_sc::mc_generation::hdwgcna_prep::*;
use bixverse_sc::prelude::*;
use bixverse_sc::sc_processing::knn::{KnnParams, build_nn_map, generate_knn_with_dist};
use bixverse_sc_data::store::in_memory::*;
use faer::Mat;
use rayon::prelude::*;
use tempfile::NamedTempFile;

#[allow(dead_code, clippy::excessive_precision, clippy::large_const_arrays)]
mod fx {
    include!("hdwgcna_prep_fixtures/mod.rs");
}

#[path = "common/hdwgcna_toy.rs"]
mod shared;

/// Absolute tolerance of the embedding checksum: the LCG sums agree to rounding.
const EMB_SUM_TOLERANCE: f64 = 1e-8;
/// Relative tolerance of the f32 normalised layer against R's f64 `datExpr`: one f32 epsilon,
/// the rounding the store contract puts on every value.
const NORM_RELATIVE_TOLERANCE: f64 = f32::EPSILON as f64;
/// Genes of the toy.
const N_GENES: usize = 120;
/// Embedding dimensions of the toy.
const DIMS: usize = 5;
/// Cells per cell type; each type splits evenly over two samples.
const TYPE_SIZES: [usize; 3] = [90, 130, 240];
/// Cap on candidate centres per group; far above what the toy groups need.
const MAX_ITER: usize = 5000;

/// The toy dataset of `dev/gen_hdwgcna_prep_fixtures.R`: CSR counts, embedding and annotations.
struct Toy {
    /// Raw counts, CSR order.
    values: Vec<u32>,
    /// Gene index of every value.
    indices: Vec<u32>,
    /// Row pointers, cells + 1 entries.
    indptr: Vec<usize>,
    /// Cells x dimensions.
    embedding: Mat<f32>,
    /// Cell type id of every cell.
    cell_type: Vec<usize>,
    /// Sample id (0 or 1) of every cell.
    sample: Vec<usize>,
}

/// Rebuilds the toy from the seeded LCG and checks it against the generator's checksums.
///
/// ### Returns
///
/// The toy dataset.
fn toy() -> Toy {
    let cell_type: Vec<usize> = TYPE_SIZES
        .iter()
        .enumerate()
        .flat_map(|(t, &n)| vec![t; n])
        .collect();
    let sample: Vec<usize> = TYPE_SIZES
        .iter()
        .flat_map(|&n| (0..n).map(move |i| usize::from(i >= n / 2)))
        .collect();
    let n_cells = cell_type.len();
    let mut rng = shared::Lcg(7);
    let (mut values, mut indices, mut indptr) = (Vec::new(), Vec::new(), vec![0usize]);
    for _ in 0..n_cells {
        for g in 0..N_GENES {
            let u = rng.unif();
            let (max, pow) = (1 + (g + 1) % 9, if (g + 1) % 2 == 1 { 16.0 } else { 2.0 });
            let count = (u.powf(pow) * max as f64).floor() as u32;
            if count > 0 {
                values.push(count);
                indices.push(g as u32);
            }
        }
        indptr.push(values.len());
    }
    let counts_sum: f64 = values.iter().map(|&v| v as f64).sum();
    assert_eq!(
        counts_sum,
        fx::COUNTS_SUM,
        "toy counts diverge from the R generator"
    );
    let shift = [0.0, 4.0, 8.0];
    let mut embedding = Mat::<f32>::zeros(n_cells, DIMS);
    let mut emb_sum = 0.0;
    for j in 0..n_cells {
        for d in 0..DIMS {
            let v = rng.gauss() + if d == 0 { shift[cell_type[j]] } else { 0.0 };
            emb_sum += v;
            embedding[(j, d)] = v as f32;
        }
    }
    assert!(
        (emb_sum - fx::EMB_SUM).abs() < EMB_SUM_TOLERANCE,
        "toy embedding diverges from the R generator"
    );
    Toy {
        values,
        indices,
        indptr,
        embedding,
        cell_type,
        sample,
    }
}

impl Toy {
    /// The counts as an in-memory cell-major reader source.
    ///
    /// ### Returns
    ///
    /// The counts, normalised to the store target size on read.
    fn counts(&self) -> InMemoryCounts<'_, u32, u32> {
        InMemoryCounts::new(
            &self.values,
            &self.indices,
            self.indptr.clone(),
            true,
            (self.cell_type.len(), N_GENES),
            NormLayer::Derived {
                target_size: shared::STORE_TARGET_SIZE,
            },
            None,
        )
        .unwrap()
    }
}

/// Largest number of cells shared by two windows.
///
/// ### Params
///
/// * `windows` - Cells of every metacell
///
/// ### Returns
///
/// The largest pairwise intersection, `0` for fewer than two windows.
fn max_pairwise_overlap(windows: &[Vec<usize>]) -> usize {
    let sorted: Vec<Vec<usize>> = windows
        .iter()
        .map(|w| {
            let mut w = w.clone();
            w.sort_unstable();
            w
        })
        .collect();
    sorted
        .par_iter()
        .enumerate()
        .map(|(i, a)| {
            sorted[i + 1..]
                .iter()
                .map(|b| intersection_size_sorted(a, b))
                .max()
                .unwrap_or(0)
        })
        .max()
        .unwrap_or(0)
}

/// Every cell of the toy, as when no cell failed QC.
fn every_cell(t: &Toy) -> Vec<usize> {
    (0..t.cell_type.len()).collect()
}

#[test]
fn test_gene_selection_matches_setup_for_wgcna() {
    let t = toy();
    let genes = select_genes_by_fraction(
        &t.counts().cells(),
        &every_cell(&t),
        &t.cell_type,
        fx::FRACTION,
    )
    .unwrap();
    assert_eq!(genes, fx::SELECTED_GENES.to_vec());
}

#[test]
fn test_gene_selection_rounds_half_to_even_like_r() {
    // one group of 90 cells: the threshold 0.05 * 90 = 4.5 rounds to 4 in R, 5 away from zero
    let t = toy();
    let only_a: Vec<usize> = t.cell_type.iter().map(|&c| usize::from(c != 0)).collect();
    let genes = select_genes_by_fraction(
        &t.counts().cells(),
        &every_cell(&t),
        &only_a[..90],
        fx::FRACTION,
    );
    assert!(genes.is_err(), "group labels must cover every kept cell");
    let reader_a = {
        let n = 90;
        InMemoryCounts::new(
            &t.values[..t.indptr[n]],
            &t.indices[..t.indptr[n]],
            t.indptr[..=n].to_vec(),
            true,
            (n, N_GENES),
            NormLayer::Derived {
                target_size: shared::STORE_TARGET_SIZE,
            },
            None,
        )
        .unwrap()
    };
    let first_90: Vec<usize> = (0..90).collect();
    let genes =
        select_genes_by_fraction(&reader_a.cells(), &first_90, &vec![0; 90], fx::FRACTION).unwrap();
    assert_eq!(genes, fx::SELECTED_GENES_A_ONLY.to_vec());
}

impl Toy {
    /// The counts as an on-disk cell-major store, for the path-based metacell entry point.
    ///
    /// ### Returns
    ///
    /// The temporary store file, deleted on drop.
    fn store(&self) -> NamedTempFile {
        let file = NamedTempFile::with_suffix(".bin").unwrap();
        shared::write_cell_store(
            &self.values,
            &self.indices,
            &self.indptr,
            N_GENES,
            file.path(),
        );
        file
    }

    /// Group id of every cell: cell type times two plus sample.
    ///
    /// ### Returns
    ///
    /// One group id per cell.
    fn group(&self) -> Vec<usize> {
        self.cell_type
            .iter()
            .zip(&self.sample)
            .map(|(c, s)| c * 2 + s)
            .collect()
    }
}

/// Windows of the cells of one group as the metacell builder gets them: exhaustive Euclidean kNN
/// of `k - 1` neighbours on the group's rows of the embedding, the cell itself last. Indices are
/// global.
///
/// ### Params
///
/// * `t` - The toy
/// * `cells` - Global indices of the group's cells
/// * `k` - Window size
///
/// ### Returns
///
/// One window per entry of `cells`, in the same order.
fn group_windows(t: &Toy, cells: &[usize], k: usize) -> Vec<Vec<usize>> {
    let sub = Mat::from_fn(cells.len(), DIMS, |i, j| t.embedding[(cells[i], j)]);
    let knn_params = KnnParams {
        knn_method: "exhaustive".to_owned(),
        ann_dist: "euclidean".to_owned(),
        k: k - 1,
        ..KnnParams::default()
    };
    let (knn, _) =
        generate_knn_with_dist(sub.as_ref(), &knn_params, false, false, 0, false).unwrap();
    build_nn_map(&knn)
        .iter()
        .map(|w| w.iter().map(|&n| cells[n]).collect())
        .collect()
}

#[test]
fn test_knn_windows_reproduce_hdwgcna_windows() {
    let t = toy();
    let k = fx::K;
    let per_group = |g: &str| -> Vec<usize> {
        let (ct, s) = (g.as_bytes()[0] - b'A', usize::from(g.as_bytes()[3] == b'2'));
        (0..t.cell_type.len())
            .filter(|&c| t.cell_type[c] == ct as usize && t.sample[c] == s)
            .collect()
    };
    for (m, window) in fx::METACELL_CELLS.chunks(k).enumerate() {
        let cells = per_group(fx::METACELL_GROUP[m]);
        let windows = group_windows(&t, &cells, k);
        let centre = *window.last().unwrap();
        let mut got = windows[cells.iter().position(|&c| c == centre).unwrap()].clone();
        let mut want = window.to_vec();
        got.sort_unstable();
        want.sort_unstable();
        assert_eq!(got, want, "metacell {m}");
    }
}

#[test]
fn test_hdwgcna_windows_satisfy_the_overlap_bound() {
    for group in ["A#S1", "A#S2", "B#S1", "B#S2", "C#S1", "C#S2"] {
        let windows: Vec<Vec<usize>> = fx::METACELL_CELLS
            .chunks(fx::K)
            .zip(fx::METACELL_GROUP)
            .filter(|(_, g)| *g == group)
            .map(|(w, _)| w.to_vec())
            .collect();
        assert!(max_pairwise_overlap(&windows) <= fx::MAX_SHARED, "{group}");
    }
}

#[test]
fn test_metacell_selection_respects_groups_and_overlap() {
    let t = toy();
    let group = t.group();
    let store = t.store();
    let params = MetacellParams {
        k: fx::K,
        max_shared: fx::MAX_SHARED,
        min_cells: fx::MIN_CELLS,
        target_metacells: 6,
        max_iter: MAX_ITER,
        seed: 1,
        ..MetacellParams::default()
    };
    let path = store.path().to_str().unwrap();
    let mc = build_metacells(path, &every_cell(&t), t.embedding.as_ref(), &group, &params).unwrap();
    assert_eq!(mc.windows.len(), mc.group.len());
    assert_eq!(mc.aggregated.shape, (mc.windows.len(), N_GENES));
    for g in 0..6 {
        let rows: Vec<usize> = (0..mc.group.len()).filter(|&m| mc.group[m] == g).collect();
        let windows: Vec<Vec<usize>> = rows.iter().map(|&m| mc.windows[m].clone()).collect();
        assert!(
            windows.len() > 1 && windows.len() <= 6,
            "group {g}: {}",
            windows.len()
        );
        assert!(max_pairwise_overlap(&windows) <= fx::MAX_SHARED);
        let cells: Vec<usize> = (0..group.len()).filter(|&c| group[c] == g).collect();
        let knn = group_windows(&t, &cells, fx::K);
        for w in &windows {
            assert_eq!(w.len(), fx::K);
            assert!(w.iter().all(|&c| group[c] == g));
            // a metacell is the kNN window of its centre, the last cell
            let centre = cells.iter().position(|&c| c == *w.last().unwrap()).unwrap();
            assert_eq!(w, &knn[centre]);
        }
    }
    let again =
        build_metacells(path, &every_cell(&t), t.embedding.as_ref(), &group, &params).unwrap();
    assert_eq!(again.windows, mc.windows, "same seed, same metacells");
}

#[test]
fn test_metacells_below_min_cells_are_dropped() {
    let t = toy();
    let group = t.group();
    let store = t.store();
    let params = MetacellParams {
        k: 10,
        max_shared: 3,
        min_cells: 50,
        target_metacells: 6,
        max_iter: MAX_ITER,
        seed: 1,
        ..MetacellParams::default()
    };
    let path = store.path().to_str().unwrap();
    let mc = build_metacells(path, &every_cell(&t), t.embedding.as_ref(), &group, &params).unwrap();
    assert!(
        !mc.group.contains(&0) && !mc.group.contains(&1),
        "A has 45 cells per sample"
    );
    assert!(mc.group.contains(&2));
}

/// Message of the `InvalidArgument` a call is expected to fail with; panics on anything else.
///
/// ### Params
///
/// * `res` - Result of the call
///
/// ### Returns
///
/// The error message, which tells the checks apart.
fn invalid_argument<T: std::fmt::Debug>(res: Result<T, ScErrors>) -> String {
    match res {
        Err(ScErrors::Core(CoreErrors::InvalidArgument(msg))) => msg,
        other => panic!("expected InvalidArgument, got {other:?}"),
    }
}

#[test]
fn test_gene_selection_rejects_bad_fraction_and_labels() {
    let t = toy();
    let counts = t.counts();
    for fraction in [-0.1, 1.1, f64::NAN] {
        let res =
            select_genes_by_fraction(&counts.cells(), &every_cell(&t), &t.cell_type, fraction);
        assert!(invalid_argument(res).contains("fraction"), "{fraction}");
    }
    let n = t.cell_type.len() - 1;
    let res = select_genes_by_fraction(
        &counts.cells(),
        &every_cell(&t),
        &t.cell_type[..n],
        fx::FRACTION,
    );
    assert!(invalid_argument(res).contains("group_of_cell has"));
}

#[test]
fn test_metacells_reject_k_below_two() {
    let t = toy();
    let store = t.store();
    let path = store.path().to_str().unwrap();
    for k in [0, 1] {
        let params = MetacellParams {
            k,
            ..MetacellParams::default()
        };
        let res = build_metacells(
            path,
            &every_cell(&t),
            t.embedding.as_ref(),
            &t.group(),
            &params,
        );
        assert!(invalid_argument(res).contains("k of at least two"), "{k}");
    }
}

#[test]
fn test_metacells_reject_a_group_smaller_than_k() {
    let t = toy();
    let store = t.store();
    let path = store.path().to_str().unwrap();
    // the A groups hold 45 cells; min_cells lets them through to the k check
    let params = MetacellParams {
        k: 50,
        min_cells: 0,
        ..MetacellParams::default()
    };
    let res = build_metacells(
        path,
        &every_cell(&t),
        t.embedding.as_ref(),
        &t.group(),
        &params,
    );
    assert!(invalid_argument(res).contains("group of 45 cells"));
}

#[test]
fn test_metacells_check_the_embedding_against_the_kept_cells() {
    let t = toy();
    let group = t.group();
    let store = t.store();
    let path = store.path().to_str().unwrap();
    let all = every_cell(&t);
    let n = t.embedding.nrows() - 1;
    let params = MetacellParams::default();
    let short = t.embedding.as_ref().subrows(0, n);
    // consistent with the group labels but not with the kept cells
    let res = build_metacells(path, &all, short, &group[..n], &params);
    assert!(invalid_argument(res).contains("kept cells"));
    // consistent with the kept cells but not with the group labels
    let res = build_metacells(path, &all, t.embedding.as_ref(), &group[..n], &params);
    assert!(invalid_argument(res).contains("group_of_cell has"));
    // inconsistent with both
    let res = build_metacells(path, &all, short, &group, &params);
    assert!(invalid_argument(res).contains("kept cells"));
}

#[test]
fn test_cells_to_keep_are_checked_against_the_store() {
    let t = toy();
    let store = t.store();
    let path = store.path().to_str().unwrap();
    let counts = t.counts();
    let n = t.cell_type.len();
    for bad in [vec![0, n], vec![0, 1, 1]] {
        let groups = vec![0; bad.len()];
        let res = select_genes_by_fraction(&counts.cells(), &bad, &groups, fx::FRACTION);
        invalid_argument(res);
        let embedding = t.embedding.as_ref().subrows(0, bad.len());
        let res = build_metacells(path, &bad, embedding, &groups, &MetacellParams::default());
        invalid_argument(res);
    }
}

#[test]
fn test_metacells_with_every_group_dropped_keep_the_gene_axis() {
    let t = toy();
    let group = t.group();
    let store = t.store();
    let path = store.path().to_str().unwrap();
    // first by min_cells, then by ending with fewer than two metacells
    for (min_cells, target_metacells) in [(usize::MAX, 6), (0, 1)] {
        let params = MetacellParams {
            k: 10,
            min_cells,
            target_metacells,
            ..MetacellParams::default()
        };
        let mc =
            build_metacells(path, &every_cell(&t), t.embedding.as_ref(), &group, &params).unwrap();
        assert!(mc.windows.is_empty() && mc.group.is_empty());
        assert_eq!(mc.aggregated.shape, (0, N_GENES));
        let dat: Mat<f64> = dense_normalised_layer(&mc.aggregated, &[], &[N_GENES - 1]).unwrap();
        assert_eq!((dat.nrows(), dat.ncols()), (0, 1));
    }
}

#[test]
fn test_normalised_metacell_expression_matches_hdwgcna_datexpr() {
    let t = toy();
    let windows: Vec<Vec<usize>> = fx::A_ROWS
        .iter()
        .map(|&m| fx::METACELL_CELLS[m * fx::K..(m + 1) * fx::K].to_vec())
        .collect();
    let refs: Vec<&[usize]> = windows.iter().map(Vec::as_slice).collect();
    let agg = aggregate_meta_cells(
        &t.counts().cells(),
        &refs,
        shared::STORE_TARGET_SIZE,
        N_GENES,
    )
    .unwrap();
    let rows: Vec<usize> = (0..windows.len()).collect();
    let dat: Mat<f64> = dense_normalised_layer(&agg, &rows, &fx::DATEXPR_GENES).unwrap();
    assert_eq!(
        (dat.nrows(), dat.ncols()),
        (fx::A_ROWS.len(), fx::DATEXPR_GENES.len())
    );
    // The store defines the normalised layer in f32 (`norm_value`), R computes in f64: the bound
    // is the f32 rounding of the value.
    let mut worst = 0.0f64;
    for i in 0..dat.nrows() {
        for j in 0..dat.ncols() {
            let want = fx::DATEXPR[i * dat.ncols() + j];
            let err = (dat[(i, j)] - want).abs();
            worst = worst.max(err / want.abs().max(1.0));
            assert!(
                err <= NORM_RELATIVE_TOLERANCE * want.abs().max(1.0),
                "({i},{j}): {} vs R {want}",
                dat[(i, j)]
            );
        }
    }
    println!("max relative |Rust - R| = {worst:e}");
}

#[test]
fn test_dense_normalised_layer_rejects_repeated_and_out_of_range_indices() {
    let t = toy();
    let refs: Vec<&[usize]> = vec![&[0, 1, 2], &[3, 4, 5]];
    let agg = aggregate_meta_cells(
        &t.counts().cells(),
        &refs,
        shared::STORE_TARGET_SIZE,
        N_GENES,
    )
    .unwrap();
    assert!(dense_normalised_layer::<f64>(&agg, &[0, 1], &[4, 4]).is_err());
    assert!(dense_normalised_layer::<f64>(&agg, &[0, 1], &[N_GENES]).is_err());
    assert!(dense_normalised_layer::<f64>(&agg, &[2], &[0]).is_err());
    // rows come out in the requested order
    let flipped: Mat<f32> = dense_normalised_layer(&agg, &[1, 0], &[4, 7]).unwrap();
    let plain: Mat<f32> = dense_normalised_layer(&agg, &[0, 1], &[4, 7]).unwrap();
    assert_eq!(flipped[(0, 0)], plain[(1, 0)]);
    assert_eq!(flipped[(1, 1)], plain[(0, 1)]);
}

/// Cells that fail QC stay in the store.
const JUNK_EVERY: usize = 25;

impl Toy {
    /// A copy with a junk cell, expressing every gene once, before every [`JUNK_EVERY`]-th cell,
    /// as QC filtering leaves them in the store. The embedding keeps one row per original cell.
    ///
    /// ### Returns
    ///
    /// The toy with the junk and the store index of every original cell.
    fn with_junk(&self) -> (Toy, Vec<usize>) {
        let (mut values, mut indices, mut indptr) = (Vec::new(), Vec::new(), vec![0usize]);
        let (mut cell_type, mut sample, mut keep) = (Vec::new(), Vec::new(), Vec::new());
        for c in 0..self.cell_type.len() {
            if c % JUNK_EVERY == 0 {
                values.extend(std::iter::repeat_n(1, N_GENES));
                indices.extend(0..N_GENES as u32);
                indptr.push(values.len());
                cell_type.push(0);
                sample.push(0);
            }
            keep.push(indptr.len() - 1);
            values.extend_from_slice(&self.values[self.indptr[c]..self.indptr[c + 1]]);
            indices.extend_from_slice(&self.indices[self.indptr[c]..self.indptr[c + 1]]);
            indptr.push(values.len());
            cell_type.push(self.cell_type[c]);
            sample.push(self.sample[c]);
        }
        let junk = Toy {
            values,
            indices,
            indptr,
            embedding: self.embedding.clone(),
            cell_type,
            sample,
        };
        (junk, keep)
    }
}

#[test]
fn test_gene_selection_ignores_cells_outside_cells_to_keep() {
    let t = toy();
    let (junk, keep) = t.with_junk();
    let counts = junk.counts();
    let genes =
        select_genes_by_fraction(&counts.cells(), &keep, &t.cell_type, fx::FRACTION).unwrap();
    assert_eq!(genes, fx::SELECTED_GENES.to_vec());
    // over every cell the junk detects every gene in its group
    let leaky = select_genes_by_fraction(
        &counts.cells(),
        &every_cell(&junk),
        &junk.cell_type,
        fx::FRACTION,
    )
    .unwrap();
    assert_ne!(leaky, fx::SELECTED_GENES.to_vec(), "the junk must matter");
}

#[test]
fn test_metacells_ignore_cells_outside_cells_to_keep() {
    let t = toy();
    let (junk, keep) = t.with_junk();
    let params = MetacellParams {
        k: fx::K,
        max_shared: fx::MAX_SHARED,
        min_cells: fx::MIN_CELLS,
        target_metacells: 6,
        max_iter: MAX_ITER,
        seed: 1,
        ..MetacellParams::default()
    };
    let (clean_store, junk_store) = (t.store(), junk.store());
    let want = build_metacells(
        clean_store.path().to_str().unwrap(),
        &every_cell(&t),
        t.embedding.as_ref(),
        &t.group(),
        &params,
    )
    .unwrap();
    let got = build_metacells(
        junk_store.path().to_str().unwrap(),
        &keep,
        t.embedding.as_ref(),
        &t.group(),
        &params,
    )
    .unwrap();
    // the same metacells, named by store index
    let renamed: Vec<Vec<usize>> = want
        .windows
        .iter()
        .map(|w| w.iter().map(|&c| keep[c]).collect())
        .collect();
    assert_eq!(got.group, want.group);
    assert_eq!(got.windows, renamed);
    assert!(got.aggregated.data == want.aggregated.data, "counts");
    assert!(
        got.aggregated.data_2 == want.aggregated.data_2,
        "normalised layer"
    );
    assert!(got.aggregated.indices == want.aggregated.indices);
}
