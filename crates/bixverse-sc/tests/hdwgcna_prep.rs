//! hdWGCNA network preparation (gene selection, metacells, normalisation) against hdWGCNA 0.4.13.
//!
//! The toy data is rebuilt from the seeded LCG of `dev/gen_hdwgcna_prep_fixtures.R`. R draws the
//! metacells at random, so the fixture stores R's windows and what R computed from them; the
//! stages are checked one by one on that shared input.

use bixverse_sc::mc_generation::hdwgcna_prep::*;
use bixverse_sc_data::store::in_memory::*;
use faer::Mat;

#[allow(dead_code, clippy::excessive_precision, clippy::large_const_arrays)]
mod fx {
    include!("hdwgcna_prep_fixtures/mod.rs");
}

const N_GENES: usize = 120;
const DIMS: usize = 5;
const TYPE_SIZES: [usize; 3] = [90, 130, 240];

struct Toy {
    values: Vec<u32>,
    indices: Vec<u32>,
    indptr: Vec<usize>,
    embedding: Mat<f32>,
    cell_type: Vec<usize>,
    sample: Vec<usize>,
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
    let mut rng = Lcg(7);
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
        (emb_sum - fx::EMB_SUM).abs() < 1e-8,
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
    fn counts(&self) -> InMemoryCounts<'_, u32, u32> {
        InMemoryCounts::new(
            &self.values,
            &self.indices,
            self.indptr.clone(),
            true,
            (self.cell_type.len(), N_GENES),
            NormLayer::Derived { target_size: 1e4 },
            None,
        )
        .unwrap()
    }
}

#[test]
fn test_gene_selection_matches_setup_for_wgcna() {
    let t = toy();
    let genes = select_genes_by_fraction(&t.counts().cells(), &t.cell_type, fx::FRACTION).unwrap();
    assert_eq!(genes, fx::SELECTED_GENES.to_vec());
}

#[test]
fn test_gene_selection_rounds_half_to_even_like_r() {
    // one group of 90 cells: the threshold 0.05 * 90 = 4.5 rounds to 4 in R, 5 away from zero
    let t = toy();
    let only_a: Vec<usize> = t.cell_type.iter().map(|&c| usize::from(c != 0)).collect();
    let genes = select_genes_by_fraction(&t.counts().cells(), &only_a[..90], fx::FRACTION);
    assert!(
        genes.is_err(),
        "group labels must cover every cell of the reader"
    );
    let reader_a = {
        let n = 90;
        InMemoryCounts::new(
            &t.values[..t.indptr[n]],
            &t.indices[..t.indptr[n]],
            t.indptr[..=n].to_vec(),
            true,
            (n, N_GENES),
            NormLayer::Derived { target_size: 1e4 },
            None,
        )
        .unwrap()
    };
    let genes = select_genes_by_fraction(&reader_a.cells(), &vec![0; 90], fx::FRACTION).unwrap();
    assert_eq!(genes, fx::SELECTED_GENES_A_ONLY.to_vec());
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
        let windows = group_knn_windows(t.embedding.as_ref(), &cells, k).unwrap();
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
    let group: Vec<usize> = t
        .cell_type
        .iter()
        .zip(&t.sample)
        .map(|(c, s)| c * 2 + s)
        .collect();
    let params = MetacellParams {
        k: fx::K,
        max_shared: fx::MAX_SHARED,
        min_cells: fx::MIN_CELLS,
        target_metacells: 6,
        max_iter: 5000,
        seed: 1,
    };
    let mc = build_metacells(t.embedding.as_ref(), &group, &params).unwrap();
    assert_eq!(mc.windows.len(), mc.group.len());
    for g in 0..6 {
        let windows: Vec<Vec<usize>> = mc
            .windows
            .iter()
            .zip(&mc.group)
            .filter(|(_, mg)| **mg == g)
            .map(|(w, _)| w.clone())
            .collect();
        assert!(
            windows.len() > 1 && windows.len() <= 6,
            "group {g}: {}",
            windows.len()
        );
        assert!(max_pairwise_overlap(&windows) <= fx::MAX_SHARED);
        for w in &windows {
            assert_eq!(w.len(), fx::K);
            assert!(w.iter().all(|&c| group[c] == g));
        }
    }
    let again = build_metacells(t.embedding.as_ref(), &group, &params).unwrap();
    assert_eq!(again.windows, mc.windows, "same seed, same metacells");
}

#[test]
fn test_metacells_below_min_cells_are_dropped() {
    let t = toy();
    let group: Vec<usize> = t
        .cell_type
        .iter()
        .zip(&t.sample)
        .map(|(c, s)| c * 2 + s)
        .collect();
    let params = MetacellParams {
        k: 10,
        max_shared: 3,
        min_cells: 50,
        target_metacells: 6,
        max_iter: 5000,
        seed: 1,
    };
    let mc = build_metacells(t.embedding.as_ref(), &group, &params).unwrap();
    assert!(
        !mc.group.contains(&0) && !mc.group.contains(&1),
        "A has 45 cells per sample"
    );
    assert!(mc.group.contains(&2));
}

#[test]
fn test_normalised_metacell_expression_matches_hdwgcna_datexpr() {
    let t = toy();
    let windows: Vec<Vec<usize>> = fx::A_ROWS
        .iter()
        .map(|&m| fx::METACELL_CELLS[m * fx::K..(m + 1) * fx::K].to_vec())
        .collect();
    let dat =
        normalised_metacell_expression(&t.counts().cells(), &windows, &fx::DATEXPR_GENES, 1e4)
            .unwrap();
    assert_eq!(
        (dat.nrows(), dat.ncols()),
        (fx::A_ROWS.len(), fx::DATEXPR_GENES.len())
    );
    for i in 0..dat.nrows() {
        for j in 0..dat.ncols() {
            let want = fx::DATEXPR[i * dat.ncols() + j];
            assert!(
                (dat[(i, j)] - want).abs() <= 1e-12 * want.abs().max(1.0),
                "({i},{j}): {} vs R {want}",
                dat[(i, j)]
            );
        }
    }
}
