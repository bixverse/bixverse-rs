//! Harmony-corrected module eigengenes (`BatchCorrection`) on a planted data set.
//!
//! Three modules of 30 genes and a 40-gene unstructured set are drawn for 600 cells in three
//! batches. Each module has a biological factor (shifted by cell type) and an additive batch
//! shift along the same gene loadings, so the uncorrected eigengene separates the batches and the
//! corrected one must not. Agreement with R's `ModuleEigengenes(group.by.vars)` on the real Zhou
//! subsets needs the R outputs, so that test is ignored by default.

use bixverse_core::core::math::vector_helpers::pearson_correlation;
use bixverse_methods::methods::module_programmes::*;
use bixverse_sc::mc_generation::hdwgcna_modules::*;
use bixverse_sc::sc_batch_correction::harmony_v2::HarmonyParamsV2;
use bixverse_sc_data::store::in_memory::*;
use rustc_hash::FxHashMap;

#[path = "common/hdwgcna_toy.rs"]
mod toy;
use toy::Lcg;

const TARGET: f64 = 1e4;
const MODULE_SIZE: usize = 30;
const N_MODULES: usize = 3;
const N_GENES: usize = 130;
const BATCH_SHIFT: [f64; 3] = [0.0, 1.2, -1.2];

struct Planted {
    values: Vec<u32>,
    indices: Vec<u32>,
    indptr: Vec<usize>,
    batch: Vec<usize>,
    /// Biological factor of every module, cells x modules.
    factor: Vec<[f64; N_MODULES]>,
}

impl Planted {
    /// `n_cells` cells, batches and cell types alternate so neither is confounded with the other.
    fn new(n_cells: usize, n_batches: usize, shift: bool, seed: u64) -> Self {
        let mut rng = Lcg(seed);
        let (mut values, mut indices, mut indptr) = (Vec::new(), Vec::new(), vec![0usize]);
        let batch: Vec<usize> = (0..n_cells).map(|c| c % n_batches).collect();
        let mut factor = Vec::new();
        for (c, &b) in batch.iter().enumerate() {
            let cell_type = (c / n_batches) % 2;
            let mut z = [0.0; N_MODULES];
            for zm in z.iter_mut() {
                *zm = rng.gauss() + 1.5 * cell_type as f64;
            }
            factor.push(z);
            for g in 0..N_GENES {
                let mut mu = 2.0 + (g % 5) as f64 * 0.5;
                if g < N_MODULES * MODULE_SIZE {
                    let load = 1.0 + 0.1 * (g % 4) as f64;
                    let batch_shift = if shift { BATCH_SHIFT[b % 3] } else { 0.0 };
                    mu += load * (z[g / MODULE_SIZE] + batch_shift);
                }
                let count = (mu + 0.7 * rng.gauss()).max(0.0).floor() as u32;
                if count > 0 {
                    values.push(count);
                    indices.push(g as u32);
                }
            }
            indptr.push(values.len());
        }
        Self {
            values,
            indices,
            indptr,
            batch,
            factor,
        }
    }

    /// Every cell, as when no cell failed QC.
    fn cells(&self) -> Vec<usize> {
        (0..self.batch.len()).collect()
    }

    fn counts(&self) -> InMemoryCounts<'_, u32, u32> {
        InMemoryCounts::new(
            &self.values,
            &self.indices,
            self.indptr.clone(),
            true,
            (self.batch.len(), N_GENES),
            NormLayer::Derived {
                target_size: TARGET as f32,
            },
            None,
        )
        .unwrap()
    }

    /// Three modules and the unstructured genes as programme 3.
    fn sets() -> Vec<Vec<usize>> {
        let mut sets: Vec<Vec<usize>> = (0..N_MODULES)
            .map(|m| (m * MODULE_SIZE..(m + 1) * MODULE_SIZE).collect())
            .collect();
        sets.push((N_MODULES * MODULE_SIZE..N_GENES).collect());
        sets
    }
}

/// Share of the variance of `x` explained by `groups`.
fn eta2(x: &[f64], groups: &[usize]) -> f64 {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let total: f64 = x.iter().map(|v| (v - mean).powi(2)).sum();
    let k = groups.iter().max().unwrap() + 1;
    let (mut sum, mut cnt) = (vec![0.0; k], vec![0.0; k]);
    for (v, &g) in x.iter().zip(groups) {
        sum[g] += v;
        cnt[g] += 1.0;
    }
    let between: f64 = (0..k)
        .filter(|&g| cnt[g] > 0.0)
        .map(|g| cnt[g] * (sum[g] / cnt[g] - mean).powi(2))
        .sum();
    between / total
}

fn cor(a: &[f64], b: &[f64]) -> f64 {
    pearson_correlation(a, b).unwrap()
}

fn col(m: &faer::Mat<f64>, j: usize) -> Vec<f64> {
    (0..m.nrows()).map(|i| m[(i, j)]).collect()
}

fn run(
    p: &Planted,
    labels: &[Vec<usize>],
    seed: u32,
    budget: Option<usize>,
) -> Result<ModuleEigengenes, bixverse_sc::errors::ScErrors> {
    let batch = BatchCorrection {
        labels,
        params: None,
        seed,
    };
    single_cell_module_eigengenes(
        &p.counts().cells(),
        &p.cells(),
        &Planted::sets(),
        TARGET,
        10.0,
        budget,
        Some(&batch),
    )
}

#[test]
fn test_no_batch_has_no_corrected_eigengenes() {
    let p = Planted::new(120, 3, true, 5);
    let me = single_cell_module_eigengenes(
        &p.counts().cells(),
        &p.cells(),
        &Planted::sets(),
        TARGET,
        10.0,
        None,
        None,
    )
    .unwrap();
    assert!(me.corrected.is_none());
    assert!(me.not_corrected.is_empty());
    assert_eq!(me.for_kme().nrows(), 120);
    assert_eq!(me.for_kme().ncols(), 4);
}

#[test]
fn test_planted_batch_effect_is_removed() {
    let p = Planted::new(600, 3, true, 7);
    let me = run(&p, std::slice::from_ref(&p.batch), 1, None).unwrap();
    let corrected = me.corrected.as_ref().expect("batch given");
    let cell_type: Vec<usize> = (0..600).map(|c| (c / 3) % 2).collect();
    for m in 0..N_MODULES {
        let before = eta2(&col(&me.uncorrected, m), &p.batch);
        let after = eta2(&col(corrected, m), &p.batch);
        assert!(before > 0.1, "module {m}: planted batch share {before}");
        // default theta and k mirror R and leave residual batch share (0.163 to 0.132 here)
        assert!(
            after < 0.9 * before,
            "module {m}: batch share {before} -> {after}"
        );
        let ct_before = eta2(&col(&me.uncorrected, m), &cell_type);
        let ct_after = eta2(&col(corrected, m), &cell_type);
        assert!(
            ct_after >= 0.9 * ct_before,
            "module {m}: cell-type share {ct_before} -> {ct_after}"
        );
        let planted: Vec<f64> = p.factor.iter().map(|z| z[m]).collect();
        let r = cor(&col(corrected, m), &planted).abs();
        let r_raw = cor(&col(&me.uncorrected, m), &planted).abs();
        assert!(r > r_raw, "module {m}: |r| with the factor {r_raw} -> {r}");
    }
}

#[test]
fn test_corrected_eigengene_has_the_uncorrected_sign() {
    let p = Planted::new(600, 3, true, 7);
    let me = run(&p, std::slice::from_ref(&p.batch), 1, None).unwrap();
    let corrected = me.corrected.as_ref().unwrap();
    for m in 0..N_MODULES {
        assert!(
            cor(&col(corrected, m), &col(&me.uncorrected, m)) > 0.0,
            "module {m}"
        );
    }
}

#[test]
fn test_same_seed_gives_the_same_corrected_eigengenes() {
    let p = Planted::new(300, 3, true, 3);
    let a = run(&p, std::slice::from_ref(&p.batch), 4, None)
        .unwrap()
        .corrected
        .unwrap();
    let b = run(&p, std::slice::from_ref(&p.batch), 4, None)
        .unwrap()
        .corrected
        .unwrap();
    assert!((0..a.nrows()).all(|i| (0..a.ncols()).all(|j| a[(i, j)] == b[(i, j)])));
}

#[test]
fn test_for_kme_prefers_the_corrected_eigengenes() {
    let p = Planted::new(300, 3, true, 3);
    let me = run(&p, std::slice::from_ref(&p.batch), 1, None).unwrap();
    assert!(std::ptr::eq(me.for_kme(), me.corrected.as_ref().unwrap()));
}

#[test]
fn test_batch_without_variables_or_one_level_or_wrong_length_is_an_error() {
    let p = Planted::new(120, 3, true, 5);
    assert!(run(&p, &[], 1, None).is_err());
    assert!(run(&p, &[vec![0; 120]], 1, None).is_err(), "one level");
    let err = run(&p, &[vec![0, 1, 2]], 1, None).err().expect("length");
    assert!(err.to_string().contains("120"), "{err}");
}

/// A budget below one module's projection is refused naming the module and the bytes; one just
/// above it splits the modules into single-module groups, one pass over the cells each, and gives
/// exactly the eigengenes of the unbudgeted run.
#[test]
fn test_projection_budget_names_the_module_and_grouping_does_not_change_results() {
    let n = 2400;
    let p = Planted::new(n, 3, true, 5);
    let labels = std::slice::from_ref(&p.batch);
    // modules of 30 genes give 29 PCs, the 40-gene set 39; a row adds one mean column
    let widest = 8 * n * 40;
    // two threads; the cross-product pass needs about 0.6 MB here (triangles, the 40-gene module's
    // dense copy, the tile of cells), below one module's projection at this many cells
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    pool.install(|| {
        let err = run(&p, labels, 1, Some(widest - 1))
            .err()
            .expect("over budget");
        let msg = err.to_string();
        assert!(
            msg.contains(&widest.to_string()) && msg.contains(&(widest - 1).to_string()),
            "{msg}"
        );
        let free = run(&p, labels, 1, None).unwrap();
        let grouped = run(&p, labels, 1, Some(widest)).unwrap();
        assert_eq!(free.not_corrected, grouped.not_corrected);
        assert!(free.uncorrected == grouped.uncorrected);
        assert!(free.corrected == grouped.corrected);
    });
}

#[test]
fn test_few_cells_floor_k_at_one() {
    let p = Planted::new(12, 2, true, 9);
    let me = run(&p, std::slice::from_ref(&p.batch), 1, None).unwrap();
    let corrected = me.corrected.unwrap();
    assert!((0..12).all(|i| (0..4).all(|j| corrected[(i, j)].is_finite())));
}

#[test]
fn test_small_and_constant_modules_keep_their_uncorrected_eigengene() {
    let mut p = Planted::new(240, 3, true, 5);
    // genes of the last programme are never expressed, so that module is constant
    let last = (N_GENES - 4) as u32;
    let (mut v, mut i, mut ptr) = (Vec::new(), Vec::new(), vec![0usize]);
    for c in 0..240 {
        for k in p.indptr[c]..p.indptr[c + 1] {
            if p.indices[k] < last {
                v.push(p.values[k]);
                i.push(p.indices[k]);
            }
        }
        ptr.push(v.len());
    }
    (p.values, p.indices, p.indptr) = (v, i, ptr);
    // programme 0: two genes (under three, skipped); 1: constant; 2: an ordinary module
    let sets = vec![
        vec![0, 1],
        (last as usize..N_GENES).collect(),
        (60..90).collect(),
    ];
    let labels = [p.batch.clone()];
    let batch = BatchCorrection {
        labels: &labels,
        params: None,
        seed: 1,
    };
    let me = single_cell_module_eigengenes(
        &p.counts().cells(),
        &p.cells(),
        &sets,
        TARGET,
        10.0,
        None,
        Some(&batch),
    )
    .unwrap();
    let corrected = me.corrected.as_ref().unwrap();
    for j in 0..2 {
        assert!(
            (0..240).all(|c| corrected[(c, j)] == me.uncorrected[(c, j)]),
            "programme {j}"
        );
    }
    assert_eq!(me.not_corrected, vec![0, 1]);
    assert!((0..240).all(|c| corrected[(c, 2)].is_finite()));
}

fn run_with(
    p: &Planted,
    labels: &[Vec<usize>],
    params: Option<HarmonyParamsV2>,
    seed: u32,
) -> Result<ModuleEigengenes, bixverse_sc::errors::ScErrors> {
    let batch = BatchCorrection {
        labels,
        params,
        seed,
    };
    single_cell_module_eigengenes(
        &p.counts().cells(),
        &p.cells(),
        &Planted::sets(),
        TARGET,
        10.0,
        None,
        Some(&batch),
    )
}

#[test]
fn test_label_far_above_the_cell_count_is_an_error_not_an_allocation() {
    // Harmony sizes its per-level tables by the largest label, so a hash used as a level would
    // abort the process in the allocator; the labels must be level indices
    let p = Planted::new(120, 3, true, 5);
    for bad in [120, 1 << 40, usize::MAX] {
        let mut labels = p.batch.clone();
        labels[7] = bad;
        let err = run(&p, &[labels], 1, None).err().expect("bad label");
        assert!(err.to_string().contains("label"), "{err}");
    }
    // gaps among the levels below the cell count are fine
    let gapped: Vec<usize> = p
        .batch
        .iter()
        .map(|&b| if b == 2 { 5 } else { b })
        .collect();
    assert!(run(&p, &[gapped], 1, None).is_ok());
}

#[test]
fn test_given_harmony_params_are_used_and_zero_clusters_is_an_error() {
    let p = Planted::new(300, 3, true, 3);
    let labels = std::slice::from_ref(&p.batch);
    let default_k = ((300.0f64 / 30.0).round() as usize).clamp(1, 100);
    let same = |k| HarmonyParamsV2 {
        k,
        ..HarmonyParamsV2::default()
    };
    let by_default = run(&p, labels, 1, None).unwrap().corrected.unwrap();
    let explicit = run_with(&p, labels, Some(same(default_k)), 1)
        .unwrap()
        .corrected
        .unwrap();
    assert!((0..300).all(|i| (0..4).all(|j| by_default[(i, j)] == explicit[(i, j)])));
    let other = run_with(&p, labels, Some(same(3)), 1)
        .unwrap()
        .corrected
        .unwrap();
    assert!((0..300).any(|i| (0..4).any(|j| by_default[(i, j)] != other[(i, j)])));
    let err = run_with(&p, labels, Some(same(0)), 1).err().expect("k = 0");
    assert!(err.to_string().contains("at least 1"), "{err}");
}

#[test]
fn test_largest_seed_is_accepted_and_module_seeds_differ() {
    let p = Planted::new(120, 3, true, 5);
    let labels = std::slice::from_ref(&p.batch);
    assert!(run_with(&p, labels, None, u32::MAX).is_ok());
    // module p runs with seed + p: seed 1 module 1 equals seed 2 module 0 up to the data
    let a = run(&p, labels, 1, None).unwrap().corrected.unwrap();
    let b = run(&p, labels, 2, None).unwrap().corrected.unwrap();
    assert!(
        (0..120).any(|i| a[(i, 0)] != b[(i, 0)]),
        "seed is not ignored"
    );
}

#[test]
fn test_two_batch_variables_and_two_cells_do_not_panic() {
    let p = Planted::new(240, 3, true, 5);
    let second: Vec<usize> = (0..240).map(|c| (c / 7) % 2).collect();
    let me = run(&p, &[p.batch.clone(), second], 1, None).unwrap();
    let corrected = me.corrected.unwrap();
    assert!((0..240).all(|i| (0..4).all(|j| corrected[(i, j)].is_finite())));
    // two cells: whatever comes back, it must come back
    let tiny = Planted::new(2, 2, true, 9);
    let _ = run(&tiny, &[vec![0, 1]], 1, None);
}

/////////////////////////
// Parity with hdWGCNA //
/////////////////////////

/// Smallest correlation of a module's corrected eigengene with R's. The two Harmony runs draw their
/// own k-means starts, so they agree closely but not to rounding.
const R_MIN_CORRELATION: f64 = 0.97;
/// Smallest number of R's 30 hub genes (ten per module) that Rust must share.
const R_MIN_SHARED_HUBS: usize = 27;

/// Little-endian `i64` or `u32` values of a byte run.
fn le<const N: usize, T>(bytes: &[u8], from: fn([u8; N]) -> T) -> Vec<T> {
    bytes.as_chunks::<N>().0.iter().map(|b| from(*b)).collect()
}

#[test]
#[ignore = "needs one R reference run and its subset: HDWGCNA_REF_DIRS=<reference_dir/seedN> HDWGCNA_SUBSET_DIR=<subset_dir>"]
fn test_harmony_eigengenes_and_hubs_match_r_on_the_small_subset() {
    // `dev/hdwgcna_reference.R` outputs and the `dev/hdwgcna_make_subset.R` input it ran on
    let dirs = std::env::var("HDWGCNA_REF_DIRS")
        .expect("set HDWGCNA_REF_DIRS to the small-subset reference <dir/seedN>");
    let reference = std::path::Path::new(dirs.split(':').next().unwrap());
    let data = std::env::var("HDWGCNA_SUBSET_DIR")
        .expect("set HDWGCNA_SUBSET_DIR to the small subset directory");
    let data = std::path::Path::new(&data);
    let text = |path: std::path::PathBuf| std::fs::read_to_string(path).unwrap();
    let lines = |file: &str| -> Vec<String> {
        text(reference.join(file))
            .lines()
            .map(str::to_owned)
            .collect()
    };
    // rows of a tab-separated file without its header
    let tsv = |path: std::path::PathBuf| -> Vec<Vec<String>> {
        text(path)
            .lines()
            .skip(1)
            .map(|l| l.split('\t').map(str::to_owned).collect())
            .collect()
    };

    // counts.bin: R's dgCMatrix (genes x cells CSC), so the cells are the runs
    let bytes = std::fs::read(data.join("counts.bin")).unwrap();
    let header = le(&bytes[..24], i64::from_le_bytes);
    let (n_genes, n_cells, nnz) = (header[0] as usize, header[1] as usize, header[2] as usize);
    let at = 24 + 8 * (n_cells + 1);
    let col_ptr = le(&bytes[24..at], i64::from_le_bytes)
        .into_iter()
        .map(|v| v as usize)
        .collect();
    let row = le(&bytes[at..at + 4 * nnz], u32::from_le_bytes);
    let value = le(&bytes[at + 4 * nnz..at + 8 * nnz], u32::from_le_bytes);
    let counts = InMemoryCounts::new(
        &value,
        &row,
        col_ptr,
        true,
        (n_cells, n_genes),
        NormLayer::Derived {
            target_size: TARGET as f32,
        },
        None,
    )
    .unwrap();
    let reader = counts.cells();
    let genes_text = text(data.join("genes.txt"));
    let gene_index: FxHashMap<&str, usize> = genes_text
        .lines()
        .enumerate()
        .map(|(i, g)| (g, i))
        .collect();
    let cell_rows = tsv(data.join("cells.tsv"));
    assert!(
        lines("me_cells.txt")
            .iter()
            .eq(cell_rows.iter().map(|r| &r[0]))
    );
    let mut samples: FxHashMap<&str, usize> = FxHashMap::default();
    let batch = [cell_rows
        .iter()
        .map(|r| {
            let next = samples.len();
            *samples.entry(r[2].as_str()).or_insert(next)
        })
        .collect::<Vec<_>>()];

    // programmes: grey first, then R's eigengene columns
    let me_cols = lines("me_cols.txt");
    let programmes: Vec<&str> = std::iter::once("grey")
        .chain(me_cols.iter().map(String::as_str).filter(|&m| m != "grey"))
        .collect();
    let network = tsv(reference.join("modules_network.tsv"));
    let net_genes: Vec<usize> = network.iter().map(|r| gene_index[r[0].as_str()]).collect();
    let labels: Vec<usize> = network
        .iter()
        .map(|r| programmes.iter().position(|&p| p == r[1]).unwrap())
        .collect();
    let sets: Vec<Vec<usize>> = module_gene_sets(&labels, programmes.len())
        .unwrap()
        .into_iter()
        .map(|set| set.into_iter().map(|g| net_genes[g]).collect())
        .collect();

    // Rust's Harmony against R's corrected eigengenes
    let correction = BatchCorrection {
        labels: &batch,
        params: None,
        seed: 1,
    };
    let me = single_cell_module_eigengenes(
        &reader,
        &(0..n_cells).collect::<Vec<_>>(),
        &sets,
        TARGET,
        10.0,
        None,
        Some(&correction),
    )
    .unwrap();
    let corrected = me.corrected.as_ref().unwrap();
    let hme_cols = lines("hme_cols.txt");
    let hmes = le(
        &std::fs::read(reference.join("hmes.f64")).unwrap(),
        f64::from_le_bytes,
    );
    assert_eq!(hmes.len(), n_cells * hme_cols.len());
    for (p, name) in programmes.iter().enumerate() {
        let at = hme_cols.iter().position(|m| m == name).unwrap();
        let theirs: Vec<f64> = (0..n_cells)
            .map(|c| hmes[c * hme_cols.len() + at])
            .collect();
        let r = cor(&col(corrected, p), &theirs);
        println!("{name}: r {r:.4}");
        // grey is not a module: reported, not held to the bar
        assert!(p == 0 || r >= R_MIN_CORRELATION, "{name}: r {r}");
    }

    // kME over the INH cells (`group_name`), then reassignment and hubs
    let group: Vec<usize> = (0..n_cells).filter(|&c| cell_rows[c][1] == "INH").collect();
    // grey has no kME: the programmes after it, so column `k - 1` is programme `k`
    let group_me = faer::Mat::from_fn(group.len(), programmes.len() - 1, |i, p| {
        corrected[(group[i], p + 1)]
    });
    let kme = kme_from_store(&reader, &group, group_me.as_ref(), &net_genes, TARGET).unwrap();
    let after = reassign_modules(&labels, kme.as_ref()).unwrap();
    let hubs = hub_genes(&after, kme.as_ref(), 10).unwrap();
    let levels = lines("module_levels_network.txt");
    let renamed = reset_module_names(
        &levels.iter().map(String::as_str).collect::<Vec<_>>(),
        "INH-M",
    );
    let theirs = tsv(reference.join("hubs.tsv"));
    let mut total = 0;
    for (p, name) in programmes.iter().enumerate().skip(1) {
        let module = &renamed[levels.iter().position(|l| l == name).unwrap()];
        let r_hubs: Vec<&str> = theirs
            .iter()
            .filter(|h| &h[1] == module)
            .map(|h| h[0].as_str())
            .collect();
        let shared = hubs
            .iter()
            .filter(|h| h.1 == p && r_hubs.contains(&network[h.0][0].as_str()))
            .count();
        println!(
            "{name} ({module}): {shared} of {} R hubs shared",
            r_hubs.len()
        );
        total += shared;
    }
    println!("hubs shared: {total} of {}", theirs.len());
    assert_eq!(theirs.len(), 30);
    assert!(total >= R_MIN_SHARED_HUBS, "{total} hubs shared");
}
