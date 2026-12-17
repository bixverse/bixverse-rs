//! Planted-module toy dataset of `dev/hdwgcna_toy.R`, rebuilt from the same LCG.
//!
//! The draw order and every floating point expression mirror the R generator, so counts and
//! embedding agree with R without crossing as text; callers check `counts_sum` and `emb_sum`
//! against the constants their fixture carries.

use bixverse_sc_data::store::in_memory::*;
use faer::Mat;

pub const N_GENES: usize = 150;
pub const TYPE_SIZES: [usize; 2] = [240, 160];
const DIMS: usize = 5;

#[allow(dead_code)]
pub struct Toy {
    pub values: Vec<u32>,
    pub indices: Vec<u32>,
    pub indptr: Vec<usize>,
    pub embedding: Mat<f32>,
    /// 0 = A, 1 = B.
    pub cell_type: Vec<usize>,
    /// 0 = S1, 1 = S2.
    pub sample: Vec<usize>,
    pub counts_sum: f64,
    pub emb_sum: f64,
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

/// Module of 1-based gene `g`: 1-30, 31-55, 56-75, else 0 (unstructured).
fn module_of(g: usize) -> usize {
    match g {
        1..=30 => 1,
        31..=55 => 2,
        56..=75 => 3,
        _ => 0,
    }
}

#[allow(clippy::needless_range_loop)]
pub fn toy(seed: u64) -> Toy {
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
    let mut rng = Lcg(seed);
    let (mut values, mut indices, mut indptr) = (Vec::new(), Vec::new(), vec![0usize]);
    let mut z = vec![[0.0f64; 3]; n_cells];
    for j in 0..n_cells {
        for m in 0..3 {
            let shift = if m == 0 && cell_type[j] == 1 {
                1.5
            } else {
                0.0
            };
            z[j][m] = rng.gauss() + shift;
        }
        for gi in 0..N_GENES {
            let g = gi + 1;
            let mut mu = if g > 130 {
                0.2
            } else {
                2.0 + (g % 5) as f64 * 0.5
            };
            let m = module_of(g);
            if m > 0 {
                mu += (1.0 + 0.1 * (g % 4) as f64) * z[j][m - 1];
            }
            let count = (mu + 0.7 * rng.gauss()).max(0.0).floor() as u32;
            if count > 0 {
                values.push(count);
                indices.push(gi as u32);
            }
        }
        indptr.push(values.len());
    }
    let counts_sum = values.iter().map(|&v| v as f64).sum();
    let mut embedding = Mat::<f32>::zeros(n_cells, DIMS);
    let mut emb_sum = 0.0;
    for j in 0..n_cells {
        for d in 0..DIMS {
            let v = (if d < 3 { z[j][d] } else { 0.0 }) + 0.3 * rng.gauss();
            emb_sum += v;
            embedding[(j, d)] = v as f32;
        }
    }
    Toy {
        values,
        indices,
        indptr,
        embedding,
        cell_type,
        sample,
        counts_sum,
        emb_sum,
    }
}

impl Toy {
    pub fn counts(&self) -> InMemoryCounts<'_, u32, u32> {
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

    #[allow(dead_code)]
    /// Cells x genes dense counts.
    pub fn dense(&self) -> Vec<Vec<u32>> {
        (0..self.cell_type.len())
            .map(|c| {
                let mut row = vec![0u32; N_GENES];
                for k in self.indptr[c]..self.indptr[c + 1] {
                    row[self.indices[k] as usize] = self.values[k];
                }
                row
            })
            .collect()
    }

    #[allow(dead_code)]
    /// The same cells, embedding and annotations with other counts (cells x genes).
    pub fn with_counts(&self, dense: &[Vec<u32>]) -> Toy {
        let (mut values, mut indices, mut indptr) = (Vec::new(), Vec::new(), vec![0usize]);
        for row in dense {
            for (g, &v) in row.iter().enumerate().filter(|&(_, &v)| v > 0) {
                values.push(v);
                indices.push(g as u32);
            }
            indptr.push(values.len());
        }
        Toy {
            counts_sum: values.iter().map(|&v| f64::from(v)).sum(),
            values,
            indices,
            indptr,
            embedding: self.embedding.clone(),
            cell_type: self.cell_type.clone(),
            sample: self.sample.clone(),
            emb_sum: self.emb_sum,
        }
    }
}
