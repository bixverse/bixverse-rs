//! Planted-module toy dataset of `dev/hdwgcna_toy.R`, rebuilt from the same LCG.
//!
//! The draw order and every floating point expression mirror the R generator, so counts and
//! embedding agree with R without crossing as text; callers check `counts_sum` and `emb_sum`
//! against the constants their fixture carries.

#![allow(dead_code)]

use bixverse_sc_data::prelude::*;
use bixverse_sc_data::store::in_memory::*;
use bixverse_sc_data::store::writer::CellGeneSparseWriter;
use faer::Mat;

/// Genes of the toy.
pub const N_GENES: usize = 150;
/// Cells per cell type; each type splits evenly over two samples.
pub const TYPE_SIZES: [usize; 2] = [240, 160];
/// Embedding dimensions: three latent factors and two noise dimensions.
const DIMS: usize = 5;

/// The planted-module toy: CSR counts, embedding, annotations and the generator's checksums.
pub struct Toy {
    /// Raw counts, CSR order.
    pub values: Vec<u32>,
    /// Gene index of every value.
    pub indices: Vec<u32>,
    /// Row pointers, cells + 1 entries.
    pub indptr: Vec<usize>,
    /// Cells x dimensions.
    pub embedding: Mat<f32>,
    /// 0 = A, 1 = B.
    pub cell_type: Vec<usize>,
    /// 0 = S1, 1 = S2.
    pub sample: Vec<usize>,
    /// Sum of all counts, as the R generator reports it.
    pub counts_sum: f64,
    /// Sum of the embedding, as the R generator reports it.
    pub emb_sum: f64,
}

/// Multiplier of the LCG, as in the R generators.
const LCG_MULTIPLIER: u64 = 1664525;
/// Increment of the LCG, as in the R generators.
const LCG_INCREMENT: u64 = 1013904223;
/// Modulus of the LCG (2^32), as in the R generators.
const LCG_MODULUS: u64 = 4294967296;
/// Uniform draws summed per approximate normal draw (Irwin-Hall, mean 6).
const GAUSS_DRAWS: usize = 12;

/// The seeded LCG of the R generators, the single copy shared by the hdWGCNA tests.
///
/// Only `+ - * /` are used on both sides, so draws agree with R bit for bit.
pub struct Lcg(pub u64);

impl Lcg {
    /// Next uniform draw in `[0, 1)`.
    ///
    /// ### Returns
    ///
    /// The draw.
    pub fn unif(&mut self) -> f64 {
        self.0 = (LCG_MULTIPLIER * self.0 + LCG_INCREMENT) % LCG_MODULUS;
        self.0 as f64 / LCG_MODULUS as f64
    }

    /// Next approximately standard normal draw (sum of twelve uniforms minus six).
    ///
    /// ### Returns
    ///
    /// The draw.
    pub fn gauss(&mut self) -> f64 {
        (0..GAUSS_DRAWS).map(|_| self.unif()).sum::<f64>() - GAUSS_DRAWS as f64 / 2.0
    }
}

/// Writes cell-major CSR counts as an on-disk store, for the path-based store entry points.
///
/// ### Params
///
/// * `values` - Raw counts, CSR order
/// * `indices` - Gene index of every value
/// * `indptr` - Row pointers, one entry more than cells
/// * `n_genes` - Number of genes
/// * `path` - Target `counts_cells.bin`
pub fn write_cell_store(
    values: &[u32],
    indices: &[u32],
    indptr: &[usize],
    n_genes: usize,
    path: &std::path::Path,
) {
    let n_cells = indptr.len() - 1;
    let mut writer = CellGeneSparseWriter::new(
        path.to_str().unwrap(),
        true,
        n_cells,
        n_genes,
        STORE_TARGET_SIZE,
    )
    .expect("cell writer opens");
    for cell in 0..n_cells {
        let span = indptr[cell]..indptr[cell + 1];
        writer
            .write_cell_chunk(CsrCellChunk::from_data(
                &values[span.clone()],
                &indices[span],
                cell,
                STORE_TARGET_SIZE,
                true,
            ))
            .expect("write cell chunk");
    }
    writer.finalise().expect("finalise cells");
}

/// Target size the toy stores are normalised to.
pub const STORE_TARGET_SIZE: f32 = 1e4;

/// Module of 1-based gene `g`: 1-30, 31-55, 56-75, else 0 (unstructured).
///
/// ### Params
///
/// * `g` - One-based gene number
///
/// ### Returns
///
/// The module number, `0` for none.
fn module_of(g: usize) -> usize {
    match g {
        1..=30 => 1,
        31..=55 => 2,
        56..=75 => 3,
        _ => 0,
    }
}

#[allow(clippy::needless_range_loop)]
/// Rebuilds the toy of `dev/hdwgcna_toy.R` from the LCG.
///
/// ### Params
///
/// * `seed` - Seed of the LCG, `15` in the fixtures
///
/// ### Returns
///
/// The toy.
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
    /// The counts as an in-memory cell-major reader source.
    ///
    /// ### Returns
    ///
    /// The counts, normalised to the store target size on read.
    pub fn counts(&self) -> InMemoryCounts<'_, u32, u32> {
        InMemoryCounts::new(
            &self.values,
            &self.indices,
            self.indptr.clone(),
            true,
            (self.cell_type.len(), N_GENES),
            NormLayer::Derived {
                target_size: STORE_TARGET_SIZE,
            },
            None,
        )
        .unwrap()
    }

    /// Cells x genes dense counts.
    ///
    /// ### Returns
    ///
    /// One row of counts per cell.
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

    /// The same cells, embedding and annotations with other counts.
    ///
    /// ### Params
    ///
    /// * `dense` - Cells x genes counts
    ///
    /// ### Returns
    ///
    /// The edited toy.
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
