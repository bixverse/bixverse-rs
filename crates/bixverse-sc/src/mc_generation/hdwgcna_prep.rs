//! Network preparation for hdWGCNA: gene selection, metacells and the normalised metacell
//! expression matrix that the WGCNA stages consume.
//!
//! Follows the behaviour of hdWGCNA's `SelectNetworkGenes(gene_select = "fraction")`,
//! `MetacellsByGroups`, `NormalizeMetacells` and `SetDatExpr`, observed from the package's
//! outputs. Metacell centres are drawn at random, so results match R in distribution, not in
//! draws. Not covered: `gene_select = "variable" | "custom"`, `mode = "sum"` and non-count layers.

use bixverse_core::errors::CoreErrors;
use faer::{Mat, MatRef};
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::mc_generation::hdwgcna_meta_cells::identify_meta_cells;
use crate::prelude::*;

/// Parameters of [`build_metacells`], named as in `MetacellsByGroups`.
#[derive(Clone, Debug)]
pub struct MetacellParams {
    /// Cells per metacell (the centre and its `k - 1` nearest neighbours).
    pub k: usize,
    /// Largest number of cells two metacells of one group may share.
    pub max_shared: usize,
    /// Groups with fewer cells are dropped.
    pub min_cells: usize,
    /// Upper bound on metacells per group.
    pub target_metacells: usize,
    /// Upper bound on candidate centres tried per group.
    pub max_iter: usize,
    /// Seed of the centre draws.
    pub seed: usize,
}

impl Default for MetacellParams {
    fn default() -> Self {
        Self {
            k: 25,
            max_shared: 15,
            min_cells: 100,
            target_metacells: 1000,
            max_iter: 5000,
            seed: 42,
        }
    }
}

/// Metacells across groups.
#[derive(Clone, Debug)]
pub struct Metacells {
    /// Cells of each metacell, centre last as in hdWGCNA's `cells_merged`.
    pub windows: Vec<Vec<usize>>,
    /// Group of each metacell, as given in `group_of_cell`.
    pub group: Vec<usize>,
}

fn invalid(msg: String) -> ScErrors {
    CoreErrors::InvalidArgument(msg).into()
}

/// Genes detected in at least `round(fraction * n)` cells of any group.
///
/// Equals `SelectNetworkGenes(gene_select = "fraction", group.by = ...)`: counts are binarised,
/// the threshold is per group and uses R's round-half-to-even, and the groups are visited in order
/// of first appearance. Genes come out grouped that way, ascending within a group, without repeats.
///
/// ### Params
///
/// * `reader` - Cell-major raw counts
/// * `group_of_cell` - Group id of every cell, one entry per cell of the reader
/// * `fraction` - Fraction of a group's cells a gene must be detected in
///
/// ### Returns
///
/// Gene indices in hdWGCNA's order.
pub fn select_genes_by_fraction<S: SingleCellReading>(
    reader: &S,
    group_of_cell: &[usize],
    fraction: f64,
) -> Result<Vec<usize>, ScErrors> {
    let dims = reader.dims();
    if group_of_cell.len() != dims.total_cells {
        return Err(invalid(format!(
            "group_of_cell has {} entries for {} cells",
            group_of_cell.len(),
            dims.total_cells
        )));
    }
    if !(0.0..=1.0).contains(&fraction) {
        return Err(invalid("fraction must be between zero and one".to_owned()));
    }
    let n_groups = group_of_cell.iter().max().map_or(0, |&g| g + 1);
    let mut detected = vec![vec![0u32; dims.total_genes]; n_groups];
    let mut size = vec![0usize; n_groups];
    let mut order: Vec<usize> = Vec::new();
    for (cell, &g) in group_of_cell.iter().enumerate() {
        if size[g] == 0 {
            order.push(g);
        }
        size[g] += 1;
        for &gene in &reader.read_cell(cell)?.indices {
            detected[g][gene as usize] += 1;
        }
    }

    let mut seen = vec![false; dims.total_genes];
    let mut genes = Vec::new();
    for g in order {
        let threshold = (fraction * size[g] as f64).round_ties_even();
        for (gene, &n) in detected[g].iter().enumerate() {
            if f64::from(n) >= threshold && !seen[gene] {
                seen[gene] = true;
                genes.push(gene);
            }
        }
    }
    Ok(genes)
}

/// Nearest-neighbour windows of the cells of one group.
///
/// Each window is the `k - 1` nearest cells by Euclidean distance (exhaustive search, as
/// `FNN::knn.index`) followed by the cell itself.
///
/// ### Params
///
/// * `embedding` - Cells x dimensions for the whole dataset
/// * `cells` - Global indices of the group's cells
/// * `k` - Window size
///
/// ### Returns
///
/// One window of global cell indices per entry of `cells`, in the same order.
pub fn group_knn_windows(
    embedding: MatRef<f32>,
    cells: &[usize],
    k: usize,
) -> Result<Vec<Vec<usize>>, ScErrors> {
    if k < 2 || cells.len() < k {
        return Err(invalid(format!(
            "a group of {} cells cannot give metacells of k = {k}",
            cells.len()
        )));
    }
    let sub = Mat::from_fn(cells.len(), embedding.ncols(), |i, j| {
        embedding[(cells[i], j)]
    });
    let knn = generate_knn_exhaustive(sub.as_ref(), "euclidean", k - 1, false)?;
    Ok(knn
        .iter()
        .enumerate()
        .map(|(i, nn)| {
            nn.iter()
                .map(|&n| cells[n])
                .chain(std::iter::once(cells[i]))
                .collect()
        })
        .collect())
}

/// Largest number of cells shared by two windows.
pub fn max_pairwise_overlap(windows: &[Vec<usize>]) -> usize {
    let sorted: Vec<Vec<usize>> = windows
        .iter()
        .map(|w| {
            let mut w = w.clone();
            w.sort_unstable();
            w
        })
        .collect();
    let mut max = 0;
    for (i, a) in sorted.iter().enumerate() {
        for b in &sorted[i + 1..] {
            let (mut x, mut y, mut shared) = (0, 0, 0);
            while x < a.len() && y < b.len() {
                match a[x].cmp(&b[y]) {
                    std::cmp::Ordering::Less => x += 1,
                    std::cmp::Ordering::Greater => y += 1,
                    std::cmp::Ordering::Equal => {
                        shared += 1;
                        x += 1;
                        y += 1;
                    }
                }
            }
            max = max.max(shared);
        }
    }
    max
}

/// Metacells within groups, as `MetacellsByGroups`.
///
/// Groups under `min_cells` are dropped. Per group the exhaustive kNN windows are built and centres
/// are drawn at random, accepted when no earlier centre shares more than `max_shared` cells. A group
/// that ends with fewer than two metacells is dropped, where R returns `NULL` for the group.
///
/// ### Params
///
/// * `embedding` - Cells x dimensions (hdWGCNA uses the harmony reduction)
/// * `group_of_cell` - Group id of every cell
/// * `params` - See [`MetacellParams`]
///
/// ### Returns
///
/// The metacells, groups in ascending id order.
pub fn build_metacells(
    embedding: MatRef<f32>,
    group_of_cell: &[usize],
    params: &MetacellParams,
) -> Result<Metacells, ScErrors> {
    if group_of_cell.len() != embedding.nrows() {
        return Err(invalid(format!(
            "group_of_cell has {} entries for {} embedded cells",
            group_of_cell.len(),
            embedding.nrows()
        )));
    }
    let n_groups = group_of_cell.iter().max().map_or(0, |&g| g + 1);
    let mut members = vec![Vec::new(); n_groups];
    for (cell, &g) in group_of_cell.iter().enumerate() {
        members[g].push(cell);
    }

    let mut out = Metacells {
        windows: Vec::new(),
        group: Vec::new(),
    };
    for (g, cells) in members.iter().enumerate() {
        if cells.is_empty() || cells.len() < params.min_cells {
            continue;
        }
        let windows = group_knn_windows(embedding, cells, params.k)?;
        // local indices into `cells`, the windows with the centre last as the selector expects
        let local: FxHashMap<usize, usize> =
            cells.iter().enumerate().map(|(i, &c)| (c, i)).collect();
        let nn_map: Vec<Vec<usize>> = windows
            .iter()
            .map(|w| w.iter().map(|c| local[c]).collect())
            .collect();
        let centres = identify_meta_cells(
            &nn_map,
            params.max_shared,
            params.target_metacells,
            params.max_iter,
            params.seed + g,
            0,
        );
        if centres.len() < 2 {
            continue;
        }
        for c in centres {
            out.windows.push(windows[c].clone());
            out.group.push(g);
        }
    }
    Ok(out)
}

/// Log-normalised average expression of metacells, restricted to `genes`.
///
/// Per metacell the raw counts of its cells are averaged and `NormalizeData` is applied:
/// `ln(1 + x / sum(x) * target_size)`, the total taken over all genes, not only `genes`. The
/// average cancels in the normalisation, so sums are used.
///
/// ### Params
///
/// * `reader` - Cell-major raw counts
/// * `windows` - Cells of every metacell
/// * `genes` - Gene indices to return, in output column order
/// * `target_size` - `scale.factor` of `NormalizeData`, `1e4` by default in Seurat
///
/// ### Returns
///
/// Metacells x genes, the `datExpr` of `SetDatExpr` before the group subset.
pub fn normalised_metacell_expression<S: SingleCellReading>(
    reader: &S,
    windows: &[Vec<usize>],
    genes: &[usize],
    target_size: f64,
) -> Result<Mat<f64>, ScErrors> {
    let n_genes = reader.dims().total_genes;
    if let Some(&bad) = genes.iter().find(|&&g| g >= n_genes) {
        return Err(invalid(format!(
            "gene index {bad} is out of range for {n_genes} genes"
        )));
    }
    let rows: Vec<Vec<f64>> = windows
        .par_iter()
        .map_init(
            || vec![0.0f64; n_genes],
            |sums, window| -> Result<Vec<f64>, ScErrors> {
                sums.fill(0.0);
                for &cell in window {
                    let chunk = reader.read_cell(cell)?;
                    for (i, &gene) in chunk.indices.iter().enumerate() {
                        sums[gene as usize] += f64::from(chunk.data_raw.get(i));
                    }
                }
                let total: f64 = sums.iter().sum();
                Ok(genes
                    .iter()
                    .map(|&g| (sums[g] / total * target_size).ln_1p())
                    .collect())
            },
        )
        .collect::<Result<_, _>>()?;
    Ok(Mat::from_fn(windows.len(), genes.len(), |i, j| rows[i][j]))
}
