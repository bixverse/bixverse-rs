//! The bixverse binary store: a cell-major (CSR) and a gene-major (CSC) file,
//! one compressed chunk per cell or gene. Chunk codecs, the v4 and v5
//! containers, readers, writers and the store-level tools (gene file build,
//! archive, merge, in-memory twin) live here.

pub mod archive;
pub mod chunk;
pub mod chunk_index;
pub mod convert;
pub mod gene_file;
pub mod in_memory;
pub mod interval_index;
pub mod merge;
pub mod publish;
pub mod quality;
pub mod reader;
pub mod v4;
pub mod v5;
pub mod writer;

/// How many cells to read in per given batch - global constant
pub const CELL_BATCH_SIZE: usize = 50_000;

/// Cut rows (genes or cells) into contiguous ranges that each hold at most
/// `max_nnz` non-zeros.
///
/// Greedy in row order. A row larger than the budget on its own gets a range
/// to itself. Batching by non-zeros rather than by row count bounds what a
/// batch decodes: gene non-zeros span orders of magnitude, so a fixed gene
/// count is either wasteful on the sparse tail or too large on the dense head.
///
/// ### Params
///
/// * `row_nnz` - Non-zeros per row
/// * `max_nnz` - Budget per range, `None` for a single range
///
/// ### Returns
///
/// Half-open row ranges covering `0..row_nnz.len()`; one empty range for no
/// rows.
pub fn plan_nnz_ranges(row_nnz: &[usize], max_nnz: Option<usize>) -> Vec<(usize, usize)> {
    let n_rows = row_nnz.len();
    let Some(max_nnz) = max_nnz else {
        return vec![(0, n_rows)];
    };

    let mut ranges = Vec::new();
    let mut start = 0;
    let mut acc = 0usize;
    for (row, &nnz) in row_nnz.iter().enumerate() {
        if row > start && acc + nnz > max_nnz {
            ranges.push((start, row));
            start = row;
            acc = 0;
        }
        acc += nnz;
    }
    if start < n_rows || ranges.is_empty() {
        ranges.push((start, n_rows));
    }
    ranges
}

/// Version of the single cell files writers emit: the v4 chunk codec behind
/// the v5 container, see [`v5`].
pub const SC_FILE_VERSION: u32 = 5;

/// v4: delta bit-packed chunks with the normalised layer recomputed on read,
/// bincode header. Readers still open it.
pub const SC_FILE_VERSION_V4: u32 = 4;

/// v3: absolute `u32` indices, normalised layer stored. Only the converters
/// read it; [`convert::upgrade_store_to_v5`] converts it.
pub const SC_FILE_VERSION_V3: u32 = 3;
