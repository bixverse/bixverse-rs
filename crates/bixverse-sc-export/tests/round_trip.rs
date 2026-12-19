//! Export a store built from an anndata-written h5ad and read the result back
//! through the ingest reader: `X`, obs and var must come back as anndata wrote
//! them.

use bixverse_sc_data::h5::ann_store::AnnFile;
use bixverse_sc_data::h5::h5ad::{RawDataSlot, write_h5_counts};
use bixverse_sc_data::store::{quality::MinCellQuality, reader::ParallelSparseReader};
use bixverse_sc_export::ad_export::{Column, ColumnData, CsMatI, ObsTable, VarTable};
use bixverse_sc_export::prelude::*;
use std::path::{Path, PathBuf};
use tempfile::{NamedTempFile, TempPath, tempdir};

const N_CELLS: usize = 30;
const N_GENES: usize = 12;

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/tests/fixtures/anndata_csr.h5ad")
}

/// Dense cells x genes from the CSR group `slot` (`X` or `layers/<name>`) of
/// an h5ad or Zarr.
fn dense(f: &AnnFile, slot: &str, n_genes: usize) -> Vec<f64> {
    let indptr = f.indptr(&format!("{slot}/indptr")).unwrap();
    let indices: Vec<usize> = f.read_1d(&format!("{slot}/indices")).unwrap();
    let data: Vec<f64> = f.read_1d(&format!("{slot}/data")).unwrap();
    let mut out = vec![0.0; (indptr.len() - 1) * n_genes];
    for r in 0..indptr.len() - 1 {
        for k in indptr[r]..indptr[r + 1] {
            out[r * n_genes + indices[k]] = data[k];
        }
    }
    out
}

/// The cell file of the fixture, every cell and gene kept.
fn store() -> TempPath {
    let bin = NamedTempFile::with_suffix(".bin").unwrap().into_temp_path();
    let qc = MinCellQuality {
        min_unique_genes: 0,
        min_lib_size: 0,
        min_cells: 0,
        target_size: 1e4,
    };
    let (n, g, _) = write_h5_counts(
        fixture(),
        bin.to_path_buf(),
        "csr",
        N_CELLS,
        N_GENES,
        qc,
        RawDataSlot::DataX,
        false,
    )
    .unwrap();
    assert_eq!((n, g), (N_CELLS, N_GENES));
    bin
}

fn parts(cells: &[usize], genes: &[usize]) -> AdParts {
    AdParts {
        obs: ObsTable {
            index: cells.iter().map(|c| format!("cell_{c}")).collect(),
            columns: vec![Column::new(
                "n",
                ColumnData::Int(cells.iter().map(|&c| c as i32).collect()),
            )],
        },
        var: VarTable {
            index: genes.iter().map(|g| format!("gene_{g}")).collect(),
            columns: Vec::new(),
        },
        ..Default::default()
    }
}

/// Export a cell subset, and optionally a gene subset, and compare with the
/// fixture.
fn check(out: &Path, format: AdFormat, genes: Option<&[usize]>) {
    let bin = store();
    let reader = ParallelSparseReader::new(bin.to_str().unwrap()).unwrap();
    // a subset in a new order, over several batches
    let cells: Vec<usize> = (0..N_CELLS).rev().step_by(2).collect();
    let all: Vec<usize> = (0..N_GENES).collect();
    let cols = genes.unwrap_or(&all);
    let p = parts(&cells, cols);
    save_store(&reader, out, format, &cells, genes, false, p, 4).unwrap();

    let src = dense(&AnnFile::open(fixture()).unwrap(), "X", N_GENES);
    let got_file = AnnFile::open(out).unwrap();
    let got = dense(&got_file, "X", cols.len());
    for (r, &c) in cells.iter().enumerate() {
        for (j, &g) in cols.iter().enumerate() {
            assert_eq!(
                got[r * cols.len() + j],
                src[c * N_GENES + g],
                "{format:?} cell {c} gene {g}"
            );
        }
    }
    let obs = got_file.read_strings("obs/_index").unwrap();
    assert_eq!(obs, parts(&cells, cols).obs.index);
    let var = got_file.read_strings("var/_index").unwrap();
    assert_eq!(var, parts(&cells, cols).var.index);
}

/// A gene subset out of store order.
const GENES: [usize; 5] = [7, 3, 0, 11, 5];

#[test]
fn test_save_store_h5ad_round_trip() {
    let dir = tempdir().unwrap();
    let h5ad = AdFormat::H5ad {
        compression: Some(6),
    };
    check(&dir.path().join("out.h5ad"), h5ad, None);
    check(&dir.path().join("genes.h5ad"), h5ad, Some(&GENES));
}

#[cfg(feature = "zarr")]
#[test]
fn test_save_store_zarr_round_trip() {
    let dir = tempdir().unwrap();
    check(&dir.path().join("out.zarr"), AdFormat::Zarr, None);
    check(&dir.path().join("genes.zarr"), AdFormat::Zarr, Some(&GENES));
}

#[test]
fn test_bad_parts_fail_before_the_file_exists() {
    let bin = store();
    let reader = ParallelSparseReader::new(bin.to_str().unwrap()).unwrap();
    let dir = tempdir().unwrap();
    let out = dir.path().join("bad.h5ad");
    let cells = [0, 1, 2];
    let all: Vec<usize> = (0..N_GENES).collect();
    let fmt = AdFormat::H5ad { compression: None };
    let mut p = parts(&cells, &all);
    p.var.index.pop();
    let err = save_store(&reader, &out, fmt, &cells, None, false, p, 2).unwrap_err();
    assert!(err.to_string().contains("var index"), "{err}");
    let p = parts(&[N_CELLS], &all);
    let err = save_store(&reader, &out, fmt, &[N_CELLS], None, false, p, 2).unwrap_err();
    assert!(err.to_string().contains("outside"), "{err}");
    let p = parts(&cells, &[1, 1]);
    let err = save_store(&reader, &out, fmt, &cells, Some(&[1, 1]), false, p, 2).unwrap_err();
    assert!(err.to_string().contains("repeated"), "{err}");
    assert!(!out.exists());
}

////////////
// Layers //
////////////

/// Cells written by the layer tests: a subset in a new order.
fn layer_cells() -> Vec<usize> {
    (0..N_CELLS).rev().step_by(3).collect()
}

/// `save_store_with` of `layers` next to `x`, over `layer_cells()`, with
/// batches of 4 cells so several chunks stream.
fn export_layers(
    out: &Path,
    format: AdFormat,
    genes: Option<&[usize]>,
    x: CountLayer,
    layers: Vec<(String, CountLayer)>,
) -> Result<(), ExportErrors> {
    let bin = store();
    let reader = ParallelSparseReader::new(bin.to_str().unwrap()).unwrap();
    let cells = layer_cells();
    let all: Vec<usize> = (0..N_GENES).collect();
    let p = parts(&cells, genes.unwrap_or(&all));
    let params = SaveParams {
        cells: &cells,
        genes,
        x,
        layers,
        chunk_size: 4,
    };
    save_store_with(&reader, out, format, &params, p)
}

/// Layers of one export equal the same data exported as `X` on its own,
/// including a layer that repeats `X`.
fn check_layers(dir: &Path, ext: &str, format: AdFormat, genes: Option<&[usize]>) {
    let n_cols = genes.map_or(N_GENES, <[usize]>::len);
    let single = |name: &str, x: CountLayer| {
        let out = dir.join(format!("{name}.{ext}"));
        export_layers(&out, format, genes, x, Vec::new()).unwrap();
        dense(&AnnFile::open(&out).unwrap(), "X", n_cols)
    };
    let raw = single("raw", CountLayer::Raw);
    let norm = single("norm", CountLayer::Norm);
    assert_ne!(raw, norm, "raw and normalised counts must differ");

    let out = dir.join(format!("both.{ext}"));
    let layers = vec![
        ("counts".to_string(), CountLayer::Raw),
        ("lognorm".to_string(), CountLayer::Norm),
    ];
    export_layers(&out, format, genes, CountLayer::Norm, layers).unwrap();
    let f = AnnFile::open(&out).unwrap();
    assert_eq!(dense(&f, "X", n_cols), norm, "{format:?} X");
    assert_eq!(dense(&f, "layers/counts", n_cols), raw, "{format:?} counts");
    assert_eq!(
        dense(&f, "layers/lognorm", n_cols),
        norm,
        "{format:?} lognorm"
    );
}

#[test]
fn test_layers_h5ad_match_single_exports() {
    let dir = tempdir().unwrap();
    let h5ad = AdFormat::H5ad {
        compression: Some(6),
    };
    check_layers(dir.path(), "h5ad", h5ad, None);
    let dir = tempdir().unwrap();
    check_layers(dir.path(), "h5ad", h5ad, Some(&GENES));
}

#[cfg(feature = "zarr")]
#[test]
fn test_layers_zarr_match_single_exports() {
    let dir = tempdir().unwrap();
    check_layers(dir.path(), "zarr", AdFormat::Zarr, None);
    let dir = tempdir().unwrap();
    check_layers(dir.path(), "zarr", AdFormat::Zarr, Some(&GENES));
}

#[test]
fn test_bad_layer_names_fail_before_the_file_exists() {
    let dir = tempdir().unwrap();
    let out = dir.path().join("bad.h5ad");
    let fmt = AdFormat::H5ad { compression: None };
    let raw = CountLayer::Raw;
    for (layers, expect) in [
        (vec![(String::new(), raw)], "empty"),
        (vec![("a/b".to_string(), raw)], "'/'"),
        (vec![("..".to_string(), raw)], "'..'"),
        (
            vec![("c".to_string(), raw), ("c".to_string(), raw)],
            "repeated",
        ),
    ] {
        let err = export_layers(&out, fmt, None, CountLayer::Norm, layers).unwrap_err();
        assert!(err.to_string().contains(expect), "{err}");
        assert!(!out.exists());
    }
}

#[test]
fn test_no_layers_writes_no_layers_group() {
    let dir = tempdir().unwrap();
    let out = dir.path().join("out.h5ad");
    export_layers(
        &out,
        AdFormat::H5ad { compression: None },
        None,
        CountLayer::Norm,
        Vec::new(),
    )
    .unwrap();
    assert!(AnnFile::open(&out).unwrap().node("layers").is_none());
}

/// An obsp graph streams in row batches.
fn check_obsp(out: &Path, format: AdFormat) {
    let bin = store();
    let reader = ParallelSparseReader::new(bin.to_str().unwrap()).unwrap();
    let cells = layer_cells();
    let n = cells.len();
    let all: Vec<usize> = (0..N_GENES).collect();
    // row i links to i and (i + 3) % n
    let (mut indptr, mut indices, mut data) = (vec![0u32], Vec::new(), Vec::new());
    for i in 0..n {
        let mut row = [(i, i as f32 + 0.25), ((i + 3) % n, i as f32 + 0.5)];
        row.sort_by_key(|&(j, _)| j);
        indices.extend(row.map(|(j, _)| j as u32));
        data.extend(row.map(|(_, v)| v));
        indptr.push(indices.len() as u32);
    }
    let graph = CsMatI::new((n, n), indptr, indices, data);
    let mut p = parts(&cells, &all);
    p.obsp.push(("graph".to_string(), graph));
    save_store(&reader, out, format, &cells, None, false, p, 4).unwrap();

    let got = dense(&AnnFile::open(out).unwrap(), "obsp/graph", n);
    for i in 0..n {
        for j in 0..n {
            let want = if j == i {
                i as f64 + 0.25
            } else if j == (i + 3) % n {
                i as f64 + 0.5
            } else {
                0.0
            };
            assert_eq!(got[i * n + j], want, "{format:?} ({i}, {j})");
        }
    }
}

#[test]
fn test_obsp_streams_in_batches() {
    let dir = tempdir().unwrap();
    check_obsp(
        &dir.path().join("g.h5ad"),
        AdFormat::H5ad { compression: None },
    );
    #[cfg(feature = "zarr")]
    check_obsp(&dir.path().join("g.zarr"), AdFormat::Zarr);
}
