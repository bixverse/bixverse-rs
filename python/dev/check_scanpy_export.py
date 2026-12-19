"""Check that scanpy runs on a bixverse export. By hand, not in CI.

Exports a synthetic store to h5ad and to AnnData Zarr with the default scanpy
convention (`X` log1p of CP10K, `layers["counts"]` raw), reads both with scanpy
and runs PCA, neighbours, Leiden and `rank_genes_groups` on them. Any exception
or warning other than the ones listed in `EXPECTED` is a failure. Run from
`python/`:

    uv run --no-project --with scanpy --with leidenalg --with igraph \
        --with-editable . python dev/check_scanpy_export.py
"""

import tempfile
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import scanpy as sc

import bixverse as bv
from bixverse.params import MinQualityParams, SyntheticDataParams

# scanpy 1.13 warns about its own defaults changing; not about the export
EXPECTED = ("ScanpyV2Preview", "default value of")


def _check(adata: ad.AnnData, label: str) -> None:
    """Run the standard scanpy steps on an export and check the outputs."""
    assert adata.uns["log1p"].get("base") is None, "X must be flagged as log1p"
    assert "counts" in adata.layers, "the raw counts layer is missing"
    sc.pp.highly_variable_genes(adata, n_top_genes=min(200, adata.n_vars))
    sc.pp.pca(adata, n_comps=10)
    sc.pp.neighbors(adata, n_neighbors=10)
    sc.tl.leiden(adata, resolution=0.5, flavor="igraph", n_iterations=2)
    groups = "cell_grp" if "cell_grp" in adata.obs else "leiden"
    sc.tl.rank_genes_groups(adata, groups, method="wilcoxon")
    names = np.asarray(adata.uns["rank_genes_groups"]["names"].tolist())
    assert names.shape[1] == adata.obs[groups].nunique()
    # a NaN `uns["log1p"]["base"]` would turn every log fold change into NaN
    lfc = np.asarray(adata.uns["rank_genes_groups"]["logfoldchanges"].tolist())
    assert np.isfinite(lfc).all(), "rank_genes_groups gave non-finite log fold changes"
    n_clusters = adata.obs["leiden"].nunique()
    print(f"{label}: {adata.n_obs} x {adata.n_vars}, {n_clusters} clusters")


def main() -> None:
    """Export a synthetic store, read it back with scanpy and run the steps."""
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        d = bv.io.generate_single_cell_test_data(
            SyntheticDataParams(n_cells=600, n_genes=300, n_batches=1), seed=1
        )
        qc = MinQualityParams(min_unique_genes=1, min_lib_size=1, min_cells=1)
        exp = bv.io.load_csr(work / "sc", d.counts, d.obs, d.var, qc=qc)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for pat in EXPECTED:
                warnings.filterwarnings("ignore", message=f".*{pat}.*")
            h5 = bv.io.save_h5ad(exp, work / "x.h5ad", verbose=0)
            zr = bv.io.save_zarr(exp, work / "x.zarr", verbose=0)
            _check(ad.read_h5ad(h5), "h5ad")
            _check(ad.read_zarr(zr), "zarr")
    print("scanpy ran on both exports")


if __name__ == "__main__":
    main()
