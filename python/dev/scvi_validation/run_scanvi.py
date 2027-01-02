"""Label transfer on the Kang PBMCs: scANVI here, in scvi-tools, and two others.

Usage:
    uv run --group validation python -I dev/scvi_validation/run_scanvi.py <out_dir>
        [--seeds 0 1 2] [--max-epochs N] [--arms scvi_tools bv_torch ...]

The published cell types of the stimulated cells are hidden, those of the control
cells are kept, and every arm predicts the hidden ones. Singlets with a published
type only, 2000 HVGs over all of them.

Arms:
    scvi_tools  scvi-tools `SCVI`, then `SCANVI.from_scvi_model`
    bv_torch    `bixverse.nn` on torch, scVI then scANVI
    bv_mlx      the same on MLX
    bv_jax      the same on JAX, on the CPU
    symphony    `bv.annotate`, reference built on the control cells
    seurat      `bv.annotate.transfer_labels_seurat`, weighted in the query PCA

The neural networks train on all cells, as their authors intend. `--max-epochs` caps
the scVI epochs, for a smoke run. Appends to `<out_dir>/scanvi_runs.tsv`.
"""

import argparse
import sys
import tempfile
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import polars as pl
import scipy.sparse as sp
from sklearn.metrics import accuracy_score, f1_score

import bixverse as bv
from bixverse.params import MinQualityParams

HIDDEN = "Unknown"
ARMS = ["scvi_tools", "bv_torch", "bv_mlx", "bv_jax", "symphony", "seurat"]


def load_kang(path: Path, stim: str | None = None) -> bv.SingleCells:
    """The annotated singlets, optionally of one condition, `label` half hidden."""
    sc = bv.io.load_h5ad(
        path,
        bv.io.download_kang_pbmc(quiet=True),
        qc=MinQualityParams(min_unique_genes=200, min_lib_size=500, min_cells=20),
        verbose=False,
    )
    keep = (pl.col("multiplets") == "singlet") & pl.col("cell").is_not_null()
    if stim is not None:
        keep &= pl.col("stim") == stim
    sc.set_cells_to_keep(sc.obs().filter(keep)["cell_idx"].to_numpy())
    label = pl.when(pl.col("stim") == "ctrl").then(pl.col("cell").cast(pl.String))
    sc.add_obs(
        sc.obs(filtered=True).select("cell_idx", label=label.otherwise(pl.lit(HIDDEN)))
    )
    bv.pp.find_hvg(sc, hvg_no=2000, verbose=False)
    return sc


def as_adata(sc: bv.SingleCells) -> ad.AnnData:
    """Kept cells x HVGs with the raw counts of the store, for scvi-tools."""
    loader = bv.CellLoader(
        sc.reader,
        sc.cells_to_keep,
        layer="raw",
        shuffle=False,
        sparse=False,
        genes=sc.map.hvg,
        batch_size=1024,
    )
    obs = sc.obs(cols=["cell_id", "stim", "label"], filtered=True)
    return ad.AnnData(
        sp.vstack([sp.csr_matrix(b.values()) for b in loader]).tocsr(),
        obs=pd.DataFrame(
            {c: obs[c].cast(pl.String).to_list() for c in ("stim", "label")},
            index=obs["cell_id"].to_list(),
        ),
    )


def run_scvi_tools(
    adata: ad.AnnData, seed: int, max_epochs: int | None, device: str
) -> tuple[np.ndarray, float, float]:
    """Predictions, and seconds spent on scVI and on scANVI."""
    import scvi

    scvi.settings.seed = seed
    adata = adata.copy()
    t0 = time.perf_counter()
    scvi.model.SCVI.setup_anndata(adata, batch_key="stim")
    vae = scvi.model.SCVI(adata)
    vae.train(max_epochs=max_epochs, train_size=1.0, accelerator=device)
    t1 = time.perf_counter()
    model = scvi.model.SCANVI.from_scvi_model(vae, HIDDEN, labels_key="label")
    model.train(train_size=1.0, accelerator=device)
    pred = model.predict()
    return pred, t1 - t0, time.perf_counter() - t1


def run_bixverse(
    sc: bv.SingleCells, backend: str, seed: int, max_epochs: int | None, device: str
) -> tuple[np.ndarray, float, float]:
    """Predictions, and seconds spent on scVI and on scANVI."""
    device = "cpu" if backend == "jax" else device
    t0 = time.perf_counter()
    vae = bv.nn.scvi(
        sc,
        "stim",
        scvi_params=bv.nn.ScviParams(max_epochs=max_epochs),
        backend=backend,
        device=device,
        seed=seed,
        verbose=False,
    )
    t1 = time.perf_counter()
    bv.nn.scanvi(
        sc,
        "label",
        unlabelled=HIDDEN,
        pretrained=vae,
        device=device,
        seed=seed,
        verbose=False,
    )
    t2 = time.perf_counter()
    pred = sc.obs(cols=["predicted_label"], filtered=True)["predicted_label"]
    return pred.to_numpy(), t1 - t0, t2 - t1


def run_classic(
    ref: bv.SingleCells, query: bv.SingleCells, method: str, seed: int
) -> tuple[np.ndarray, float]:
    """Predictions for the query cells, and the seconds they took."""
    t0 = time.perf_counter()
    if method == "symphony":
        reference = bv.annotate.build_symphony_ref(
            ref, "ind", ref.map.hvg, label_columns=["label"], seed=seed, verbose=False
        )
        bv.annotate.map_symphony_query(
            reference, query, batch_column="ind", verbose=False
        )
        pred = bv.annotate.transfer_labels_symphony(
            reference, query, "label", seed=seed, verbose=False
        )
    else:
        bv.pp.calculate_pca(query, no_pcs=30, verbose=False)
        pred = bv.annotate.transfer_labels_seurat(
            ref, query, "label", query.cache.pca_factors, seed=seed
        )
    return pred["predicted_label"].to_numpy(), time.perf_counter() - t0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out_dir", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--max-epochs", type=int, default=None)
    p.add_argument("--device", default="mps", choices=["cpu", "mps"])
    p.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "scanvi_runs.tsv"

    with tempfile.TemporaryDirectory() as tmp:
        sc = load_kang(Path(tmp) / "all")
        obs = sc.obs(cols=["cell", "stim"], filtered=True).cast(pl.String)
        hidden = (obs["stim"] == "stim").to_numpy()
        truth = obs["cell"].to_numpy()
        if "scvi_tools" in args.arms:
            adata = as_adata(sc)
        if {"symphony", "seurat"} & set(args.arms):
            ref = load_kang(Path(tmp) / "ctrl", "ctrl")
            query = load_kang(Path(tmp) / "stim", "stim")
            assert np.array_equal(
                query.obs(cols=["cell"], filtered=True)["cell"].cast(pl.String),
                truth[hidden],
            )
        print(f"{len(truth)} cells, {hidden.sum()} hidden", file=sys.stderr)

        for seed in args.seeds:
            for arm in args.arms:
                scvi_s = 0.0
                match arm:
                    case "scvi_tools":
                        pred, scvi_s, label_s = run_scvi_tools(
                            adata, seed, args.max_epochs, args.device
                        )
                        pred = pred[hidden]
                    case "symphony" | "seurat":
                        pred, label_s = run_classic(ref, query, arm, seed)
                    case _:
                        pred, scvi_s, label_s = run_bixverse(
                            sc,
                            arm.removeprefix("bv_"),
                            seed,
                            args.max_epochs,
                            args.device,
                        )
                        pred = pred[hidden]
                pred = pred.astype(str)
                row = {
                    "arm": arm,
                    "seed": seed,
                    "scvi_s": round(scvi_s, 1),
                    "label_s": round(label_s, 1),
                    "accuracy": accuracy_score(truth[hidden], pred),
                    "macro_f1": f1_score(truth[hidden], pred, average="macro"),
                }
                print(row, file=sys.stderr, flush=True)
                pd.DataFrame([row]).to_csv(
                    path, sep="\t", index=False, mode="a", header=not path.exists()
                )


if __name__ == "__main__":
    main()
