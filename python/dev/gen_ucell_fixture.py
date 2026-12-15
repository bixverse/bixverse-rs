"""Write the pyUCell fixture the UCell and kNN smoothing tests check against.

Low Poisson counts give ties within every cell and cells with fewer detected
genes than `max_rank`, so the cap, the midranks and the zeros pinned at the cap
are all exercised. The smoothing runs on a connectivity graph whose weights
fall with the neighbour rank, so pyUCell orders the neighbours as the kNN
does. Run from `python/`:

    uv run --no-project --with pyucell==0.8.0 python dev/gen_ucell_fixture.py
"""

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pyucell import compute_ucell_scores, smooth_knn_scores

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures"

rng = np.random.default_rng(7)
n_cells, n_genes, max_rank, k, w_neg = 40, 60, 12, 6, 0.7

depth = rng.uniform(0.05, 1.0, size=(n_cells, 1))
counts = rng.poisson(depth * rng.uniform(0.05, 1.5, size=n_genes))
# the store's QC wants every cell and every gene detected at least once
counts[np.arange(n_cells), np.arange(n_cells) % n_genes] += 1
counts[np.arange(n_genes) % n_cells, np.arange(n_genes)] += 1

genes = [f"gene_{j}" for j in range(n_genes)]
sigs = {
    "plain": genes[0:5],
    "missing": [*genes[5:11], "absent_1", "absent_2"],
    "signed": [f"{g}+" for g in genes[11:17]] + [f"{g}-" for g in genes[17:21]],
    "signed_missing": [f"{g}+" for g in genes[21:25]]
    + ["absent_3+"]
    + [f"{g}-" for g in genes[25:28]]
    + ["absent_4-"],
    "neg_only": [f"{g}-" for g in genes[28:31]],
    "wide": genes[31:41],
}

obs = pd.DataFrame(index=[f"cell_{i}" for i in range(n_cells)])
scores = {}
for missing in ("impute", "skip"):
    adata = ad.AnnData(
        sp.csr_matrix(counts.astype(np.float32)),
        obs=obs.copy(),
        var=pd.DataFrame(index=genes),
    )
    compute_ucell_scores(
        adata,
        sigs,
        max_rank=max_rank,
        missing_genes=missing,
        w_neg=w_neg,
        n_jobs=1,
        suffix="",
    )
    scores[missing] = adata.obs[list(sigs)].to_numpy(dtype=np.float64)

# exact Euclidean kNN on a random embedding, self excluded, nearest first
embd = rng.normal(size=(n_cells, 4))
dist = ((embd[:, None, :] - embd[None, :, :]) ** 2).sum(-1)
np.fill_diagonal(dist, np.inf)
knn = np.argsort(dist, axis=1, kind="stable")[:, :k].astype(np.uint32)
rows = np.repeat(np.arange(n_cells), k)
conn = sp.csr_matrix(
    (np.tile(np.arange(k, 0, -1, dtype=np.float64), n_cells), (rows, knn.ravel())),
    shape=(n_cells, n_cells),
)

smoothed = {}
for up_only in (False, True):
    adata = ad.AnnData(
        sp.csr_matrix(counts.astype(np.float32)),
        obs=pd.DataFrame(scores["impute"], index=obs.index, columns=list(sigs)),
    )
    adata.obsp["conn"] = conn
    smooth_knn_scores(adata, list(sigs), decay=0.25, up_only=up_only, graph_key="conn")
    smoothed[up_only] = adata.obs[[f"{s}_kNN" for s in sigs]].to_numpy(dtype=np.float64)

OUT.mkdir(exist_ok=True)
np.savez(
    OUT / "ucell_pyucell.npz",
    counts=counts.astype(np.int64),
    knn=knn,
    ucell_impute=scores["impute"],
    ucell_skip=scores["skip"],
    smoothed=smoothed[False],
    smoothed_up=smoothed[True],
)
print(f"wrote {OUT / 'ucell_pyucell.npz'}")
