# %% [markdown]
# # Label transfer with scANVI
#
# ## Intro
#
# You have cells with labels and cells without. scANVI
# ([Xu, et al., 2021](https://doi.org/10.15252/msb.20209620)) puts both into one
# model: an scVI whose latent space also has to predict the labels of the cells
# that have one. The rest get theirs from the classifier.
#
# The data is made for a fair test. [Kang, et al.](https://doi.org/10.1038/nbt.4042)
# split PBMCs of eight lupus donors in two and hit one half with IFN-β, which
# shifts the expression of every cell type. We hide the published labels of all
# stimulated cells, transfer them over from the control cells and check the answer.
#
# How does this stack up against scvi-tools' own `SCANVI`? Same data, same split,
# and the numbers are on the [scANVI page](../scanvi.md).
#
# You need one of the backends: `bixverse[torch]` here, `bixverse[mlx]` and
# `bixverse[jax]` work the same.

# %%
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

import bixverse as bv
import bixverse.embed
from bixverse.params import MinQualityParams

# %% [markdown]
# ## The data
#
# Singlets with a published cell type only. The obs column `cell` is the truth and
# `label` is what the model gets to see: the type for control cells, "Unknown" for
# the stimulated ones.

# %%
tempdir = tempfile.TemporaryDirectory()


def load_kang(name: str, condition: str | None = None) -> bv.SingleCells:
    """The annotated singlets, all of them or those of one condition."""
    sc = bv.io.load_h5ad(
        Path(tempdir.name) / name,
        bv.io.download_kang_pbmc(),
        qc=MinQualityParams(min_unique_genes=200, min_lib_size=500, min_cells=20),
        verbose=False,
    )
    keep = (pl.col("multiplets") == "singlet") & pl.col("cell").is_not_null()
    if condition is not None:
        keep &= pl.col("stim") == condition
    sc.set_cells_to_keep(sc.obs().filter(keep)["cell_idx"].to_numpy())
    sc.add_obs(
        sc.obs(filtered=True).select(
            "cell_idx",
            label=pl.when(pl.col("stim") == "ctrl")
            .then(pl.col("cell").cast(pl.String))
            .otherwise(pl.lit("Unknown")),
        )
    )
    bv.pp.find_hvg(sc, hvg_no=2000, verbose=False)
    return sc


sc = load_kang("kang")

sc.obs(cols=["cell", "stim"], filtered=True).pivot(
    on="stim", index="cell", values="stim", aggregate_function="len"
).sort("ctrl", descending=True)

# %% [markdown]
# ## scVI first
#
# Start from a trained scVI. It learns from every cell without looking at a label,
# and scANVI then only has to bend that latent space a little. Leave `pretrained`
# out and scANVI trains from scratch instead, which takes the full number of epochs.
#
# The condition is our batch. 50 epochs keep this page quick; leave `scvi_params`
# out for scvi-tools' heuristic, which would run 326 here.

# %%
vae = bv.nn.scvi(
    sc,
    "stim",
    scvi_params=bv.nn.ScviParams(max_epochs=50),
    backend="torch",
    verbose=False,
)

vae

# %% [markdown]
# ## Then scANVI
#
# Genes, batches and network come from the scVI, so the labels are all that's left
# to name. Null always counts as unlabelled, and `unlabelled` adds a value that
# means the same.

# %%
fit = bv.nn.scanvi(sc, "label", unlabelled="Unknown", pretrained=vae, verbose=False)

fit

# %% [markdown]
# Ten epochs on top of the scVI, same as scvi-tools. The history has the
# cross-entropy and the accuracy on the labelled cells. Those are training numbers,
# so they say nothing about the stimulated cells.

# %%
pl.DataFrame(
    {
        "epoch": range(1, len(fit.history.loss) + 1),
        "loss": fit.history.loss,
        "classification": fit.history.classification,
        "accuracy": fit.history.accuracy,
    }
)

# %% [markdown]
# ## Did it work?
#
# The predictions are in the obs as `predicted_label` and `confidence_label`. Now the
# hidden labels come back out.

# %%
obs = sc.obs(
    cols=["stim", "cell", "predicted_label", "confidence_label"], filtered=True
).with_columns(
    pl.col("cell").cast(pl.String),
    correct=pl.col("predicted_label") == pl.col("cell").cast(pl.String),
)
hidden = obs.filter(pl.col("stim") == "stim")

scanvi_accuracy = hidden["correct"].mean()
print(f"{scanvi_accuracy:.1%} of {hidden.height} hidden labels recovered")

# %% [markdown]
# One number hides the rare types, so here is the confusion matrix. Rows are the
# published types and sum to one.

# %%
types = fit.label_categories.tolist()
counts = (
    hidden.pivot(
        on="predicted_label", index="cell", values="stim", aggregate_function="len"
    )
    .sort("cell")
    .fill_null(0)
)
confusion = np.column_stack(
    [
        counts[t].to_numpy() if t in counts.columns else np.zeros(counts.height)
        for t in types
    ]
)
confusion = confusion / confusion.sum(axis=1, keepdims=True)

fig, ax = plt.subplots(figsize=(6.5, 5.5), layout="constrained")
ax.imshow(confusion, cmap="Blues", vmin=0, vmax=1)
for i, j in np.ndindex(confusion.shape):
    if confusion[i, j] >= 0.005:
        ax.text(
            j,
            i,
            f"{confusion[i, j]:.2f}",
            ha="center",
            va="center",
            color="white" if confusion[i, j] > 0.5 else "black",
        )
ax.set_xticks(range(len(types)), types, rotation=40, ha="right")
ax.set_yticks(range(len(types)), types)
ax.set_xlabel("scANVI")
ax.set_ylabel("Published")
ax.set_title("Stimulated cells, labels hidden in training")
plt.show()

# %% [markdown]
# Most of what goes wrong stays in the family: CD14+ against FCGR3A+ monocytes, CD8 T
# against NK cells. Megakaryocytes do worst, with 95 labelled cells to learn from.
#
# Does the confidence know when it is wrong?

# %%
hidden.group_by("correct").agg(
    pl.len(),
    median_confidence=pl.col("confidence_label").median(),
    above_90=(pl.col("confidence_label") > 0.9).mean(),
).sort("correct")

# %% [markdown]
# A bit, but it's overconfident. More than half of the wrong calls sit above 0.9, so a
# low confidence is a good reason to look again and a high one is no proof.
#
# ## The latent space
#
# Uncorrected PCA against scANVI, coloured by condition and by published type. The
# embedding is in `sc.cache.embeddings["scanvi"]`, so the neighbours and the
# UMAP take it by name.

# %%
bv.pp.calculate_pca(sc, no_pcs=30, verbose=False)
fig, axes = plt.subplots(2, 2, figsize=(12, 10), layout="constrained")
for row, name in zip(axes, ("pca", "scanvi"), strict=True):
    bv.graph.find_neighbours(sc, embd_to_use=name, verbose=False)
    bv.embed.umap(sc, embd_to_use=name, slot_name=f"umap_{name}")
    for ax, column in zip(row, ("stim", "cell"), strict=True):
        bv.pl.embedding_plot(sc, f"umap_{name}", column, discrete=True, ax=ax)
        ax.set_title(f"{name}: {column}")
plt.show()

# %% [markdown]
# ## Symphony on the same split
#
# The alternative in bixverse is Symphony, covered in the
# [annotation vignette](cell_type_annotation.ipynb). It wants reference and query as
# two experiments, and never trains on the query.

# %%
reference, query = load_kang("ctrl", "ctrl"), load_kang("stim", "stim")
assert reference.map.hvg is not None

symphony = bv.annotate.build_symphony_ref(
    reference, "ind", reference.map.hvg, label_columns=["label"], verbose=False
)
bv.annotate.map_symphony_query(symphony, query, batch_column="ind", verbose=False)
pred = bv.annotate.transfer_labels_symphony(symphony, query, "label", verbose=False)

truth = query.obs(cols=["cell"], filtered=True)["cell"].cast(pl.String)
symphony_accuracy = (pred["predicted_label"] == truth).mean()

pl.DataFrame(
    {
        "method": ["scANVI", "Symphony"],
        "accuracy": [scanvi_accuracy, symphony_accuracy],
    }
)

# %% [markdown]
# Symphony takes about a second here and needs neither a GPU nor a deep learning
# framework. Try it first if your query looks like your reference. IFN-β moves these
# cells a long way, and that's where scANVI earns its training time.
#
# ## Keep the model
#
# `save_scanvi` writes one `.npz` which any of the three backends opens, so you can
# train on a GPU and predict on a laptop.
# `scanvi_predict` labels another experiment with it and matches the genes by id.
# It returns the probability of every label as well.

# %%
model_path = Path(tempdir.name) / "scanvi.npz"
bv.nn.save_scanvi(fit, model_path)

loaded = bv.nn.load_scanvi(model_path)
scores = bv.nn.scanvi_predict(query, loaded)

scores.head()

# %% [markdown]
# ## Does the query have to be in the training?
#
# No, but watch out. `scanvi_predict` takes cells from a batch the model has never
# seen, and nothing corrects for that batch. This is not scArches. Here is the
# same transfer with a model that only ever saw control cells:

# %%
ctrl_vae = bv.nn.scvi(
    reference,
    scvi_params=bv.nn.ScviParams(max_epochs=50),
    backend="torch",
    verbose=False,
)
ctrl_fit = bv.nn.scanvi(reference, "label", pretrained=ctrl_vae, verbose=False)
unseen = bv.nn.scanvi_predict(query, ctrl_fit)

pl.DataFrame(
    {
        "query cells": ["in the training, unlabelled", "not in the training"],
        "accuracy": [
            scanvi_accuracy,
            (unseen["predicted_label"] == truth).mean(),
        ],
    }
)

# %% [markdown]
# It loses little on this data. With a stronger batch effect it will lose more, so train
# with the query in if you can.
#
# A cell type that is missing from the labels cannot be predicted either: the
# probabilities sum to one over the types it knows. Check the confidence per cluster
# before you trust a transfer into a tissue with new cell types.

# %%
tempdir.cleanup()
