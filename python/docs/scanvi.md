# scANVI

`bv.nn.scanvi` carries labels from annotated cells over to the rest (Xu et al.,
Molecular Systems Biology, 2021). It is the [scVI](scvi.md) from this package with a
classifier on the latent space and a prior that depends on the label. Same three
backends, same way of reading the counts straight off the store.

The [vignette](vignettes/scanvi_label_transfer.ipynb) runs a transfer from start to
finish.

## Transfer labels

Reference and query go into one experiment. Query cells have null in the label column,
or a value you name with `unlabelled`.

```python
import bixverse as bv

bv.pp.find_hvg(sc, hvg_no=2000)
vae = bv.nn.scvi(sc, "sample_id")
fit = bv.nn.scanvi(sc, "cell_type", unlabelled="Unknown", pretrained=vae)

sc.obs(cols=["predicted_cell_type", "confidence_cell_type"], filtered=True)
```

Every kept cell gets a prediction, the labelled ones included, as from scvi-tools'
`predict()`. Your label column stays as it was. The latent space goes to
`sc.cache.embeddings["scanvi"]`.

With `pretrained`, the genes, the batches and the network are those of the scVI, and
training takes a third of its epochs, ten at most. That is scvi-tools'
`SCANVI.from_scvi_model`. Without it scANVI trains from scratch.

Few cells of some types and plenty of others? `ScanviParams(n_samples_per_label=100)`
draws up to 100 labelled cells per type each epoch.

## Save a model, label another experiment

```python
bv.nn.save_scanvi(fit, "model.npz")
fit = bv.nn.load_scanvi("model.npz", backend="jax")
pred = bv.nn.scanvi_predict(query, fit)  # adds one score_<label> column per label
```

The query may come from a batch the model has never seen, but nothing corrects for that
batch. That would be scArches. Train with the query in, unlabelled, if you can.

## What's in, what's out

Defaults are scvi-tools 1.5.1's `SCANVI` and `SemiSupervisedTrainingPlan`: a
classification loss weighted by 50, a classifier shaped like the encoder
(`linear_classifier=True` for a single layer), a uniform prior over the labels. Each
step takes one batch of all cells and one of labelled cells.

Not there: scArches surgery, a validation split with early stopping, label-wise
dispersion and integrated gradients. scvi-tools holds back 10% of the cells by default.
This trains on all of them, or on `train_cells`.

## How close is it to scvi-tools?

**Same weights, same answer.** The tests load a scvi-tools 1.5.1 `SCANVAE` into ours and
run both on the same batches with z1 and z2 at their means. Loss, reconstruction, KL and
cross-entropy agree to `1e-5`, for NB and ZINB, one and two layers, and the linear
classifier. So do the BatchNorm statistics a training step leaves behind, and the
gradients of every weight to `1e-4`. Our torch weights then go into JAX (`1e-5`) and
MLX (`1e-4`).

**Same training, same kind of result.** 24562 annotated singlets of the Kang PBMCs,
2000 HVGs. The labels of the 12301 IFN-β stimulated cells are hidden and transferred from
the control cells, then scored against the published types:

| arm | device | scVI, s | label transfer, s | accuracy | macro F1 |
| --- | --- | --- | --- | --- | --- |
| scvi-tools `SCANVI` | mps | 639 | 52.6 | 0.933 (0.930 to 0.936) | 0.854 (0.839 to 0.862) |
| bixverse torch | mps | 259 | 20.7 | 0.933 (0.930 to 0.937) | 0.860 (0.854 to 0.863) |
| bixverse MLX | gpu | 160 (96 to 201) | 8.6 | 0.932 (0.931 to 0.934) | 0.859 (0.855 to 0.862) |
| bixverse JAX | cpu | 352 | 22.1 | 0.933 (0.933 to 0.934) | 0.860 (0.858 to 0.863) |
| Seurat anchors | cpu | | 3.7 | 0.924 | 0.846 |
| Symphony | cpu | | 0.6 | 0.890 (0.872 to 0.904) | 0.778 (0.756 to 0.796) |

Means over three seeds on an M1 Max, with the range in brackets, 326 epochs of scVI and
10 of scANVI. The four scANVI arms differ by less than two seeds of the same arm do.
Seurat and Symphony are the bixverse ports, each with the HVGs of its reference. Seurat
gives the same answer for every seed, and comes close at a fraction of the time.

The scVI time on MLX is all over the place: 201, 96 and 184 s for the three seeds, and 226
to 232 s in a later run of that arm alone on a machine that may not have been idle. The
predictions were identical. We don't know why, so don't read much into MLX against torch
on the scVI part.

Where does the gap to scvi-tools on the same device come from? About 60% of it is work
per step that isn't the model. Of 26.5 ms per scANVI step, about 6 go to the argument
checks of `torch.distributions` and 4 to the accuracy, F1 and calibration error it logs
for every batch. Our step takes 10.4 ms. Loading is not it: 0.3 ms per step there, less
here.

`dev/scvi_validation/run_scanvi.py` reproduces the table.
