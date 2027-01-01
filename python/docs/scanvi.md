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
| scvi-tools `SCANVI` | mps | 20.6 | 55.4 | 0.930 | 0.836 |
| bixverse torch | mps | 8.3 | 21.3 | 0.935 | 0.852 |
| bixverse MLX | gpu | 6.7 | 14.1 | 0.932 | 0.843 |
| bixverse JAX | cpu | 14.4 | 22.4 | 0.932 | 0.854 |
| Seurat anchors | cpu | | 3.7 | 0.924 | 0.846 |
| Symphony | cpu | | 0.6 | 0.872 | 0.756 |

One seed on an M1 Max, with scVI cut to 10 epochs and the default 10 for scANVI. Read
the differences between the four scANVI arms as noise. Seurat and Symphony are the
bixverse ports, each with the HVGs of its reference.

`dev/scvi_validation/run_scanvi.py` reproduces the table.
