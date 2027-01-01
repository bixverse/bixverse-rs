"""scANVI on JAX: the same model as `bixverse.nn._scanvi_torch`, layer for layer.

The model is the `Vae` record of `bixverse.nn._jax` with three more entries in its
parameters and BatchNorm statistics: `classifier`, `encoder_z2_z1` and
`decoder_z1_z2`.

References:
    Xu et al., Molecular Systems Biology, 2021.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from beartype import beartype

from .._validate import Verbose
from . import _jax as base
from ._data import CellCounts, iterate_labelled
from ._params import ScanviFit, ScanviHistory, ScanviParams, resolve_max_epochs

###########
# Model   #
###########


@beartype
def init_scanvae(
    key: jax.Array, n_input: int, n_batch: int, n_labels: int, params: ScanviParams
) -> base.Vae:
    """A freshly initialised model, initialised as the torch one.

    Args:
        key: PRNG key.
        n_input: Genes.
        n_batch: Batches.
        n_labels: Labels, at least two.
        params: Hyperparameters.

    Returns:
        The model.
    """
    k = jax.random.split(key, 9)
    hidden, latent = params.n_hidden, params.n_latent
    vae = base.init_vae(k[0], n_input, n_batch, params)
    blocks, cls_state, width = [], [], latent
    if not params.linear_classifier:
        blocks, cls_state = base._init_stack(k[1], latent, hidden, 0, params)
        width = hidden
    enc, enc_state = base._init_stack(k[2], latent, hidden, n_labels, params)
    dec, dec_state = base._init_stack(k[3], latent, hidden, n_labels, params)
    vae.params |= {
        "classifier": {
            "blocks": blocks,
            "out": base._init_linear(k[4], width, n_labels),
        },
        "encoder_z2_z1": {
            "encoder": enc,
            "mean_encoder": base._init_linear(k[5], hidden, latent),
            "var_encoder": base._init_linear(k[6], hidden, latent),
        },
        "decoder_z1_z2": {
            "decoder": dec,
            "mean_decoder": base._init_linear(k[7], hidden, latent),
            "var_decoder": base._init_linear(k[8], hidden, latent),
        },
    }
    vae.state |= {
        "classifier": cls_state,
        "encoder_z2_z1": enc_state,
        "decoder_z1_z2": dec_state,
    }
    return vae


@beartype
def _logits(
    p: dict,
    state: list[dict],
    z: jax.Array,
    key: jax.Array,
    *,
    dropout: float,
    train: bool,
) -> tuple[jax.Array, list[dict]]:
    """Label logits from z1, and the classifier's BatchNorm statistics."""
    if p["blocks"]:
        z, state = base._stack(
            p["blocks"], state, z, None, key, dropout=dropout, train=train
        )
    return base._linear(p["out"], z), state


@beartype
def _log_normal(x: jax.Array, mean: jax.Array, var: jax.Array) -> jax.Array:
    """log N(x; mean, var) summed over the latent axis."""
    return -0.5 * (jnp.log(2 * math.pi * var) + jnp.square(x - mean) / var).sum(-1)


@beartype
def forward(
    params: dict,
    state: dict,
    x: jax.Array,
    batch: jax.Array,
    x_labelled: jax.Array,
    y: jax.Array,
    kl_w: float | jax.Array,
    key: jax.Array,
    *,
    n_batch: int,
    dropout: float,
    classification_ratio: float | int,
    train: bool,
    sample: bool = True,
) -> tuple[dict[str, jax.Array], dict]:
    """Loss for one minibatch; see the torch `ScanVae.forward`.

    Args:
        params: Trainable pytree.
        state: BatchNorm statistics.
        x: Raw counts, `(n, g)`.
        batch: Batch codes, `(n,)`.
        x_labelled: Raw counts of labelled cells, `(m, g)`.
        y: Their label codes, `(m,)`.
        kl_w: KL weight.
        key: PRNG key for dropout and the draws of z1 and z2.
        n_batch: Batches.
        dropout: Dropout rate of the encoders and the classifier.
        classification_ratio: Weight of the classification loss.
        train: Training mode for BatchNorm and dropout.
        sample: Use draws of z1 and z2 rather than their means.

    Returns:
        `(out, new_state)`, `out` with the terms of the torch `ScanVae.forward`.
    """
    k_vae, k_enc2, k_z2, k_dec2, k_cls, k_lab, k_lab_cls = jax.random.split(key, 7)
    qz1_m, qz1_v, z1, reconstruction, state = base.autoencode(
        params,
        state,
        x,
        batch,
        k_vae,
        n_batch=n_batch,
        dropout=dropout,
        train=train,
        sample=sample,
    )
    n, k = z1.shape[0], params["classifier"]["out"]["w"].shape[1]

    # every cell under every label: row `label * n + cell`
    labels = jnp.repeat(jnp.eye(k, dtype=x.dtype), n, axis=0)
    z1s = jnp.tile(z1, (k, 1))
    qz2_m, qz2_v, enc_state = base.encode(
        params["encoder_z2_z1"],
        state["encoder_z2_z1"],
        z1s,
        labels,
        k_enc2,
        dropout=dropout,
        train=train,
    )
    z2 = base.draw_normal(k_z2, qz2_m, qz2_v) if sample else qz2_m
    dec = params["decoder_z1_z2"]
    p, dec_state = base._stack(
        dec["decoder"],
        state["decoder_z1_z2"],
        z2,
        labels,
        k_dec2,
        dropout=0.0,
        train=train,
    )
    pz1_m = base._linear(dec["mean_decoder"], p)
    pz1_v = jnp.exp(base._linear(dec["var_decoder"], p))
    log_pz1 = _log_normal(z1s, pz1_m, pz1_v).reshape(k, n).T
    kl_z2 = base.kl_normal_std(qz2_m, qz2_v).reshape(k, n).T

    logits, cls_state = _logits(
        params["classifier"],
        state["classifier"],
        z1,
        k_cls,
        dropout=dropout,
        train=train,
    )
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    probs = jnp.exp(log_probs)
    reconstruction = (
        reconstruction + _log_normal(z1, qz1_m, qz1_v) - (log_pz1 * probs).sum(-1)
    )
    kl_y = (probs * log_probs).sum(-1) + math.log(k)
    kl = (kl_z2 * probs).sum(-1) + kl_y

    # BatchNorm sees the labelled cells after the others, so the state carries over
    z_labelled, _, z_state = base.encode(
        params["z_encoder"],
        state["z_encoder"],
        jnp.log1p(x_labelled),
        None,
        k_lab,
        dropout=dropout,
        train=train,
    )
    logits, cls_state = _logits(
        params["classifier"],
        cls_state,
        z_labelled,
        k_lab_cls,
        dropout=dropout,
        train=train,
    )
    log_y = jnp.take_along_axis(
        jax.nn.log_softmax(logits, axis=-1), y[:, None], axis=-1
    )
    classification = -log_y.mean()
    out = {
        "loss": jnp.mean(reconstruction + kl_w * kl)
        + classification_ratio * classification,
        "reconstruction": reconstruction,
        "kl": kl,
        "classification": classification,
        "accuracy": (logits.argmax(-1) == y).astype(x.dtype).mean(),
    }
    return out, {
        "z_encoder": z_state,
        "decoder": state["decoder"],
        "classifier": cls_state,
        "encoder_z2_z1": enc_state,
        "decoder_z1_z2": dec_state,
    }


################
# Conversion   #
################


@beartype
def torch_state_to_jax(state: Mapping, n_batch: int) -> base.Vae:
    """Convert a torch `ScanVae` (or matching scvi-tools) `state_dict` for JAX.

    Args:
        state: CPU tensors or arrays keyed as in `bixverse.nn._scanvi_torch.ScanVae`.
        n_batch: Batches the model was built with.

    Returns:
        The JAX model, with the same weights and BatchNorm statistics.
    """
    vae = base.torch_state_to_jax(state, n_batch)
    arr = base._as_jax(state)
    blocks, cls_state = base.read_stack(arr, "classifier.classifier.0")
    enc, enc_state = base.read_stack(arr, "encoder_z2_z1.encoder")
    dec, dec_state = base.read_stack(arr, "decoder_z1_z2.decoder")
    vae.params |= {
        "classifier": {
            "blocks": blocks,
            "out": base.read_linear(arr, f"classifier.classifier.{int(bool(blocks))}"),
        },
        "encoder_z2_z1": {
            "encoder": enc,
            "mean_encoder": base.read_linear(arr, "encoder_z2_z1.mean_encoder"),
            "var_encoder": base.read_linear(arr, "encoder_z2_z1.var_encoder"),
        },
        "decoder_z1_z2": {
            "decoder": dec,
            "mean_decoder": base.read_linear(arr, "decoder_z1_z2.mean_decoder"),
            "var_decoder": base.read_linear(arr, "decoder_z1_z2.var_decoder"),
        },
    }
    vae.state |= {
        "classifier": cls_state,
        "encoder_z2_z1": enc_state,
        "decoder_z1_z2": dec_state,
    }
    return vae


@beartype
def to_state(model: base.Vae) -> dict[str, np.ndarray]:
    """The weights under the torch names, undoing `torch_state_to_jax`.

    Args:
        model: The model.

    Returns:
        One array per weight and BatchNorm statistic.
    """
    p, state = model.params, model.state
    cls, enc, dec = p["classifier"], p["encoder_z2_z1"], p["decoder_z1_z2"]
    out = base.to_state(model)
    out |= base.write_stack(
        "classifier.classifier.0", cls["blocks"], state["classifier"]
    )
    out |= base.write_linear(
        f"classifier.classifier.{int(bool(cls['blocks']))}", cls["out"]
    )
    out |= base.write_stack(
        "encoder_z2_z1.encoder", enc["encoder"], state["encoder_z2_z1"]
    )
    out |= base.write_linear("encoder_z2_z1.mean_encoder", enc["mean_encoder"])
    out |= base.write_linear("encoder_z2_z1.var_encoder", enc["var_encoder"])
    out |= base.write_stack(
        "decoder_z1_z2.decoder", dec["decoder"], state["decoder_z1_z2"]
    )
    out |= base.write_linear("decoder_z1_z2.mean_decoder", dec["mean_decoder"])
    out |= base.write_linear("decoder_z1_z2.var_decoder", dec["var_decoder"])
    return out


@beartype
def from_state(
    state: dict[str, np.ndarray],
    n_input: int,
    n_batch: int,
    n_labels: int,
    params: ScanviParams,
    device: str,
) -> tuple[base.Vae, str]:
    """Rebuild a model from `to_state` output of any backend.

    Args:
        state: The weights, which fix the layer widths.
        n_input: Unused.
        n_batch: Batches.
        n_labels: Unused.
        params: Unused.
        device: Device string, see `resolve_device`.

    Returns:
        The model, and its platform.
    """
    del n_input, n_labels, params
    return torch_state_to_jax(state, n_batch), base.resolve_device(device).platform


#############
# Training  #
#############


@beartype
def train(
    data: CellCounts,
    labelled: CellCounts,
    n_batch: int,
    n_labels: int,
    *,
    params: ScanviParams,
    pretrained: dict[str, np.ndarray] | None,
    device: str,
    seed: int,
    verbose: Verbose,
) -> tuple[base.Vae, str, ScanviHistory]:
    """Fit scANVI; see the torch `train`.

    Args:
        data: The cells to train on, labelled or not.
        labelled: The labelled ones among them, with label codes.
        n_batch: Batches.
        n_labels: Labels.
        params: Hyperparameters.
        pretrained: `to_state` output of a trained scVI to start from.
        device: Device string, see `resolve_device`.
        seed: Seeds the initialisation, the sampling and the shuffles.
        verbose: As for `run_epochs`.

    Returns:
        The fitted model, its platform and the history.
    """
    dev = base.resolve_device(device)
    k_init, key = jax.random.split(jax.random.key(seed))
    model = init_scanvae(k_init, len(data.genes), n_batch, n_labels, params)
    if pretrained is not None:
        vae = base.torch_state_to_jax(pretrained, n_batch)
        model.params |= vae.params
        model.state |= vae.state

    def batches(epoch: int) -> Iterator[tuple[jax.Array, ...]]:
        """Batches of all cells, each with one of labelled cells."""
        full = base._batches(
            data, dev, batch_size=params.batch_size, shuffle=True, seed=seed + epoch
        )
        cycled = iterate_labelled(
            labelled,
            batch_size=params.batch_size,
            n_samples_per_label=params.n_samples_per_label,
            seed=seed + epoch,
        )
        for (x, b), (x_labelled, y) in zip(full, cycled, strict=False):
            yield (
                x,
                b,
                jax.device_put(x_labelled, dev),
                jax.device_put(y.astype(np.int32), dev),
            )

    history = ScanviHistory()
    model = base.fit_model(
        model,
        partial(
            forward,
            n_batch=n_batch,
            dropout=params.dropout_rate,
            classification_ratio=params.classification_ratio,
            train=True,
        ),
        batches,
        history,
        key,
        params=params,
        device=dev,
        n_epochs=resolve_max_epochs(
            params, len(data.cells), pretrained=pretrained is not None
        ),
        model_name="scANVI",
        verbose=verbose,
    )
    return model, dev.platform, history


@beartype
def classify(fit: ScanviFit, data: CellCounts) -> tuple[np.ndarray, np.ndarray]:
    """Posterior means of z1 and the label probabilities at them, in cell order.

    Args:
        fit: A JAX `ScanviFit`.
        data: The cells.

    Returns:
        `(latent, probabilities)`: `(n, n_latent)` and `(n, n_labels)`.
    """
    dev = base.resolve_device(fit.device)
    weights, stats = jax.device_put((fit.model.params, fit.model.state), dev)

    @jax.jit
    def run(weights: dict, stats: dict, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Encoder and classifier in eval mode, where the key goes unused."""
        z = base.encode_mean(weights["z_encoder"], stats["z_encoder"], x)
        logits, _ = _logits(
            weights["classifier"],
            stats["classifier"],
            z,
            jax.random.key(0),
            dropout=0.0,
            train=False,
        )
        return z, jax.nn.softmax(logits, axis=-1)

    latent, probs = [], []
    for x, _ in base._batches(
        data, dev, batch_size=base.EVAL_BATCH_SIZE, shuffle=False
    ):
        z, p = run(weights, stats, x)
        latent.append(np.asarray(z))
        probs.append(np.asarray(p))
    return np.concatenate(latent), np.concatenate(probs)
