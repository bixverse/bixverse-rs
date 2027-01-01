"""scANVI on MLX: the same model as `bixverse.nn._scanvi_torch`, layer for layer.

References:
    Xu et al., Molecular Systems Biology, 2021.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from beartype import beartype

from .._validate import Verbose
from ._data import CellCounts, iterate_labelled
from ._mlx import (
    EVAL_BATCH_SIZE,
    Vae,
    _batches,
    _Encoder,
    _FcLayers,
    draw_normal,
    fit_model,
    kl_normal_std,
    to_state,
    torch_state_to_mlx,
)
from ._params import ScanviFit, ScanviHistory, ScanviParams, resolve_max_epochs

__all__ = ["classify", "from_state", "to_state", "train"]

#############
# Modules   #
#############


class _Classifier(nn.Module):
    """Label logits from z1."""

    def __init__(self, n_labels: int, params: ScanviParams) -> None:
        """Build the classifier.

        Args:
            n_labels: Labels.
            params: Hyperparameters.
        """
        super().__init__()
        if params.linear_classifier:
            self.classifier = [nn.Linear(params.n_latent, n_labels)]
        else:
            self.classifier = [
                _FcLayers(
                    params.n_latent, params.n_hidden, 0, params, params.dropout_rate
                ),
                nn.Linear(params.n_hidden, n_labels),
            ]

    def __call__(self, z: mx.array) -> mx.array:
        """Logits, `(n, n_labels)`, of latents `(n, n_latent)`."""
        for layer in self.classifier:
            z = layer(z)
        return z


class _LatentDecoder(nn.Module):
    """p(z1 | z2, y)."""

    def __init__(self, n_labels: int, params: ScanviParams) -> None:
        """Build the decoder.

        Args:
            n_labels: Labels; one-hot injected per layer.
            params: Hyperparameters.
        """
        super().__init__()
        self.decoder = _FcLayers(
            params.n_latent, params.n_hidden, n_labels, params, 0.0
        )
        self.mean_decoder = nn.Linear(params.n_hidden, params.n_latent)
        self.var_decoder = nn.Linear(params.n_hidden, params.n_latent)

    def __call__(self, z2: mx.array, y: mx.array) -> tuple[mx.array, mx.array]:
        """`(mean, variance)` of z1 given z2 and one-hot labels."""
        p = self.decoder(z2, y)
        return self.mean_decoder(p), mx.exp(self.var_decoder(p))


def _log_normal(x: mx.array, mean: mx.array, var: mx.array) -> mx.array:
    """log N(x; mean, var) summed over the latent axis."""
    return -0.5 * (mx.log(2 * math.pi * var) + mx.square(x - mean) / var).sum(-1)


class ScanVae(Vae):
    """scANVI on MLX: the torch `ScanVae`, ported."""

    def __init__(
        self, n_input: int, n_batch: int, n_labels: int, params: ScanviParams
    ) -> None:
        """Build the model.

        Args:
            n_input: Genes.
            n_batch: Batches.
            n_labels: Labels, at least two.
            params: Hyperparameters.
        """
        super().__init__(n_input, n_batch, params)
        self.n_labels = n_labels
        self.classification_ratio = params.classification_ratio
        self.classifier = _Classifier(n_labels, params)
        self.encoder_z2_z1 = _Encoder(params.n_latent, params, n_cov=n_labels)
        self.decoder_z1_z2 = _LatentDecoder(n_labels, params)

    def __call__(  # ty: ignore[incompatible-method-override]
        self,
        x: mx.array,
        batch: mx.array,
        x_labelled: mx.array,
        y: mx.array,
        kl_w: float | mx.array,
        sample: bool = True,
    ) -> dict[str, mx.array]:
        """Loss for one minibatch; see the torch `ScanVae.forward`.

        Args:
            x: Raw counts, `(n, g)`.
            batch: Batch codes, `(n,)`.
            x_labelled: Raw counts of labelled cells, `(m, g)`.
            y: Their label codes, `(m,)`.
            kl_w: KL weight.
            sample: Use draws of z1 and z2 rather than their means.

        Returns:
            The terms of the torch `ScanVae.forward`.
        """
        qz1_m, qz1_v, z1, reconstruction = self.autoencode(x, batch, sample)
        n, k = z1.shape[0], self.n_labels

        # every cell under every label: row `label * n + cell`
        labels = mx.repeat(mx.eye(k), n, axis=0)
        z1s = mx.tile(z1, (k, 1))
        qz2_m, qz2_v = self.encoder_z2_z1(z1s, labels)
        z2 = draw_normal(qz2_m, qz2_v) if sample else qz2_m
        pz1_m, pz1_v = self.decoder_z1_z2(z2, labels)
        log_pz1 = _log_normal(z1s, pz1_m, pz1_v).reshape(k, n).T
        kl_z2 = kl_normal_std(qz2_m, qz2_v).reshape(k, n).T

        log_probs = nn.log_softmax(self.classifier(z1), axis=-1)
        probs = mx.exp(log_probs)
        reconstruction = (
            reconstruction + _log_normal(z1, qz1_m, qz1_v) - (log_pz1 * probs).sum(-1)
        )
        kl_y = (probs * log_probs).sum(-1) + math.log(k)
        kl = (kl_z2 * probs).sum(-1) + kl_y

        logits = self.classifier(self.z_encoder(mx.log1p(x_labelled))[0])
        classification = nn.losses.cross_entropy(logits, y, reduction="mean")
        return {
            "loss": mx.mean(reconstruction + kl_w * kl)
            + self.classification_ratio * classification,
            "reconstruction": reconstruction,
            "kl": kl,
            "classification": classification,
            "accuracy": (logits.argmax(-1) == y).astype(x.dtype).mean(),
        }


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
) -> tuple[ScanVae, str, ScanviHistory]:
    """Fit scANVI; see the torch `train`.

    Args:
        data: The cells to train on, labelled or not.
        labelled: The labelled ones among them, with label codes.
        n_batch: Batches.
        n_labels: Labels.
        params: Hyperparameters.
        pretrained: `to_state` output of a trained scVI to start from.
        device: Ignored; MLX runs on the GPU.
        seed: Seeds the initialisation, the sampling and the shuffles.
        verbose: As for `run_epochs`.

    Returns:
        The fitted model in eval mode, its device and the history.
    """
    mx.random.seed(seed)
    model = ScanVae(len(data.genes), n_batch, n_labels, params)
    if pretrained is not None:
        weights = torch_state_to_mlx(to_state(model) | pretrained)
        model.load_weights(weights, strict=True)

    def batches(epoch: int) -> Iterator[tuple[mx.array, ...]]:
        """Batches of all cells, each with one of labelled cells."""
        full = _batches(
            data, batch_size=params.batch_size, shuffle=True, seed=seed + epoch
        )
        cycled = iterate_labelled(
            labelled,
            batch_size=params.batch_size,
            n_samples_per_label=params.n_samples_per_label,
            seed=seed + epoch,
        )
        for (x, b), (x_labelled, y) in zip(full, cycled, strict=False):
            yield x, b, mx.array(x_labelled), mx.array(y.astype(np.int32))

    history = ScanviHistory()
    fit_model(
        model,
        batches,
        history,
        params=params,
        n_epochs=resolve_max_epochs(
            params, len(data.cells), pretrained=pretrained is not None
        ),
        model_name="scANVI",
        verbose=verbose,
    )
    return model, "gpu", history


@beartype
def classify(fit: ScanviFit, data: CellCounts) -> tuple[np.ndarray, np.ndarray]:
    """Posterior means of z1 and the label probabilities at them, in cell order.

    Args:
        fit: An MLX `ScanviFit`.
        data: The cells.

    Returns:
        `(latent, probabilities)`: `(n, n_latent)` and `(n, n_labels)`.
    """
    latent, probs = [], []
    for x, _ in _batches(data, batch_size=EVAL_BATCH_SIZE, shuffle=False):
        z = fit.model.z_encoder(mx.log1p(x))[0]
        p = mx.softmax(fit.model.classifier(z), axis=-1)
        mx.eval(z, p)
        latent.append(np.array(z))
        probs.append(np.array(p))
    return np.concatenate(latent), np.concatenate(probs)


@beartype
def from_state(
    state: dict[str, np.ndarray],
    n_input: int,
    n_batch: int,
    n_labels: int,
    params: ScanviParams,
    device: str,
) -> tuple[ScanVae, str]:
    """Rebuild a model from `to_state` output of any backend.

    Args:
        state: The weights.
        n_input: Genes.
        n_batch: Batches.
        n_labels: Labels.
        params: Hyperparameters.
        device: Ignored; MLX runs on the GPU.

    Returns:
        The model in eval mode, and its device.
    """
    model = ScanVae(n_input, n_batch, n_labels, params)
    model.load_weights(torch_state_to_mlx(state), strict=True)
    mx.eval(model.parameters())
    model.eval()
    return model, "gpu"
