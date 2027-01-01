"""scANVI on torch: the scVI of `bixverse.nn._torch` plus a label model.

Layers and parameter names follow scvi-tools' `SCANVAE` (module
`scvi.module._scanvae`). Its `y_prior` is not a parameter here: the label prior
is uniform, which is all scvi-tools' `SCANVI` ever sets.

References:
    Xu et al., Molecular Systems Biology, 2021.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
import torch
from beartype import beartype
from torch import nn
from torch.nn import functional as F  # noqa: N812 - torch convention

from .._validate import Verbose
from ._data import CellCounts, iterate_labelled
from ._params import ScanviFit, ScanviHistory, ScanviParams, resolve_max_epochs
from ._torch import (
    EVAL_BATCH_SIZE,
    Vae,
    _batches,
    _Encoder,
    _FcLayers,
    draw_normal,
    fit_model,
    kl_normal_std,
    load_weights,
    resolve_device,
    to_state,
)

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
            layers: list[nn.Module] = [nn.Linear(params.n_latent, n_labels)]
        else:
            layers = [
                _FcLayers(
                    params.n_latent, params.n_hidden, 0, params, params.dropout_rate
                ),
                nn.Linear(params.n_hidden, n_labels),
            ]
        self.classifier = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Logits, `(n, n_labels)`, of latents `(n, n_latent)`."""
        return self.classifier(z)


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

    def forward(
        self, z2: torch.Tensor, y: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`(mean, variance)` of z1 given z2 and one-hot labels."""
        p = self.decoder(z2, y)
        return self.mean_decoder(p), torch.exp(self.var_decoder(p))


@beartype
def _log_normal(x: torch.Tensor, mean: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
    """log N(x; mean, var) summed over the latent axis."""
    return -0.5 * (torch.log(2 * math.pi * var) + (x - mean).pow(2) / var).sum(-1)


class ScanVae(Vae):
    """scANVI: scVI with a classifier on z1 and a label-conditional prior of z1."""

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

    def forward(  # ty: ignore[incompatible-method-override]
        self,
        x: torch.Tensor,
        batch: torch.Tensor,
        x_labelled: torch.Tensor,
        y: torch.Tensor,
        kl_w: float,
        sample: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Loss for one minibatch, as scvi-tools' `SCANVAE.loss`.

        The labels only enter through the classification loss. Every cell of `x`,
        labelled or not, sums over all labels weighted by the classifier.

        Args:
            x: Raw counts, `(n, g)`.
            batch: Batch codes, `(n,)`.
            x_labelled: Raw counts of labelled cells, `(m, g)`.
            y: Their label codes, `(m,)`.
            kl_w: KL weight.
            sample: Use reparameterised draws of z1 and z2 rather than their
                means, which are for exact comparisons.

        Returns:
            Scalars `loss`, `classification` and `accuracy`, and per-cell
            `reconstruction` and `kl`.
        """
        qz1_m, qz1_v, z1, reconstruction = self.autoencode(x, batch, sample)
        n, k = z1.shape[0], self.n_labels

        # every cell under every label: row `label * n + cell`
        labels = torch.eye(k, device=x.device).repeat_interleave(n, dim=0)
        z1s = z1.repeat(k, 1)
        qz2_m, qz2_v = self.encoder_z2_z1(z1s, labels)
        z2 = draw_normal(qz2_m, qz2_v) if sample else qz2_m
        pz1_m, pz1_v = self.decoder_z1_z2(z2, labels)
        log_pz1 = _log_normal(z1s, pz1_m, pz1_v).view(k, n).t()
        kl_z2 = kl_normal_std(qz2_m, qz2_v).view(k, n).t()

        log_probs = F.log_softmax(self.classifier(z1), dim=-1)
        probs = log_probs.exp()
        reconstruction = (
            reconstruction + _log_normal(z1, qz1_m, qz1_v) - (log_pz1 * probs).sum(-1)
        )
        kl_y = (probs * log_probs).sum(-1) + math.log(k)
        kl = (kl_z2 * probs).sum(-1) + kl_y

        logits = self.classifier(self.z_encoder(torch.log1p(x_labelled))[0])
        classification = F.cross_entropy(logits, y)
        return {
            "loss": torch.mean(reconstruction + kl_w * kl)
            + self.classification_ratio * classification,
            "reconstruction": reconstruction,
            "kl": kl,
            "classification": classification,
            "accuracy": (logits.argmax(-1) == y).float().mean(),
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
    """Fit scANVI.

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
        The fitted model in eval mode, its device and the history.
    """
    dev = resolve_device(device)
    torch.manual_seed(seed)
    model = ScanVae(len(data.genes), n_batch, n_labels, params)
    if pretrained is not None:
        load_weights(model, to_state(model) | pretrained)
    model = model.to(dev)

    def batches(epoch: int) -> Iterator[tuple[torch.Tensor, ...]]:
        """Batches of all cells, each with one of labelled cells."""
        full = _batches(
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
                torch.from_numpy(x_labelled).to(dev, non_blocking=True),
                torch.from_numpy(y).to(dev, non_blocking=True),
            )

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
    return model, str(dev), history


@beartype
def classify(fit: ScanviFit, data: CellCounts) -> tuple[np.ndarray, np.ndarray]:
    """Posterior means of z1 and the label probabilities at them, in cell order.

    Args:
        fit: A torch `ScanviFit`.
        data: The cells.

    Returns:
        `(latent, probabilities)`: `(n, n_latent)` and `(n, n_labels)`.
    """
    latent, probs = [], []
    with torch.inference_mode():
        for x, _ in _batches(
            data, torch.device(fit.device), batch_size=EVAL_BATCH_SIZE, shuffle=False
        ):
            z = fit.model.z_encoder(torch.log1p(x))[0]
            latent.append(z.cpu().numpy())
            probs.append(F.softmax(fit.model.classifier(z), dim=-1).cpu().numpy())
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
        device: Device string, see `resolve_device`.

    Returns:
        The model in eval mode, and its device.
    """
    dev = resolve_device(device)
    model = ScanVae(n_input, n_batch, n_labels, params)
    load_weights(model, state)
    return model.to(dev).eval(), str(dev)
