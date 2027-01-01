"""Hyperparameters and fitted-model records, free of any backend."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Literal

import numpy as np
from beartype import beartype

from bixverse._core.repr import compact_repr

###########
# Globals #
###########

Likelihood = Literal["nb", "zinb"]
Backend = Literal["torch", "mlx", "jax"]

#: scvi-tools' epoch heuristic: the cap, and the cell count it starts decaying at.
EPOCHS_CAP: int = 400
EPOCHS_DECAY_AT_N: int = 20_000

#: Training batches smaller than this are skipped. BatchNorm in training mode
#: is undefined on one cell and unstable on two; scvi-tools warns at the same
#: threshold.
MIN_TRAIN_BATCH: int = 3


@dataclass(frozen=True)
class ScviParams:
    """scVI hyperparameters.

    Defaults are scvi-tools 1.5.1's for `SCVI` plus its `TrainingPlan`, so a
    run with defaults on both sides is the same model and the same optimiser.

    Attributes:
        n_hidden: Nodes per hidden layer.
        n_latent: Latent dimensions.
        n_layers: Hidden layers in the encoder and in the decoder.
        dropout_rate: Encoder dropout. The decoder has none, as in scvi-tools.
        gene_likelihood: `"zinb"` (scvi-tools' default) or `"nb"`.
        lr: Adam learning rate.
        weight_decay: Adam L2 penalty (coupled, `torch.optim.Adam` style).
        eps: Adam epsilon. scvi-tools uses 0.01, far above the usual 1e-8.
        batch_size: Cells per training step.
        n_epochs_kl_warmup: Epochs over which the KL weight ramps linearly
            from 0 to 1.
        max_epochs: Training epochs. `None` takes scvi-tools' heuristic,
            `min(round(20000 / n_cells * 400), 400)`.
    """

    n_hidden: int = 128
    n_latent: int = 10
    n_layers: int = 1
    dropout_rate: float = 0.1
    gene_likelihood: Likelihood = "zinb"
    lr: float = 1e-3
    weight_decay: float = 1e-6
    eps: float = 0.01
    batch_size: int = 128
    n_epochs_kl_warmup: int = 400
    max_epochs: int | None = None


@dataclass(repr=False)
class ScviHistory:
    """Per-epoch training means, one entry per epoch.

    Attributes:
        loss: Minibatch loss, reconstruction plus weighted KL.
        reconstruction: Negative log likelihood per cell.
        kl: KL divergence of z per cell.
        kl_weight: The KL weight used that epoch.
    """

    loss: list[float] = field(default_factory=list)
    reconstruction: list[float] = field(default_factory=list)
    kl: list[float] = field(default_factory=list)
    kl_weight: list[float] = field(default_factory=list)

    def terms(self) -> list[str]:
        """Names of the recorded loss terms, all but the KL weight."""
        return [f.name for f in fields(self) if f.name != "kl_weight"]

    def __repr__(self) -> str:
        return compact_repr(
            type(self).__name__,
            n_epochs=len(self.loss),
            final_loss=round(self.loss[-1], 4) if self.loss else None,
        )


@dataclass(repr=False)
class ScviFit:
    """A trained scVI model plus what is needed to use it again.

    Attributes:
        model: The backend model (`torch.nn.Module`, `mlx.nn.Module` or the
            JAX `Vae` record).
        backend: Which backend `model` belongs to.
        params: The hyperparameters it was trained with.
        gene_ids: Ids of the genes the model was trained on, in column order.
        batch_column: The obs column the batches came from, `None` for none.
        batch_categories: Batch labels, in the order of the one-hot columns.
        device: Torch device string, `"gpu"` for MLX, or the JAX platform.
        history: Per-epoch training means. Empty for a fit wrapped around
            weights trained elsewhere.
    """

    model: Any  # torch, MLX or JAX model; none is importable here
    backend: Backend
    params: ScviParams
    gene_ids: np.ndarray
    batch_column: str | None
    batch_categories: np.ndarray
    device: str
    history: ScviHistory = field(default_factory=ScviHistory)

    def __repr__(self) -> str:
        return compact_repr(
            "ScviFit",
            backend=self.backend,
            device=self.device,
            n_genes=len(self.gene_ids),
            n_batches=len(self.batch_categories),
            n_latent=self.params.n_latent,
            n_epochs=len(self.history.loss),
        )


@dataclass(frozen=True)
class ScanviParams(ScviParams):
    """scANVI hyperparameters: those of `ScviParams` and three of its own.

    Defaults are scvi-tools 1.5.1's for `SCANVI` plus its
    `SemiSupervisedTrainingPlan`.

    Attributes:
        max_epochs: Training epochs. `None` takes the heuristic of `ScviParams`,
            and a third of that, between 2 and 10, on top of a trained scVI.
        classification_ratio: Weight of the classification loss.
        linear_classifier: Classify with one linear layer rather than a network
            shaped like the encoder.
        n_samples_per_label: Labelled cells drawn per label and epoch. `None`
            uses all of them.
    """

    classification_ratio: float | int = 50
    linear_classifier: bool = False
    n_samples_per_label: int | None = None


@dataclass(repr=False)
class ScanviHistory(ScviHistory):
    """Per-epoch training means, one entry per epoch.

    Attributes:
        loss: Minibatch loss: reconstruction, weighted KL and weighted
            classification loss.
        reconstruction: Negative log likelihood per cell, plus the z1 terms
            scvi-tools counts towards it.
        kl: KL divergence of z2 and of the label per cell.
        kl_weight: The KL weight used that epoch.
        classification: Cross-entropy on the labelled cells, unweighted.
        accuracy: Fraction of labelled cells called right, in training mode.
    """

    classification: list[float] = field(default_factory=list)
    accuracy: list[float] = field(default_factory=list)


@dataclass(repr=False)
class ScanviFit:
    """A trained scANVI model plus what is needed to use it again.

    Attributes:
        model: The backend model, as in `ScviFit`.
        backend: Which backend `model` belongs to.
        params: The hyperparameters it was trained with.
        gene_ids: Ids of the genes the model was trained on, in column order.
        batch_column: The obs column the batches came from, `None` for none.
        batch_categories: Batch labels, in the order of the one-hot columns.
        label_column: The obs column the labels came from.
        label_categories: The labels it predicts, in the order of its outputs.
        device: Torch device string, `"gpu"` for MLX, or the JAX platform.
        history: Per-epoch training means.
    """

    model: Any  # torch, MLX or JAX model; none is importable here
    backend: Backend
    params: ScanviParams
    gene_ids: np.ndarray
    batch_column: str | None
    batch_categories: np.ndarray
    label_column: str
    label_categories: np.ndarray
    device: str
    history: ScanviHistory = field(default_factory=ScanviHistory)

    def __repr__(self) -> str:
        return compact_repr(
            "ScanviFit",
            backend=self.backend,
            device=self.device,
            n_genes=len(self.gene_ids),
            n_batches=len(self.batch_categories),
            n_labels=len(self.label_categories),
            n_latent=self.params.n_latent,
            n_epochs=len(self.history.loss),
        )


@beartype
def resolve_max_epochs(
    params: ScviParams, n_cells: int, *, pretrained: bool = False
) -> int:
    """Training epochs, applying scvi-tools' heuristic when unset.

    Args:
        params: Hyperparameters.
        n_cells: Cells the model is trained on.
        pretrained: Whether the weights start from a trained scVI.

    Returns:
        The number of epochs to run.
    """
    if params.max_epochs is not None:
        return params.max_epochs
    epochs = min(round(EPOCHS_DECAY_AT_N / n_cells * EPOCHS_CAP), EPOCHS_CAP)
    if pretrained:
        return min(10, max(2, round(epochs / 3)))
    return max(epochs, 1)


@beartype
def kl_weight(epoch: int, n_epochs_kl_warmup: int) -> float:
    """Linear KL warmup by epoch, as scvi-tools' `_compute_kl_weight`.

    Args:
        epoch: Zero-based epoch.
        n_epochs_kl_warmup: Ramp length. Zero disables the warmup.

    Returns:
        The KL weight in `[0, 1]`.
    """
    if n_epochs_kl_warmup > 0 and epoch < n_epochs_kl_warmup:
        return epoch / n_epochs_kl_warmup
    return 1.0
