"""scVI on torch.

Layer layout and parameter names follow scvi-tools' `VAE` (module
`scvi.module._vae`) for the configuration kept here, so a scvi-tools
`state_dict` restricted to these keys loads one to one. The parameters
scvi-tools allocates but never uses in this configuration (the library-size
encoder, the gene-cell dispersion head, and the dropout head under `nb`) are
not created.

References:
    Lopez et al., Nature Methods, 2018.
"""

from __future__ import annotations

import collections
import itertools
from collections.abc import Callable, Iterable, Iterator

import numpy as np
import torch
from beartype import beartype
from torch import nn
from torch.nn import functional as F  # noqa: N812 - torch convention

from .._validate import Verbose
from ._data import CellCounts, iterate_counts
from ._params import (
    MIN_TRAIN_BATCH,
    ScviFit,
    ScviHistory,
    ScviParams,
    resolve_max_epochs,
)
from ._train import run_epochs

###########
# Globals #
###########

#: BatchNorm settings scvi-tools inherited from the original TensorFlow code.
BN_MOMENTUM: float = 0.01
BN_EPS: float = 1e-3

#: Floor on the encoder variance.
VAR_EPS: float = 1e-4

#: Stability constant inside the NB and ZINB log-likelihoods.
LIK_EPS: float = 1e-8

#: Cells per batch when only running the model forward.
EVAL_BATCH_SIZE: int = 1024

###################
# Likelihoods     #
###################


@beartype
def log_nb_positive(
    x: torch.Tensor,
    mu: torch.Tensor,
    theta: torch.Tensor,
    lgamma_x1: torch.Tensor,
    eps: float = LIK_EPS,
) -> torch.Tensor:
    """NB log-likelihood per entry, as scvi-tools' `log_nb_positive`.

    Args:
        x: Counts, `(n, g)`.
        mu: Means, `(n, g)`.
        theta: Inverse dispersion, `(g,)`.
        lgamma_x1: `lgamma(x + 1)`, which has no gradient and is computed once.
        eps: Stability constant.

    Returns:
        Log-likelihoods, `(n, g)`.
    """
    log_theta_mu_eps = torch.log(theta + mu + eps)
    return (
        theta * (torch.log(theta + eps) - log_theta_mu_eps)
        + x * (torch.log(mu + eps) - log_theta_mu_eps)
        + torch.lgamma(x + theta)
        - torch.lgamma(theta)
        - lgamma_x1
    )


@beartype
def log_zinb_positive(
    x: torch.Tensor,
    mu: torch.Tensor,
    theta: torch.Tensor,
    pi: torch.Tensor,
    lgamma_x1: torch.Tensor,
    eps: float = LIK_EPS,
) -> torch.Tensor:
    """ZINB log-likelihood per entry, as scvi-tools' `log_zinb_positive`.

    Args:
        x: Counts, `(n, g)`.
        mu: Means, `(n, g)`.
        theta: Inverse dispersion, `(g,)`.
        pi: Dropout logits, `(n, g)`.
        lgamma_x1: `lgamma(x + 1)`.
        eps: Stability constant.

    Returns:
        Log-likelihoods, `(n, g)`.
    """
    softplus_pi = F.softplus(-pi)
    log_theta_mu_eps = torch.log(theta + mu + eps)
    pi_theta_log = -pi + theta * (torch.log(theta + eps) - log_theta_mu_eps)
    case_zero = F.softplus(pi_theta_log) - softplus_pi
    case_non_zero = (
        -softplus_pi
        + pi_theta_log
        + x * (torch.log(mu + eps) - log_theta_mu_eps)
        + torch.lgamma(x + theta)
        - torch.lgamma(theta)
        - lgamma_x1
    )
    return (x < eps).float() * case_zero + (x > eps).float() * case_non_zero


@beartype
def kl_normal_std(qz_m: torch.Tensor, qz_v: torch.Tensor) -> torch.Tensor:
    """KL(N(m, v) || N(0, 1)) summed over the latent axis.

    Written the way `torch.distributions.kl_divergence` evaluates it for two
    `Normal`s with the scale as `sqrt(v)`, so the two agree to rounding.

    Args:
        qz_m: Posterior means, `(n, k)`.
        qz_v: Posterior variances, `(n, k)`.

    Returns:
        KL per cell, `(n,)`.
    """
    var_ratio = qz_v.sqrt().pow(2)
    return (0.5 * (var_ratio + qz_m.pow(2) - 1 - var_ratio.log())).sum(-1)


@beartype
def draw_normal(mean: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
    """A reparameterised draw from N(mean, var)."""
    return mean + var.sqrt() * torch.randn_like(mean)


#############
# Modules   #
#############


class _FcLayers(nn.Module):
    """Linear, BatchNorm, ReLU, optional dropout, with one-hot batch injected.

    Mirrors `scvi.nn.FCLayers` with `inject_covariates=True`: the one-hot batch
    is concatenated onto the input of every linear layer. A single batch
    injects nothing, as scvi-tools ignores a one-category covariate.
    """

    def __init__(
        self, n_in: int, n_out: int, n_cov: int, params: ScviParams, dropout: float
    ) -> None:
        """Build the stack.

        Args:
            n_in: Input width.
            n_out: Output width.
            n_cov: One-hot width injected per layer, 0 for none.
            params: Hyperparameters.
            dropout: Dropout rate after each block.
        """
        super().__init__()
        self.n_cov = n_cov
        dims = [n_in] + [params.n_hidden] * (params.n_layers - 1) + [n_out]
        blocks = []
        for i, (d_in, d_out) in enumerate(itertools.pairwise(dims)):
            parts: list[nn.Module] = [
                nn.Linear(d_in + n_cov, d_out),
                nn.BatchNorm1d(d_out, momentum=BN_MOMENTUM, eps=BN_EPS),
                nn.ReLU(),
            ]
            if dropout > 0:
                parts.append(nn.Dropout(p=dropout))
            blocks.append((f"Layer {i}", nn.Sequential(*parts)))
        self.fc_layers = nn.Sequential(collections.OrderedDict(blocks))

    def forward(self, x: torch.Tensor, cov: torch.Tensor | None = None) -> torch.Tensor:
        """Run the stack.

        Args:
            x: Input, `(n, n_in)`.
            cov: One-hot codes, `(n, n_cov)`, or `None` when `n_cov == 0`.

        Returns:
            Activations, `(n, n_out)`.
        """
        for block in self.fc_layers:
            if cov is not None:
                x = torch.cat((x, cov), dim=-1)
            x = block(x)
        return x


class _Encoder(nn.Module):
    """Normal posterior of a latent: q(z | x), or q(z2 | z1, y) in scANVI.

    q(z | x) is blind to batch, as scvi-tools' default `encode_covariates=False`.
    """

    def __init__(self, n_input: int, params: ScviParams, n_cov: int = 0) -> None:
        """Build the encoder.

        Args:
            n_input: Input width, the genes for q(z | x).
            params: Hyperparameters.
            n_cov: One-hot width injected per layer, 0 for none.
        """
        super().__init__()
        self.encoder = _FcLayers(
            n_input, params.n_hidden, n_cov, params, params.dropout_rate
        )
        self.mean_encoder = nn.Linear(params.n_hidden, params.n_latent)
        self.var_encoder = nn.Linear(params.n_hidden, params.n_latent)

    def forward(
        self, x: torch.Tensor, cov: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Posterior parameters.

        Args:
            x: Input, `(n, n_input)`: `log1p` counts for q(z | x).
            cov: One-hot codes, or `None` when `n_cov == 0`.

        Returns:
            `(mean, variance)`, each `(n, n_latent)`.
        """
        q = self.encoder(x, cov)
        return self.mean_encoder(q), torch.exp(self.var_encoder(q)) + VAR_EPS


class _Decoder(nn.Module):
    """p(x | z, batch): softmax scale per gene, plus ZINB dropout logits."""

    def __init__(self, n_input: int, n_batch: int, params: ScviParams) -> None:
        """Build the decoder.

        Args:
            n_input: Genes.
            n_batch: Batches; one-hot injected when more than one.
            params: Hyperparameters.
        """
        super().__init__()
        n_cov = n_batch if n_batch > 1 else 0
        self.px_decoder = _FcLayers(
            params.n_latent, params.n_hidden, n_cov, params, 0.0
        )
        self.px_scale_decoder = nn.Sequential(
            nn.Linear(params.n_hidden, n_input), nn.Softmax(dim=-1)
        )
        if params.gene_likelihood == "zinb":
            self.px_dropout_decoder = nn.Linear(params.n_hidden, n_input)

    def forward(
        self, z: torch.Tensor, cov: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Decode.

        Args:
            z: Latent, `(n, n_latent)`.
            cov: One-hot batch or `None`.

        Returns:
            `(px_scale, px_dropout)`; the second is `None` under `nb`.
        """
        px = self.px_decoder(z, cov)
        dropout = (
            self.px_dropout_decoder(px) if hasattr(self, "px_dropout_decoder") else None
        )
        return self.px_scale_decoder(px), dropout


class Vae(nn.Module):
    """scVI: NB or ZINB VAE with observed library size and gene-wise dispersion."""

    def __init__(self, n_input: int, n_batch: int, params: ScviParams) -> None:
        """Build the model.

        Args:
            n_input: Genes.
            n_batch: Batches.
            params: Hyperparameters.
        """
        super().__init__()
        self.n_batch = n_batch
        self.gene_likelihood = params.gene_likelihood
        self.px_r = nn.Parameter(torch.randn(n_input))
        self.z_encoder = _Encoder(n_input, params)
        self.decoder = _Decoder(n_input, n_batch, params)

    def _one_hot(self, batch: torch.Tensor) -> torch.Tensor | None:
        """One-hot batch codes, or `None` for a single batch.

        Args:
            batch: `int64` codes, `(n,)`.

        Returns:
            `(n, n_batch)` float one-hot, or `None`.
        """
        if self.n_batch <= 1:
            return None
        return F.one_hot(batch, self.n_batch).float()

    def autoencode(
        self, x: torch.Tensor, batch: torch.Tensor, sample: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode, draw z and decode.

        Args:
            x: Raw counts, `(n, g)`.
            batch: Batch codes, `(n,)`.
            sample: Decode a draw of z rather than the posterior mean.

        Returns:
            `(qz_m, qz_v, z, reconstruction)`, the last one per cell.
        """
        library = torch.log(x.sum(1, keepdim=True))
        qz_m, qz_v = self.z_encoder(torch.log1p(x))
        z = draw_normal(qz_m, qz_v) if sample else qz_m
        px_scale, px_dropout = self.decoder(z, self._one_hot(batch))
        px_rate = torch.exp(library) * px_scale
        theta = torch.exp(self.px_r)
        lgamma_x1 = torch.lgamma(x + 1)
        if px_dropout is None:
            log_px = log_nb_positive(x, px_rate, theta, lgamma_x1)
        else:
            log_px = log_zinb_positive(x, px_rate, theta, px_dropout, lgamma_x1)
        return qz_m, qz_v, z, -log_px.sum(-1)

    def forward(
        self, x: torch.Tensor, batch: torch.Tensor, kl_w: float, sample: bool = True
    ) -> dict[str, torch.Tensor]:
        """Loss for one minibatch, as scvi-tools' `VAE.loss`.

        Args:
            x: Raw counts, `(n, g)`.
            batch: Batch codes, `(n,)`.
            kl_w: KL weight.
            sample: Decode a reparameterised draw of z, as scvi-tools always
                does. `False` decodes the posterior mean, for exact comparisons.

        Returns:
            `loss` (scalar, the mean over cells of reconstruction plus weighted
            KL), and per-cell `reconstruction`, `kl` and the posterior mean `qz_m`.
        """
        qz_m, qz_v, _, reconstruction = self.autoencode(x, batch, sample)
        kl = kl_normal_std(qz_m, qz_v)
        return {
            "loss": torch.mean(reconstruction + kl_w * kl),
            "reconstruction": reconstruction,
            "kl": kl,
            "qz_m": qz_m,
        }


#############
# Training  #
#############


@beartype
def resolve_device(device: str) -> torch.device:
    """Pick the torch device.

    Args:
        device: `"auto"` (cuda, then mps, then cpu) or any torch device string.

    Returns:
        The device.
    """
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@beartype
def _batches(
    data: CellCounts,
    device: torch.device,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Minibatches moved onto the device.

    Args:
        data: The cells.
        device: Target device.
        batch_size: Cells per batch.
        shuffle: Shuffle the order.
        seed: Shuffle seed.

    Yields:
        `(x, batch)`.
    """
    for x, b in iterate_counts(data, batch_size=batch_size, shuffle=shuffle, seed=seed):
        yield (
            torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(b).to(device, non_blocking=True),
        )


@beartype
def fit_model(
    model: Vae,
    batches: Callable[[int], Iterable[tuple[torch.Tensor, ...]]],
    history: ScviHistory,
    *,
    params: ScviParams,
    n_epochs: int,
    model_name: str,
    verbose: Verbose,
) -> None:
    """Optimise a model in place with a plain Adam loop, leaving it in eval mode.

    Args:
        model: The model, on its device. Called on each batch and the KL weight.
        batches: The training batches of an epoch, counts first.
        history: Filled with the terms the model returns under its names.
        params: Hyperparameters.
        n_epochs: Epochs to run.
        model_name: Shown on the progress bar.
        verbose: As for `run_epochs`.
    """
    optimiser = torch.optim.Adam(
        model.parameters(),
        lr=params.lr,
        eps=params.eps,
        weight_decay=params.weight_decay,
    )
    terms = history.terms()

    def run_epoch(epoch: int, kl_w: float) -> tuple[torch.Tensor, int]:
        """One pass over the cells."""
        totals = torch.zeros(len(terms), device=model.px_r.device)
        n_seen = 0
        for batch in batches(epoch):
            n = batch[0].shape[0]
            if n < MIN_TRAIN_BATCH:
                continue
            out = model(*batch, kl_w)
            optimiser.zero_grad(set_to_none=True)
            out["loss"].backward()
            optimiser.step()
            # Accumulate on device: a `.item()` per step would sync every batch.
            values = [out[name].detach() for name in terms]
            totals += torch.stack([v.sum() if v.ndim else v * n for v in values])
            n_seen += n
        return totals, n_seen

    model.train()
    run_epochs(
        run_epoch,
        history,
        n_epochs=n_epochs,
        n_epochs_kl_warmup=params.n_epochs_kl_warmup,
        model_name=model_name,
        verbose=verbose,
    )
    model.eval()


@beartype
def train(
    data: CellCounts,
    n_batch: int,
    *,
    params: ScviParams,
    device: str,
    seed: int,
    verbose: Verbose,
) -> tuple[Vae, str, ScviHistory]:
    """Fit scVI.

    Args:
        data: The cells to train on.
        n_batch: Batches.
        params: Hyperparameters.
        device: Device string, see `resolve_device`.
        seed: Seeds the initialisation, the sampling and the shuffle.
        verbose: As for `run_epochs`.

    Returns:
        The fitted model in eval mode, its device and the history.
    """
    dev = resolve_device(device)
    torch.manual_seed(seed)
    model = Vae(len(data.genes), n_batch, params).to(dev)
    history = ScviHistory()
    fit_model(
        model,
        lambda epoch: _batches(
            data, dev, batch_size=params.batch_size, shuffle=True, seed=seed + epoch
        ),
        history,
        params=params,
        n_epochs=resolve_max_epochs(params, len(data.cells)),
        model_name="scVI",
        verbose=verbose,
    )
    return model, str(dev), history


@beartype
def evaluate(fit: ScviFit, data: CellCounts, *, seed: int) -> dict[str, np.ndarray]:
    """Score cells with the trained model, in cell order.

    Args:
        fit: A torch `ScviFit`.
        data: The cells.
        seed: Seeds the draw of z.

    Returns:
        Per-cell `reconstruction` (on one draw of z, as scvi-tools' `get_elbo`)
        and `kl`, at KL weight 1.
    """
    torch.manual_seed(seed)
    recon, kl = [], []
    with torch.inference_mode():
        for x, b in _batches(
            data, torch.device(fit.device), batch_size=EVAL_BATCH_SIZE, shuffle=False
        ):
            out = fit.model(x, b, 1.0)
            recon.append(out["reconstruction"].cpu().numpy())
            kl.append(out["kl"].cpu().numpy())
    return {"reconstruction": np.concatenate(recon), "kl": np.concatenate(kl)}


@beartype
def embed(fit: ScviFit, data: CellCounts) -> np.ndarray:
    """Posterior means of z, in cell order. Runs the encoder only.

    Args:
        fit: A torch `ScviFit`.
        data: The cells.

    Returns:
        `(n, n_latent)`.
    """
    latent = []
    with torch.inference_mode():
        for x, _ in _batches(
            data, torch.device(fit.device), batch_size=EVAL_BATCH_SIZE, shuffle=False
        ):
            latent.append(fit.model.z_encoder(torch.log1p(x))[0].cpu().numpy())
    return np.concatenate(latent)


###############
# Persistence #
###############


@beartype
def to_state(model: Vae) -> dict[str, np.ndarray]:
    """The weights under this module's `state_dict` names.

    Args:
        model: The model.

    Returns:
        One array per weight and BatchNorm statistic.
    """
    return {
        k: v.cpu().numpy()
        for k, v in model.state_dict().items()
        if not k.endswith("num_batches_tracked")
    }


@beartype
def load_weights(model: Vae, state: dict[str, np.ndarray]) -> None:
    """Copy `to_state` output into a model of the same layout.

    Args:
        model: The model, changed in place.
        state: The weights.
    """
    # momentum is fixed, so BatchNorm never reads the batch counter left out
    counters = {
        k: v for k, v in model.state_dict().items() if k.endswith("num_batches_tracked")
    }
    weights = {k: torch.from_numpy(v.copy()) for k, v in state.items()}
    model.load_state_dict(weights | counters, strict=True)


@beartype
def from_state(
    state: dict[str, np.ndarray],
    n_input: int,
    n_batch: int,
    params: ScviParams,
    device: str,
) -> tuple[Vae, str]:
    """Rebuild a model from `to_state` output of any backend.

    Args:
        state: The weights.
        n_input: Genes.
        n_batch: Batches.
        params: Hyperparameters.
        device: Device string, see `resolve_device`.

    Returns:
        The model in eval mode, and its device.
    """
    dev = resolve_device(device)
    model = Vae(n_input, n_batch, params)
    load_weights(model, state)
    return model.to(dev).eval(), str(dev)
