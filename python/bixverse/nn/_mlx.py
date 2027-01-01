"""scVI on MLX, for Apple Silicon.

The same model as `bixverse.nn._torch`, layer for layer, so a torch
`state_dict` converts with `torch_state_to_mlx` and the two backends can be
checked against each other. This is deliberately not scvi-tools' `mlxSCVI`,
which is a different network (two hidden layers, BatchNorm momentum 0.9, no
ZINB).

References:
    Lopez et al., Nature Methods, 2018.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable, Iterable, Iterator
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from beartype import beartype
from mlx.utils import tree_flatten, tree_map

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

#: Same as the torch backend; MLX's BatchNorm uses the torch momentum convention.
BN_MOMENTUM: float = 0.01
BN_EPS: float = 1e-3
VAR_EPS: float = 1e-4
LIK_EPS: float = 1e-8
EVAL_BATCH_SIZE: int = 1024

#: Lanczos coefficients (Numerical Recipes `gammln`), as in scvi-tools'
#: `_mlxvae._lgamma`. MLX has no `lgamma` of its own.
LANCZOS_COEF: tuple[float, ...] = (
    76.18009172947146,
    -86.50532032941677,
    24.01409824083091,
    -1.231739572450155,
    0.1208650973866179e-2,
    -0.5395239384953e-5,
)
LANCZOS_SERIES0: float = 1.000000000190015
SQRT_2PI: float = 2.5066282746310005

###################
# Likelihoods     #
###################


def lgamma(x: mx.array) -> mx.array:
    """Log-gamma for `x > 0` via the Lanczos approximation, differentiable.

    Args:
        x: Positive input.

    Returns:
        `lgamma(x)`, elementwise.
    """
    tmp = x + 5.5
    tmp = tmp - (x + 0.5) * mx.log(tmp)
    ser = mx.full(x.shape, LANCZOS_SERIES0, dtype=x.dtype)
    y = x
    for c in LANCZOS_COEF:
        y = y + 1.0
        ser = ser + c / y
    return -tmp + mx.log(SQRT_2PI * ser / x)


def log_nb_positive(
    x: mx.array, mu: mx.array, theta: mx.array, lgamma_x1: mx.array
) -> mx.array:
    """NB log-likelihood per entry; see the torch backend.

    Args:
        x: Counts, `(n, g)`.
        mu: Means, `(n, g)`.
        theta: Inverse dispersion, `(g,)`.
        lgamma_x1: `lgamma(x + 1)`.

    Returns:
        Log-likelihoods, `(n, g)`.
    """
    log_theta_mu_eps = mx.log(theta + mu + LIK_EPS)
    return (
        theta * (mx.log(theta + LIK_EPS) - log_theta_mu_eps)
        + x * (mx.log(mu + LIK_EPS) - log_theta_mu_eps)
        + lgamma(x + theta)
        - lgamma(theta)
        - lgamma_x1
    )


def log_zinb_positive(
    x: mx.array, mu: mx.array, theta: mx.array, pi: mx.array, lgamma_x1: mx.array
) -> mx.array:
    """ZINB log-likelihood per entry; see the torch backend.

    Args:
        x: Counts, `(n, g)`.
        mu: Means, `(n, g)`.
        theta: Inverse dispersion, `(g,)`.
        pi: Dropout logits, `(n, g)`.
        lgamma_x1: `lgamma(x + 1)`.

    Returns:
        Log-likelihoods, `(n, g)`.
    """
    softplus_pi = nn.softplus(-pi)
    log_theta_mu_eps = mx.log(theta + mu + LIK_EPS)
    pi_theta_log = -pi + theta * (mx.log(theta + LIK_EPS) - log_theta_mu_eps)
    case_zero = nn.softplus(pi_theta_log) - softplus_pi
    case_non_zero = (
        -softplus_pi
        + pi_theta_log
        + x * (mx.log(mu + LIK_EPS) - log_theta_mu_eps)
        + lgamma(x + theta)
        - lgamma(theta)
        - lgamma_x1
    )
    return mx.where(x < LIK_EPS, case_zero, 0.0) + mx.where(
        x > LIK_EPS, case_non_zero, 0.0
    )


def kl_normal_std(qz_m: mx.array, qz_v: mx.array) -> mx.array:
    """KL(N(m, v) || N(0, 1)) summed over the latent axis; see the torch backend."""
    return (0.5 * (qz_v + mx.square(qz_m) - 1 - mx.log(qz_v))).sum(axis=-1)


def draw_normal(mean: mx.array, var: mx.array) -> mx.array:
    """A reparameterised draw from N(mean, var)."""
    return mean + mx.sqrt(var) * mx.random.normal(mean.shape)


#############
# Modules   #
#############


class _Block(nn.Module):
    """Linear, BatchNorm, ReLU, optional dropout."""

    def __init__(self, d_in: int, d_out: int, dropout: float) -> None:
        """Build one block.

        Args:
            d_in: Input width, including any injected one-hot.
            d_out: Output width.
            dropout: Dropout rate; 0 for none.
        """
        super().__init__()
        self.linear = nn.Linear(d_in, d_out)
        self.bn = nn.BatchNorm(d_out, eps=BN_EPS, momentum=BN_MOMENTUM)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

    def __call__(self, x: mx.array) -> mx.array:
        """Apply the block.

        Args:
            x: Input.

        Returns:
            Activations.
        """
        x = nn.relu(self.bn(self.linear(x)))
        return self.dropout(x) if self.dropout is not None else x


class _FcLayers(nn.Module):
    """Stack of blocks with the one-hot batch injected into each, as the torch one."""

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
        self.layers = [
            _Block(d_in + n_cov, d_out, dropout)
            for d_in, d_out in itertools.pairwise(dims)
        ]

    def __call__(self, x: mx.array, cov: mx.array | None = None) -> mx.array:
        """Run the stack.

        Args:
            x: Input.
            cov: One-hot batch, or `None`.

        Returns:
            Activations.
        """
        for block in self.layers:
            if cov is not None:
                x = mx.concatenate([x, cov], axis=-1)
            x = block(x)
        return x


class _Encoder(nn.Module):
    """Normal posterior of a latent: q(z | x), or q(z2 | z1, y) in scANVI."""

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

    def __call__(
        self, x: mx.array, cov: mx.array | None = None
    ) -> tuple[mx.array, mx.array]:
        """Posterior parameters.

        Args:
            x: Input, `log1p` counts for q(z | x).
            cov: One-hot codes, or `None`.

        Returns:
            `(mean, variance)`.
        """
        q = self.encoder(x, cov)
        return self.mean_encoder(q), mx.exp(self.var_encoder(q)) + VAR_EPS


class _Decoder(nn.Module):
    """p(x | z, batch)."""

    def __init__(self, n_input: int, n_batch: int, params: ScviParams) -> None:
        """Build the decoder.

        Args:
            n_input: Genes.
            n_batch: Batches.
            params: Hyperparameters.
        """
        super().__init__()
        n_cov = n_batch if n_batch > 1 else 0
        self.px_decoder = _FcLayers(
            params.n_latent, params.n_hidden, n_cov, params, 0.0
        )
        self.px_scale_decoder = nn.Linear(params.n_hidden, n_input)
        self.px_dropout_decoder = (
            nn.Linear(params.n_hidden, n_input)
            if params.gene_likelihood == "zinb"
            else None
        )

    def __call__(
        self, z: mx.array, cov: mx.array | None
    ) -> tuple[mx.array, mx.array | None]:
        """Decode.

        Args:
            z: Latent.
            cov: One-hot batch or `None`.

        Returns:
            `(px_scale, px_dropout)`; the second is `None` under `nb`.
        """
        px = self.px_decoder(z, cov)
        dropout = (
            self.px_dropout_decoder(px) if self.px_dropout_decoder is not None else None
        )
        return mx.softmax(self.px_scale_decoder(px), axis=-1), dropout


class Vae(nn.Module):
    """scVI on MLX: the torch `Vae`, ported."""

    def __init__(self, n_input: int, n_batch: int, params: ScviParams) -> None:
        """Build the model.

        Args:
            n_input: Genes.
            n_batch: Batches.
            params: Hyperparameters.
        """
        super().__init__()
        self.n_batch = n_batch
        self.px_r = mx.random.normal((n_input,))
        self.z_encoder = _Encoder(n_input, params)
        self.decoder = _Decoder(n_input, n_batch, params)

    def autoencode(
        self, x: mx.array, batch: mx.array, sample: bool
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """Encode, draw z and decode; see the torch `Vae.autoencode`.

        Args:
            x: Raw counts, `(n, g)`.
            batch: Batch codes, `(n,)`.
            sample: Decode a draw of z rather than the posterior mean.

        Returns:
            `(qz_m, qz_v, z, reconstruction)`, the last one per cell.
        """
        library = mx.log(x.sum(axis=1, keepdims=True))
        qz_m, qz_v = self.z_encoder(mx.log1p(x))
        z = draw_normal(qz_m, qz_v) if sample else qz_m
        cov = (
            (batch[:, None] == mx.arange(self.n_batch)[None, :]).astype(x.dtype)
            if self.n_batch > 1
            else None
        )
        px_scale, px_dropout = self.decoder(z, cov)
        px_rate = mx.exp(library) * px_scale
        theta = mx.exp(self.px_r)
        lgamma_x1 = mx.stop_gradient(lgamma(x + 1))
        if px_dropout is None:
            log_px = log_nb_positive(x, px_rate, theta, lgamma_x1)
        else:
            log_px = log_zinb_positive(x, px_rate, theta, px_dropout, lgamma_x1)
        return qz_m, qz_v, z, -log_px.sum(axis=-1)

    def __call__(
        self, x: mx.array, batch: mx.array, kl_w: float | mx.array, sample: bool = True
    ) -> dict[str, mx.array]:
        """Loss for one minibatch; see the torch `Vae.forward`.

        Args:
            x: Raw counts, `(n, g)`.
            batch: Batch codes, `(n,)`.
            kl_w: KL weight.
            sample: Decode a draw of z rather than the posterior mean.

        Returns:
            `loss`, per-cell `reconstruction` and `kl`, and `qz_m`.
        """
        qz_m, qz_v, _, reconstruction = self.autoencode(x, batch, sample)
        kl = kl_normal_std(qz_m, qz_v)
        return {
            "loss": mx.mean(reconstruction + kl_w * kl),
            "reconstruction": reconstruction,
            "kl": kl,
            "qz_m": qz_m,
        }


################
# Conversion   #
################

#: torch `state_dict` key fragment -> MLX parameter path fragment.
_TORCH_BLOCK = re.compile(r"fc_layers\.Layer (\d+)\.([01])\.")


@beartype
def torch_state_to_mlx(state: dict) -> list[tuple[str, mx.array]]:
    """Convert a torch `Vae` (or matching scvi-tools) `state_dict` for MLX.

    Args:
        state: CPU tensors or arrays keyed as in `bixverse.nn._torch.Vae`.

    Returns:
        `(path, array)` pairs for `mlx.nn.Module.load_weights`.
    """
    out = []
    for key, value in state.items():
        if key.endswith("num_batches_tracked"):
            continue
        new = _TORCH_BLOCK.sub(
            lambda m: f"layers.{m.group(1)}.{'linear' if m.group(2) == '0' else 'bn'}.",
            key,
        )
        new = new.replace("px_scale_decoder.0.", "px_scale_decoder.")
        out.append((new, mx.array(np.asarray(value))))
    return out


#############
# Training  #
#############


@beartype
def _batches(
    data: CellCounts,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int | None = None,
) -> Iterator[tuple[mx.array, mx.array]]:
    """Minibatches as MLX arrays.

    Args:
        data: The cells.
        batch_size: Cells per batch.
        shuffle: Shuffle the order.
        seed: Shuffle seed.

    Yields:
        `(x, batch)`.
    """
    for x, b in iterate_counts(data, batch_size=batch_size, shuffle=shuffle, seed=seed):
        yield mx.array(x), mx.array(b.astype(np.int32))


@beartype
def fit_model(
    model: Vae,
    batches: Callable[[int], Iterable[tuple[mx.array, ...]]],
    history: ScviHistory,
    *,
    params: ScviParams,
    n_epochs: int,
    model_name: str,
    verbose: Verbose,
) -> None:
    """Optimise a model in place, leaving it in eval mode.

    The same Adam loop as the torch backend. MLX's `Adam` has no weight decay, so
    the coupled L2 term torch's `Adam` applies is added to the gradients before the
    update; bias correction is switched on to match torch.

    Args:
        model: The model. Called on each batch and the KL weight.
        batches: The training batches of an epoch, counts first.
        history: Filled with the terms the model returns under its names.
        params: Hyperparameters.
        n_epochs: Epochs to run.
        model_name: Shown on the progress bar.
        verbose: As for `run_epochs`.
    """
    mx.eval(model.parameters())
    optimiser = optim.Adam(
        learning_rate=params.lr, eps=params.eps, bias_correction=True
    )
    wd = params.weight_decay
    names = history.terms()

    def loss_fn(batch: tuple[mx.array, ...], kl_w: mx.array) -> tuple:
        """Scalar loss plus the summed terms, for `value_and_grad`."""
        out = model(*batch, kl_w)
        n = batch[0].shape[0]
        values = [out[name] for name in names]
        return out["loss"], mx.stack([v.sum() if v.ndim else v * n for v in values])

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    optimiser.init(model.trainable_parameters())
    # Everything the step reads and writes, so `mx.compile` threads it through:
    # parameters and BatchNorm statistics, Adam moments, and the RNG behind
    # dropout and the reparameterisation.
    state = [model.state, optimiser.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(batch: tuple[mx.array, ...], kl_w: mx.array) -> mx.array:
        """One compiled Adam step; returns the summed terms."""
        (_, terms), grads = loss_and_grad(batch, kl_w)
        if wd > 0:
            grads = tree_map(
                lambda g, p: g + wd * p, grads, model.trainable_parameters()
            )
        optimiser.update(model, grads)
        return terms

    def run_epoch(epoch: int, kl_w: float) -> tuple[np.ndarray, int]:
        """One pass over the cells."""
        kl_w_arr = mx.array(kl_w)
        totals = mx.zeros(len(names))
        n_seen = 0
        for batch in batches(epoch):
            n = batch[0].shape[0]
            if n < MIN_TRAIN_BATCH:
                continue
            totals = totals + step(batch, kl_w_arr)
            mx.eval(state, totals)
            n_seen += n
        return np.array(totals), n_seen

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
        device: Ignored; MLX runs on the GPU.
        seed: Seeds the initialisation, the sampling and the shuffle.
        verbose: As for `run_epochs`.

    Returns:
        The fitted model in eval mode, its device and the history.
    """
    mx.random.seed(seed)
    model = Vae(len(data.genes), n_batch, params)
    history = ScviHistory()
    fit_model(
        model,
        lambda epoch: _batches(
            data, batch_size=params.batch_size, shuffle=True, seed=seed + epoch
        ),
        history,
        params=params,
        n_epochs=resolve_max_epochs(params, len(data.cells)),
        model_name="scVI",
        verbose=verbose,
    )
    return model, "gpu", history


@beartype
def evaluate(fit: ScviFit, data: CellCounts, *, seed: int) -> dict[str, np.ndarray]:
    """Score cells with the trained model; see the torch `evaluate`.

    Args:
        fit: An MLX `ScviFit`.
        data: The cells.
        seed: Seeds the draw of z.

    Returns:
        Per-cell `reconstruction` and `kl`.
    """
    mx.random.seed(seed)
    recon, kl = [], []
    for x, b in _batches(data, batch_size=EVAL_BATCH_SIZE, shuffle=False):
        out = fit.model(x, b, 1.0)
        mx.eval(out["reconstruction"], out["kl"])
        recon.append(np.array(out["reconstruction"]))
        kl.append(np.array(out["kl"]))
    return {"reconstruction": np.concatenate(recon), "kl": np.concatenate(kl)}


@beartype
def embed(fit: ScviFit, data: CellCounts) -> np.ndarray:
    """Posterior means of z, in cell order. Runs the encoder only.

    Args:
        fit: An MLX `ScviFit`.
        data: The cells.

    Returns:
        `(n, n_latent)`.
    """
    return np.concatenate(
        [
            np.array(fit.model.z_encoder(mx.log1p(x))[0])
            for x, _ in _batches(data, batch_size=EVAL_BATCH_SIZE, shuffle=False)
        ]
    )


###############
# Persistence #
###############

#: MLX parameter path fragment -> torch `state_dict` key fragment.
_MLX_BLOCK = re.compile(r"\.layers\.(\d+)\.(linear|bn)\.")


@beartype
def to_state(model: Vae) -> dict[str, np.ndarray]:
    """The weights under the torch names, undoing `torch_state_to_mlx`.

    Args:
        model: The model.

    Returns:
        One array per weight and BatchNorm statistic.
    """
    out = {}
    for path, value in tree_flatten(model.parameters()):
        key = _MLX_BLOCK.sub(
            lambda m: f".fc_layers.Layer {m[1]}.{0 if m[2] == 'linear' else 1}.", path
        )
        key = key.replace("px_scale_decoder.", "px_scale_decoder.0.")
        out[key] = np.array(value)
    return out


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
        device: Ignored; MLX runs on the GPU.

    Returns:
        The model in eval mode, and its device.
    """
    model = Vae(n_input, n_batch, params)
    model.load_weights(torch_state_to_mlx(state), strict=True)
    mx.eval(model.parameters())
    model.eval()
    return model, "gpu"


@beartype
def n_parameters(model: Vae) -> int:
    """Trainable parameter count, for checking a conversion is complete.

    Args:
        model: An MLX `Vae`.

    Returns:
        Number of scalars across trainable parameters.
    """
    leaves = tree_flatten(model.trainable_parameters())
    return sum(v.size for _, v in leaves if isinstance(v, mx.array))
