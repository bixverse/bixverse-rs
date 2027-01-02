"""The epoch loop every model and backend shares."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from beartype import beartype
from tqdm.auto import tqdm

from .._validate import Verbose
from ._params import ScviHistory, kl_weight

logger = logging.getLogger(__name__)


@beartype
def run_epochs(
    run_epoch: Callable[[int, float], tuple[Any, int]],
    history: ScviHistory,
    *,
    n_epochs: int,
    n_epochs_kl_warmup: int,
    model_name: str,
    verbose: Verbose,
) -> None:
    """Run the epochs and record the mean of each loss term.

    Args:
        run_epoch: Takes the epoch and its KL weight. Returns the sum over cells of
            each of `history.terms()`, as an array or tensor, and the cells seen.
        history: Appended to in place.
        n_epochs: Epochs to run.
        n_epochs_kl_warmup: Epochs over which the KL weight ramps up.
        model_name: Shown on the progress bar.
        verbose: `0` (`False`) silent, `1` (`True`) a progress bar over the epochs,
            `2` also logs the loss per epoch.
    """
    bar = tqdm(range(n_epochs), desc=f"Training {model_name}", disable=not verbose)
    for epoch in bar:
        kl_w = kl_weight(epoch, n_epochs_kl_warmup)
        totals, n_seen = run_epoch(epoch, kl_w)
        means = (totals / max(n_seen, 1)).tolist()
        for name, value in zip(history.terms(), means, strict=True):
            getattr(history, name).append(value)
        history.kl_weight.append(kl_w)
        bar.set_postfix_str(f"loss={history.loss[-1]:.2f}")
        if verbose > 1:
            logger.info("epoch %d/%d: loss %.2f", epoch + 1, n_epochs, history.loss[-1])
