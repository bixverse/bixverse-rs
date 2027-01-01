"""Backend-agnostic minibatches for the models: dense raw counts plus batch codes."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from beartype import beartype

from bixverse._core.repr import compact_repr

from .. import _bixverse
from ..loader import CellLoader
from ._params import MIN_TRAIN_BATCH

logger = logging.getLogger(__name__)

###########
# Globals #
###########

#: Neighbouring cells shuffled as one block when training reads the store.
SHUFFLE_BLOCK: int = 64
#: Metadata key in an HVG file naming the cells and genes it holds.
SELECTION_KEY: str = "scvi_selection"
#: Cells compared with the store before an HVG file is used again.
CHECK_CELLS: int = 256


@dataclass(frozen=True, repr=False)
class CellCounts:
    """The cells a model reads, and where their counts come from.

    Attributes:
        reader: The store.
        cells: Store cell indices.
        genes: Store gene indices, in column order.
        codes: Batch (or label) code per store cell, over the whole store.
        cache: The counts in memory, or `None` to read the store.
        block_shuffle: Shuffle a store read in blocks of neighbouring cells.
    """

    reader: _bixverse.CellReader
    cells: np.ndarray
    genes: np.ndarray
    codes: np.ndarray
    cache: _bixverse.CountCache | None = None
    block_shuffle: bool = True

    def __repr__(self) -> str:
        return compact_repr(
            "CellCounts",
            n_cells=len(self.cells),
            n_genes=len(self.genes),
            in_memory=self.cache is not None,
        )


@beartype
def _refuse_empty(cells: np.ndarray) -> None:
    """Stop on cells without counts: their library size would be `log(0)`.

    Args:
        cells: Store indices of the empty cells.

    Raises:
        ValueError: If there are any.
    """
    if cells.size:
        raise ValueError(
            f"cell {int(cells[0])} has no counts over the selected genes "
            f"({cells.size} such cell(s) found). Filter them out with "
            "sc.set_cells_to_keep."
        )


@beartype
def cell_counts(
    reader: _bixverse.CellReader,
    cells: np.ndarray,
    genes: np.ndarray,
    codes: np.ndarray | None = None,
    *,
    memory_gb: float = 0.0,
) -> CellCounts:
    """Set up the counts of some cells, in memory when they fit.

    Args:
        reader: The store.
        cells: Store cell indices.
        genes: Store gene indices, in column order.
        codes: Batch code per entry of `cells`. `None` is one batch.
        memory_gb: Memory the counts may take. 0 reads the store.

    Returns:
        The record `iterate_counts` takes.

    Raises:
        ValueError: If the counts are in memory and a cell has none.
    """
    lookup = np.zeros(reader.total_cells, dtype=np.int64)
    if codes is not None:
        lookup[cells] = codes
    cache = None
    if memory_gb > 0:
        cache = _bixverse.CountCache.build(reader, cells, genes, int(memory_gb * 1e9))
        if cache is None:
            logger.info(
                "The counts do not fit in %.1f GB: reading the store in shuffled "
                "blocks of %d cells",
                memory_gb,
                SHUFFLE_BLOCK,
            )
        else:
            _refuse_empty(cache.empty_cells)
            logger.info("Holding the counts in memory: %.2f GB", cache.n_bytes / 1e9)
    return CellCounts(reader, cells, genes, lookup, cache)


@beartype
def open_hvg_file(
    reader: _bixverse.CellReader, cells: np.ndarray, genes: np.ndarray, path: Path
) -> _bixverse.CellReader:
    """Open a file with the counts of some genes only, writing it if missing.

    Args:
        reader: The store.
        cells: Store cell indices, one per row of the file.
        genes: Store gene indices, one per column of the file.
        path: The file.

    Returns:
        A reader over the file.

    Raises:
        ValueError: If a cell has no counts over the genes, or the file holds
            other cells, genes or counts.
    """
    cells, genes = (np.ascontiguousarray(x, dtype=np.uint32) for x in (cells, genes))
    dims = f"{reader.total_cells},{reader.total_genes},{len(cells)};".encode()
    selection = hashlib.sha256(dims + cells.tobytes() + genes.tobytes()).hexdigest()
    if not path.exists():
        partial = path.with_name(path.name + ".partial")
        try:
            _refuse_empty(
                _bixverse.write_count_file(
                    reader, cells, genes, partial, [(SELECTION_KEY, selection)]
                )
            )
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
        logger.info("Wrote %s: %.2f GB", path, path.stat().st_size / 1e9)
        return _bixverse.CellReader(str(path))

    out = _bixverse.CellReader(str(path))
    same = _bixverse.store_metadata(path).get(SELECTION_KEY) == selection
    if same:
        rows = np.linspace(0, len(cells) - 1, CHECK_CELLS, dtype=np.uint32)
        rows = np.unique(rows)
        stored = reader.read_csr(cells[rows], "raw", genes)
        same = all(map(np.array_equal, out.read_csr(rows, "raw"), stored))
    if not same:
        raise ValueError(
            f"{path} was written for other cells, genes or counts. Delete it or "
            "pass another hvg_file."
        )
    logger.info("Reading the counts from %s", path)
    return out


@beartype
def iterate_counts(
    data: CellCounts, *, batch_size: int, shuffle: bool, seed: int | None = None
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """One pass over the cells as dense raw-count minibatches.

    The Rust feeder subsets the genes and densifies, so each batch arrives as
    a `(n, n_genes)` float32 array ready for a zero-copy tensor wrap. Shuffled
    counts come in a fully random order, or in random blocks where
    `data.block_shuffle` holds and they are not in memory.

    Args:
        data: The cells.
        batch_size: Cells per minibatch.
        shuffle: Shuffle the cell order.
        seed: Shuffle seed.

    Yields:
        `(x, batch_codes)`: counts and the `int64` batch code of each row.

    Raises:
        ValueError: If a cell has no counts over the genes.
    """
    blocks = shuffle and data.cache is None and data.block_shuffle
    loader = CellLoader(
        data.reader,
        # a block is only local on disk if its cells are neighbours there
        np.sort(data.cells) if blocks else data.cells,
        batch_size=batch_size,
        shuffle=shuffle,
        seed=seed,
        layer="raw",
        sparse=False,
        genes=data.genes,
        shuffle_block=SHUFFLE_BLOCK if blocks else None,
        cache=data.cache,
    )
    for batch in loader:
        x = batch.values()
        if data.cache is None:
            _refuse_empty(batch.cell_ids[~x.any(axis=1)])
        yield x, data.codes[batch.cell_ids]


@beartype
def iterate_labelled(
    data: CellCounts, *, batch_size: int, n_samples_per_label: int | None, seed: int
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Endless shuffled minibatches of labelled cells, for one epoch of training.

    Starts over in a new order whenever the cells run out.

    Args:
        data: The labelled cells, with label codes.
        batch_size: Cells per minibatch.
        n_samples_per_label: Cells drawn per label. `None` uses all.
        seed: Seeds the draw and the shuffles.

    Yields:
        `(x, label_codes)`, as `iterate_counts`.

    Raises:
        ValueError: If there are too few cells for a training batch.
    """
    rng = np.random.default_rng(seed)
    cells = data.cells
    if n_samples_per_label is not None:
        cells = rng.permutation(cells)
        codes = data.codes[cells]
        order = np.argsort(codes, kind="stable")
        sizes = np.bincount(codes)
        rank = np.arange(len(codes)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
        cells = cells[order[rank < n_samples_per_label]]
    if min(len(cells), batch_size) < MIN_TRAIN_BATCH:
        raise ValueError(
            f"scANVI needs batches of at least {MIN_TRAIN_BATCH} labelled cells."
        )
    data = replace(data, cells=cells)
    while True:
        pass_seed = int(rng.integers(2**32))
        for x, y in iterate_counts(
            data, batch_size=batch_size, shuffle=True, seed=pass_seed
        ):
            if len(x) >= MIN_TRAIN_BATCH:
                yield x, y
