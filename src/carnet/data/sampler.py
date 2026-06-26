"""Batch samplers for edge- or node-budgeted dynamic batching.

When structures vary widely in size, a fixed number of structures per batch is a
poor proxy for GPU memory; the number of *edges* is a much better one. PyG's
:class:`~torch_geometric.loader.DynamicBatchSampler` provides this, but its
``num_steps`` argument does double duty -- it is both the value returned by
``__len__`` *and* a hard cap that truncates the epoch. That makes it awkward
under PyTorch Lightning, which needs a finite, reasonably accurate ``__len__``
for its progress bar and interval math, but must not silently drop training
structures.

:class:`LengthAwareDynamicBatchSampler` decouples the two: iteration is never
capped (every structure is visited each epoch) while ``__len__`` returns a
one-time estimate of the batch count.
"""

import torch
from torch_geometric.data import Dataset
from torch_geometric.loader import DynamicBatchSampler


def estimate_max_num(
    dataset: Dataset,
    batch_size: int,
    mode: str = "edge",
    num_samples: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """Estimate the node/edge budget corresponding to a given batch size.

    Dynamic batching replaces a fixed number of structures per batch with a cap
    on the total number of nodes or edges. To pick that cap, it helps to know
    how many nodes/edges a familiar fixed batch size typically contains. This
    draws ``batch_size`` random structures (without replacement within a draw),
    sums their node or edge counts, repeats ``num_samples`` times, and reports
    summary statistics. A reasonable ``max_num`` is around the ``mean`` (to
    match the average batch) or the ``max`` (to bound peak memory).

    Args:
        dataset: PyG dataset to sample from.
        batch_size: Number of structures per simulated batch.
        mode: ``"edge"`` or ``"node"`` -- which count to sum. Defaults to
            ``"edge"``.
        num_samples: Number of random draws to average over. Defaults to 20.
        seed: Seed for the random draws, for reproducibility. Defaults to 42.

    Returns:
        A dict with the ``mean``, ``std``, ``min``, and ``max`` total count over
        the draws.

    Raises:
        ValueError: If ``mode`` is not ``"edge"`` or ``"node"``, or if
            ``batch_size`` exceeds the number of structures in the dataset.
    """
    if mode not in ("edge", "node"):
        raise ValueError(f"`mode` should be 'edge' or 'node' (got '{mode}').")

    n = len(dataset)
    if batch_size > n:
        raise ValueError(f"`batch_size` ({batch_size}) exceeds dataset size ({n}).")

    key = "num_edges" if mode == "edge" else "num_nodes"
    sizes = torch.tensor(
        [getattr(dataset[i], key) for i in range(n)], dtype=torch.float
    )

    generator = torch.Generator().manual_seed(seed)
    totals = torch.empty(num_samples)
    for k in range(num_samples):
        idx = torch.randperm(n, generator=generator)[:batch_size]
        totals[k] = sizes[idx].sum()

    return {
        "mean": totals.mean().item(),
        "std": totals.std(unbiased=False).item(),
        "min": totals.min().item(),
        "max": totals.max().item(),
    }


class LengthAwareDynamicBatchSampler(DynamicBatchSampler):
    """Edge-budgeted batch sampler that reports an accurate ``__len__``.

    PyG's :class:`~torch_geometric.loader.DynamicBatchSampler` raises
    ``ValueError`` from ``__len__`` unless ``num_steps`` is given, and
    ``num_steps`` also caps iteration -- so supplying it to satisfy Lightning
    would truncate the epoch and drop data. This subclass instead leaves the
    iteration cap at ``len(dataset)`` (its default, which never truncates since
    every batch consumes at least one structure) and overrides ``__len__`` with
    an estimate of the batch count obtained by simulating the greedy packing
    over per-graph sizes.

    Under ``shuffle=True`` the exact batch count drifts by about ±1 between
    epochs because packing waste depends on ordering. Lightning treats the
    length of a ``batch_sampler`` purely as a progress/interval hint and never
    uses it to gate iteration, so this small drift is harmless.

    Args:
        dataset: PyG dataset to sample from.
        max_num: Target maximum number of nodes/edges per mini-batch.
        mode: ``"node"`` or ``"edge"`` to measure batch size by. Defaults to
            ``"edge"``.
        shuffle: Whether to reshuffle structures every epoch. Defaults to
            ``False``.
        skip_too_big: Whether to skip a structure that exceeds ``max_num`` on
            its own. Defaults to ``False``.
    """

    def __init__(
        self,
        dataset: Dataset,
        max_num: int,
        mode: str = "edge",
        shuffle: bool = False,
        skip_too_big: bool = False,
    ):
        super().__init__(
            dataset,
            max_num,
            mode=mode,
            shuffle=shuffle,
            skip_too_big=skip_too_big,
            num_steps=None,
        )
        self._length = self._estimate_num_batches()

    def __len__(self) -> int:
        return self._length

    def _estimate_num_batches(self) -> int:
        """Estimate the number of mini-batches by simulating the greedy packing.

        Mirrors the packing logic in :meth:`DynamicBatchSampler.__iter__`: a
        batch closes when the next structure would push the running size past
        ``max_num`` (unless the batch is still empty). The estimate uses the
        dataset order; shuffled epochs deviate only marginally.

        Returns:
            Estimated number of mini-batches per epoch (at least 1 if the
            dataset is non-empty).
        """
        sizes = self._element_sizes()

        n_batches = 0
        current = 0
        for size in sizes.tolist():
            if current + size > self.max_num and current > 0:
                n_batches += 1
                current = 0
            current += size
        if current > 0:
            n_batches += 1

        return n_batches

    def _element_sizes(self) -> torch.Tensor:
        """Return the per-structure size (node or edge count) used for packing.

        Returns:
            A 1-D ``torch.Tensor`` with one size per structure in the dataset.
        """
        key = "num_edges" if self.mode == "edge" else "num_nodes"

        return torch.tensor(
            [getattr(self.dataset[i], key) for i in range(len(self.dataset))]
        )
