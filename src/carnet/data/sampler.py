"""Edge- or node-budgeted dynamic batching for variable-size structures.

When structures vary widely in size, a fixed number of structures per batch is a
poor proxy for GPU memory; the number of *edges* (or nodes) is a much better one.
PyG's :class:`~torch_geometric.loader.DynamicBatchSampler` provides this budgeting
but couples two concerns through its ``num_steps`` argument: ``num_steps`` is both
the value returned by ``__len__`` *and* a hard cap on iteration. With
``num_steps=None`` it iterates every structure each epoch (no truncation), but
its ``__len__`` then raises ``ValueError`` -- which PyTorch Lightning does not
handle, because the true batch count of a shuffled set varies each epoch and is
not knowable ahead of time.

:class:`LengthlessDynamicBatchSampler` resolves this by keeping
``num_steps=None`` (full epoch, no data dropped) and making ``__len__`` raise
``NotImplementedError``. Lightning's ``sized_len`` catches that and treats the
loader as length-less, so it sets ``num_training_batches`` and ``val_check_batch``
to infinity. The training loop then runs to genuine ``StopIteration`` (every
structure visited, none dropped) and end-of-epoch validation fires on the real
last batch. This relies on ``Trainer(val_check_interval=1.0)`` (the default); a
non-1.0 float ``val_check_interval`` is rejected by Lightning for length-less
loaders.
"""

import torch
from torch.utils.data import Sampler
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


class LengthlessDynamicBatchSampler(DynamicBatchSampler):
    """Edge/node-budgeted batch sampler that deliberately reports no ``__len__``.

    Iterates every structure each epoch (``num_steps=None``, so no truncation)
    and raises ``NotImplementedError`` from ``__len__``. PyTorch Lightning's
    ``sized_len`` catches that and treats the loader as length-less, which makes
    it run the full epoch to ``StopIteration`` and fire end-of-epoch validation
    on the genuine last batch -- avoiding both the data truncation and the
    skipped-validation failure modes that an inaccurate fixed length causes for a
    shuffled training set.

    The trade-off is that ``len(loader)`` is unavailable (e.g. no progress-bar
    total); a display-only ``estimated_num_batches`` is provided instead. Use only
    with ``Trainer(val_check_interval=1.0)`` (the default).

    Args:
        dataset: PyG dataset to sample from.
        max_num: Target maximum number of nodes/edges per mini-batch.
        mode: ``"node"`` or ``"edge"`` to measure batch size by. Defaults to
            ``"edge"``.
        shuffle: Whether to reshuffle structures every epoch. Defaults to
            ``False``.
        skip_too_big: Whether to skip a structure that exceeds ``max_num`` on
            its own. Defaults to ``False``.
        estimate_seed: Seed for the random permutations used to estimate
            ``estimated_num_batches`` when ``shuffle=True``. Defaults to 0.
        estimate_trials: Number of random permutations averaged for that estimate
            when ``shuffle=True``. Defaults to 5.
    """

    def __init__(
        self,
        dataset: Dataset,
        max_num: int,
        mode: str = "edge",
        shuffle: bool = False,
        skip_too_big: bool = False,
        estimate_seed: int = 0,
        estimate_trials: int = 5,
    ):
        super().__init__(
            dataset,
            max_num,
            mode=mode,
            shuffle=shuffle,
            skip_too_big=skip_too_big,
            num_steps=None,
        )
        self.estimate_seed = estimate_seed
        self.estimate_trials = estimate_trials
        self.estimated_num_batches = self._estimate_num_batches()

    def __len__(self) -> int:
        # Raise NotImplementedError (not the parent's ValueError): Lightning's
        # `sized_len` catches TypeError/NotImplementedError to detect a
        # length-less loader, but lets ValueError propagate and crash.
        raise NotImplementedError(
            "LengthlessDynamicBatchSampler intentionally has no length."
        )

    def _estimate_num_batches(self) -> int:
        """Estimate the per-epoch batch count by simulating the greedy packing.

        Display-only: used to give progress bars a total/ETA (see
        :class:`~carnet.training.progress.DynamicBatchProgressBar`). It is
        deliberately *not* exposed through ``__len__``, so Lightning still treats
        the loader as length-less.

        With ``shuffle=False`` the dataset order is packed once (exact). With
        ``shuffle=True`` the per-epoch count depends on ordering, so this averages
        the packing over ``estimate_trials`` random permutations seeded by
        ``estimate_seed`` -- a better estimate of the typical shuffled epoch than
        packing the (possibly size-sorted) raw order. The result is reproducible
        for a given seed and still only drives the progress bar, so any residual
        drift is harmless.

        Returns:
            Estimated number of mini-batches per epoch (at least 1 if the dataset
            is non-empty).
        """
        key = "num_edges" if self.mode == "edge" else "num_nodes"
        sizes = torch.tensor(
            [getattr(self.dataset[i], key) for i in range(len(self.dataset))]
        )

        if not self.shuffle:
            return max(1, self._pack(sizes.tolist()))

        generator = torch.Generator().manual_seed(self.estimate_seed)
        counts = []
        for _ in range(self.estimate_trials):
            order = torch.randperm(len(sizes), generator=generator)
            counts.append(self._pack(sizes[order].tolist()))

        return max(1, round(sum(counts) / len(counts)))

    def _pack(self, sizes: list[int]) -> int:
        """Count batches from a greedy single pass over ``sizes`` (in order).

        Mirrors :meth:`DynamicBatchSampler.__iter__`: a batch closes when the next
        structure would push the running total past ``max_num``, unless the batch
        is still empty.

        Args:
            sizes: Per-structure node/edge counts in the order to pack.

        Returns:
            Number of mini-batches the greedy packing produces.
        """
        n_batches = 0
        current = 0
        for size in sizes:
            if current + size > self.max_num and current > 0:
                n_batches += 1
                current = 0
            current += size
        if current > 0:
            n_batches += 1

        return n_batches


class ReplaySampler(Sampler[int]):
    """Sample exact primary and replay quotas from a concatenated dataset.

    The concatenated dataset must store all primary examples first and all replay
    examples second. Sampling is without replacement within each source. The selected
    indices are shuffled together, so ordinary mini-batches may mix both sources while
    the full epoch retains the requested source counts.

    Args:
        primary_size: Number of examples in the primary dataset.
        replay_size: Number of examples in the replay dataset.
        primary_samples_per_epoch: Number of primary examples per epoch. ``None`` uses
            every primary example.
        replay_samples_per_epoch: Number of replay examples per epoch. ``None`` uses
            every replay example.
        seed: Base random seed. Successive iterations use successive deterministic
            epochs.

    Raises:
        ValueError: If a source is empty, a quota is negative, or a quota exceeds its
            source size.
    """

    def __init__(
        self,
        primary_size: int,
        replay_size: int,
        primary_samples_per_epoch: int | None = None,
        replay_samples_per_epoch: int | None = None,
        seed: int = 0,
    ):
        self.primary_size = primary_size
        self.replay_size = replay_size
        self.primary_samples_per_epoch = self._resolve_quota(
            "primary_samples_per_epoch", primary_samples_per_epoch, primary_size
        )
        self.replay_samples_per_epoch = self._resolve_quota(
            "replay_samples_per_epoch", replay_samples_per_epoch, replay_size
        )
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        indices = self.indices_for_epoch(self.epoch)
        self.epoch += 1

        return iter(indices)

    def indices_for_epoch(self, epoch: int) -> list[int]:
        """Return the shuffled source-quota sample for a specific epoch.

        Args:
            epoch: Zero-based epoch used together with the base seed.

        Returns:
            Concatenated-dataset indices containing the exact primary and replay
            quotas, shuffled together.
        """
        generator = torch.Generator().manual_seed(self.seed + epoch)
        primary = torch.randperm(self.primary_size, generator=generator)[
            : self.primary_samples_per_epoch
        ]
        replay = torch.randperm(self.replay_size, generator=generator)[
            : self.replay_samples_per_epoch
        ]
        replay += self.primary_size
        indices = torch.cat((primary, replay))
        order = torch.randperm(len(indices), generator=generator)

        return indices[order].tolist()

    def __len__(self) -> int:
        return self.primary_samples_per_epoch + self.replay_samples_per_epoch

    def set_epoch(self, epoch: int) -> None:
        """Set the deterministic epoch used for the next draw."""
        self.epoch = epoch

    @staticmethod
    def _resolve_quota(name: str, quota: int | None, source_size: int) -> int:
        if source_size <= 0:
            raise ValueError(f"The source for `{name}` must contain at least one item.")
        if quota is None:
            return source_size
        if quota < 0 or quota > source_size:
            raise ValueError(
                f"`{name}` should be between 0 and {source_size}; got {quota}."
            )

        return quota


class ReplayDynamicBatchSampler(Sampler[list[int]]):
    """Pack replay-sampled structures under a node or edge budget.

    The wrapped :class:`ReplaySampler` determines the exact source quotas and
    shuffled order for an epoch. This sampler greedily packs those selected indices
    into variable-size mini-batches without changing their order or dropping the
    final partial batch.

    Args:
        dataset: Concatenated primary and replay dataset.
        sampler: Source-quota sampler that selects indices for each epoch.
        max_num: Maximum target number of nodes or edges per mini-batch.
        mode: ``"node"`` or ``"edge"`` to measure batch size by.

    Raises:
        ValueError: If ``max_num`` is not positive or ``mode`` is unsupported.
    """

    def __init__(
        self,
        dataset: Dataset,
        sampler: ReplaySampler,
        max_num: int,
        mode: str = "edge",
    ):
        if max_num <= 0:
            raise ValueError(f"`max_num` should be positive; got {max_num}.")
        if mode not in ("node", "edge"):
            raise ValueError(f"`mode` should be 'node' or 'edge'; got {mode!r}.")

        self.dataset = dataset
        self.sampler = sampler
        self.max_num = max_num
        self.mode = mode
        self.estimated_num_batches = self._count_batches(
            self.sampler.indices_for_epoch(self.sampler.epoch)
        )

    def __iter__(self):
        batch = []
        current_num = 0
        for index in self.sampler:
            num = self._size(index)
            if current_num + num > self.max_num and current_num > 0:
                yield batch
                batch = []
                current_num = 0

            batch.append(index)
            current_num += num

        if batch:
            yield batch

    def __len__(self) -> int:
        raise NotImplementedError(
            "ReplayDynamicBatchSampler intentionally has no length."
        )

    def _size(self, index: int) -> int:
        data = self.dataset[index]

        return data.num_nodes if self.mode == "node" else data.num_edges

    def _count_batches(self, indices: list[int]) -> int:
        count = 0
        current_num = 0
        for index in indices:
            num = self._size(index)
            if current_num + num > self.max_num and current_num > 0:
                count += 1
                current_num = 0
            current_num += num
        if current_num > 0:
            count += 1

        return count
