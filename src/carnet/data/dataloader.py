"""Batch atomic graphs for interatomic potentials and physical properties."""

from torch.utils.data import DataLoader
from torch_geometric.data import Batch

from carnet.data.sampler import LengthlessDynamicBatchSampler, ReplayDynamicBatchSampler


def collate_graphs(graphs):
    """Batch atomic graphs and assemble their optional reciprocal-edge maps."""
    batch = Batch.from_data_list(graphs)
    if "reciprocal_index" in batch:
        from natto.ops import WeightRows

        from carnet.module.reciprocal import ReciprocalEdges

        representatives, reverse = batch.pop("reciprocal_index").unbind()
        rows = batch.pop("radial_row")
        batch.reciprocal = ReciprocalEdges(
            representatives, WeightRows(rows, representatives.numel()), reverse
        )

    return batch


def build_dataloader(
    dataset,
    batch_size: int,
    batch_size_mode: str = "graph",
    shuffle: bool = False,
    drop_last: bool = False,
    sampler=None,
):
    """Build a graph-, edge-, or node-budgeted PyG DataLoader.

    Args:
        dataset: PyG dataset of graph structures.
        batch_size: Number of graphs, edges, or nodes per batch depending on
            ``batch_size_mode``.
        batch_size_mode: ``"graph"`` for fixed-size graph batches, ``"edge"`` for
            edge-budgeted dynamic batches, or ``"node"`` for node-budgeted dynamic
            batches. Defaults to ``"graph"``.
        shuffle: Whether to shuffle structures before batching.
        drop_last: Whether to drop the last incomplete fixed-size batch. Ignored for
            dynamic batching, which never drops structures.
        sampler: Optional replay sampler. Fixed-size graph batching consumes its
            indices directly; dynamic batching packs them under the requested budget.

    Returns:
        A PyG DataLoader that yields fixed-size or dynamic graph batches. The
        dynamic modes use a length-less batch sampler (see
        :class:`~carnet.data.sampler.LengthlessDynamicBatchSampler`); under
        Lightning they require ``Trainer(val_check_interval=1.0)`` (the default).

    Raises:
        ValueError: If ``batch_size_mode`` is unsupported or incompatible with the
            requested sampler.
    """

    if batch_size_mode == "graph":
        if sampler is not None and shuffle:
            raise ValueError("A sampler cannot be combined with `shuffle=True`.")

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
            collate_fn=collate_graphs,
            sampler=sampler,
        )
    elif batch_size_mode in ("edge", "node"):
        if sampler is None:
            batch_sampler = LengthlessDynamicBatchSampler(
                dataset, max_num=batch_size, mode=batch_size_mode, shuffle=shuffle
            )
        else:
            if shuffle:
                raise ValueError("A sampler cannot be combined with `shuffle=True`.")
            batch_sampler = ReplayDynamicBatchSampler(
                dataset, sampler=sampler, max_num=batch_size, mode=batch_size_mode
            )

        return DataLoader(
            dataset, batch_sampler=batch_sampler, collate_fn=collate_graphs
        )
    else:
        raise ValueError(
            "`batch_size_mode` should be 'graph', 'edge', or 'node' "
            f"(got '{batch_size_mode}')."
        )
