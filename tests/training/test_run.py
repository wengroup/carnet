import pytest
import torch
from lightning.fabric.utilities.data import sized_len
from torch_geometric.data import Data

from carnet.training.run import build_dataloader


def _dataset():
    first = Data(
        x=torch.ones(2, 1),
        edge_index=torch.tensor([[0, 1], [1, 0]]),
    )
    second = Data(
        x=torch.ones(3, 1),
        edge_index=torch.tensor([[0, 1, 2, 0], [1, 2, 0, 2]]),
    )

    return [first, second]


def test_build_dataloader_graph_mode_uses_fixed_graph_batches():
    loader = build_dataloader(_dataset(), batch_size=2, batch_size_mode="graph")

    batch = next(iter(loader))

    assert batch.num_graphs == 2


@pytest.mark.parametrize("batch_size_mode", ["edge", "node"])
def test_build_dataloader_dynamic_modes_visit_all_structures(batch_size_mode):
    # The whole point of the length-less sampler: every structure is visited each
    # epoch (no truncation), so end-of-epoch validation stays reliable.
    dataset = _dataset()
    loader = build_dataloader(
        dataset, batch_size=4, batch_size_mode=batch_size_mode, shuffle=True
    )

    total_graphs = sum(batch.num_graphs for batch in loader)

    assert total_graphs == len(dataset)


@pytest.mark.parametrize("batch_size_mode", ["edge", "node"])
def test_build_dataloader_dynamic_mode_has_no_usable_length(batch_size_mode):
    # `sized_len` returning None is exactly what makes Lightning treat the loader
    # as length-less (num_training_batches / val_check_batch become inf), so the
    # epoch runs to StopIteration and validation fires on the real last batch.
    loader = build_dataloader(_dataset(), batch_size=4, batch_size_mode=batch_size_mode)

    assert sized_len(loader) is None


def test_build_dataloader_rejects_unknown_batch_size_mode():
    with pytest.raises(ValueError, match="batch_size_mode"):
        build_dataloader(_dataset(), batch_size=2, batch_size_mode="atom")
