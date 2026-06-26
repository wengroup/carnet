import pytest
import torch
from torch_geometric.data import Data

from carnet.data.sampler import LengthlessDynamicBatchSampler


def _dataset():
    # edge counts: 2, 4, 2  -> with an edge budget of 4 the deterministic packing
    # is [g0, g1?] ... g0 (2) + g1 (4) > 4 so g0 alone, g1 alone, g2 alone.
    return [
        Data(x=torch.ones(2, 1), edge_index=torch.tensor([[0, 1], [1, 0]])),
        Data(
            x=torch.ones(3, 1),
            edge_index=torch.tensor([[0, 1, 2, 0], [1, 2, 0, 2]]),
        ),
        Data(x=torch.ones(2, 1), edge_index=torch.tensor([[0, 1], [1, 0]])),
    ]


def test_len_raises_not_implemented():
    # NotImplementedError (not ValueError) is what makes Lightning's `sized_len`
    # treat the loader as length-less; ValueError would propagate and crash.
    sampler = LengthlessDynamicBatchSampler(_dataset(), max_num=4, mode="edge")

    with pytest.raises(NotImplementedError):
        len(sampler)
