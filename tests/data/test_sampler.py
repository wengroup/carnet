import pytest
import torch
from torch_geometric.data import Data

from carnet.data.sampler import LengthlessDynamicBatchSampler, ReplaySampler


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


def test_replay_sampler_draws_exact_source_quotas_without_replacement():
    sampler = ReplaySampler(
        primary_size=4,
        replay_size=10,
        primary_samples_per_epoch=None,
        replay_samples_per_epoch=6,
        seed=17,
    )

    indices = list(sampler)
    primary = [index for index in indices if index < 4]
    replay = [index for index in indices if index >= 4]

    assert len(indices) == len(sampler) == 10
    assert len(primary) == len(set(primary)) == 4
    assert len(replay) == len(set(replay)) == 6
    assert indices == list(ReplaySampler(4, 10, None, 6, seed=17))
