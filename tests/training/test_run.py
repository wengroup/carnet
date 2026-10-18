import pytest
import torch
from lightning.fabric.utilities.data import sized_len
from torch_geometric.data import Data

from carnet.training.run import build_dataloader, get_dataloaders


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


class _TaggedDataset(list):
    def get_atomic_number(self):
        return [26]


def _tagged_dataset(source: int, size: int):
    return _TaggedDataset(
        [
            Data(
                x=torch.ones(1, 1),
                edge_index=torch.tensor([[0, 0], [0, 0]]),
                source=torch.tensor([source]),
            )
            for _ in range(size)
        ]
    )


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


def test_get_dataloaders_replay_mode_uses_separate_files_and_exact_quotas(
    monkeypatch,
):
    datasets = {
        "primary": _tagged_dataset(0, 4),
        "replay": _tagged_dataset(1, 10),
        "validation": _tagged_dataset(2, 2),
        "test": _tagged_dataset(3, 2),
    }
    processed_prefixes = {}

    def get_dataset(filename, *args, **kwargs):
        processed_prefixes[filename] = kwargs.get("processed_prefix", args[-1])

        return datasets[filename]

    monkeypatch.setattr("carnet.training.run.get_dataset", get_dataset)

    train_loader, _, _ = get_dataloaders(
        atomic_number=[26],
        r_cut=5.0,
        trainset_filename="primary",
        valset_filename="validation",
        testset_filename="test",
        train_batch_size=3,
        val_batch_size=2,
        test_batch_size=2,
        batch_size_mode="edge",
        eval_batch_size_mode="graph",
        sampling={
            "mode": "replay",
            "replay_trainset_filename": "replay",
            "primary_samples_per_epoch": None,
            "replay_samples_per_epoch": 6,
            "replay_prediction_head": 1,
            "seed": 17,
        },
        train_prediction_head=0,
        val_prediction_head=0,
        test_prediction_head=0,
    )

    batches = [batch for batch in train_loader]
    sources = torch.cat([batch.source for batch in batches])
    prediction_heads = torch.cat([batch.prediction_head for batch in batches])

    assert len(train_loader.dataset) == 14
    assert sources.eq(0).sum().item() == 4
    assert sources.eq(1).sum().item() == 6
    assert prediction_heads.eq(0).sum().item() == 4
    assert prediction_heads.eq(1).sum().item() == 6
    assert all(batch.num_edges <= 3 for batch in batches)
    assert processed_prefixes["primary"] == "primary"
    assert processed_prefixes["replay"] == "replay"
