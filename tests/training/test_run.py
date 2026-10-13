import pytest
import torch
from ema_pytorch import EMA
from lightning.fabric.utilities.data import sized_len
from torch import nn
from torch_geometric.data import Data

from carnet.model.readout import StructureScalar
from carnet.training.run import (
    add_element_bias,
    build_dataloader,
    freeze_parameters,
    get_dataloaders,
    load_warm_started_model,
)


class _ReadoutOnlyModel(nn.Module):
    def __init__(self, element_bias: bool):
        super().__init__()
        self.readout = StructureScalar(
            num_layers=1,
            in_features=2,
            hidden_features=1,
            num_atom_types=3,
            element_bias=element_bias,
        )


class _WarmStartedModel(nn.Module):
    """Stands in for the LightningModule, with the real `EMA` the finetune path uses."""

    def __init__(self, element_bias: bool):
        super().__init__()
        self.model = _ReadoutOnlyModel(element_bias)
        # `include_online_model` matches the finetune config: it makes `EMA` hold the
        # online model in a list rather than as a submodule.
        self.ema = EMA(self.model, include_online_model=False)
        self.hparams = {"other_hparams": {"model": {"element_bias": element_bias}}}


class _FineTuneModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.atom_embedding = nn.Linear(1, 1)
        self.backbone.layers = nn.ModuleList([nn.Linear(1, 1)])
        self.readout = nn.Module()
        self.readout.weight = nn.Parameter(torch.ones(1))
        self.readout.element_bias = nn.Parameter(torch.ones(2))


class _LitModel:
    def __init__(self):
        self.model = _FineTuneModel()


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
            "seed": 17,
        },
    )

    batches = [batch for batch in train_loader]
    sources = torch.cat([batch.source for batch in batches])

    assert len(train_loader.dataset) == 14
    assert sources.eq(0).sum().item() == 4
    assert sources.eq(1).sum().item() == 6
    assert all(batch.num_edges <= 3 for batch in batches)
    assert processed_prefixes["primary"] == "primary"
    assert processed_prefixes["replay"] == "replay"


def test_freeze_controls_element_bias_independently_of_the_readout():
    model = _LitModel()
    freeze_parameters(model, {"readout": True, "element_bias": False})

    assert model.model.readout.weight.requires_grad is False
    assert model.model.readout.element_bias.requires_grad is True

    model = _LitModel()
    freeze_parameters(model, {"readout": False, "element_bias": True})

    assert model.model.readout.weight.requires_grad is True
    assert model.model.readout.element_bias.requires_grad is False


def test_add_element_bias_when_the_pretrained_model_has_none():
    model = _WarmStartedModel(element_bias=False)

    assert add_element_bias(model) is True

    # Zero-initialized, so the finetuned model starts out predicting exactly what the
    # pretrained one did, and recorded so a later resume rebuilds the parameter.
    torch.testing.assert_close(model.model.readout.element_bias, torch.zeros(3))
    assert model.model.readout.element_bias.requires_grad is True
    assert model.ema.ema_model.readout.element_bias.requires_grad is False
    assert model.hparams["other_hparams"]["model"]["element_bias"] is True

    # `EMA` only averages the parameter names it captured at construction, so a bias
    # added afterwards is silently skipped unless that snapshot is refreshed.
    model.model.readout.element_bias.data.fill_(2.0)
    model.ema.copy_params_from_model_to_ema()

    torch.testing.assert_close(
        model.ema.ema_model.readout.element_bias, torch.full((3,), 2.0)
    )


def test_add_element_bias_keeps_the_pretrained_one():
    model = _WarmStartedModel(element_bias=True)
    model.model.readout.element_bias.data.fill_(2.0)

    assert add_element_bias(model) is False

    torch.testing.assert_close(model.model.readout.element_bias, torch.full((3,), 2.0))


@pytest.mark.parametrize(
    "freeze_config", [{}, {"element_bias": None}, {"element_bias": True}]
)
def test_warm_start_does_not_add_element_bias_unless_explicitly_unfrozen(
    monkeypatch, freeze_config
):
    model = _WarmStartedModel(element_bias=False)
    monkeypatch.setattr("carnet.training.run.load_model", lambda *args, **kwargs: model)
    config = {
        "freeze": freeze_config,
        "loss": {},
        "metrics": {},
        "ema": {},
        "optimizer": {},
        "lr_scheduler": {},
    }

    loaded = load_warm_started_model("checkpoint.ckpt", config, nn.Module, True)

    assert loaded.model.readout.element_bias is None
    assert loaded.hparams["other_hparams"]["model"]["element_bias"] is False


def test_warm_start_adds_element_bias_when_explicitly_unfrozen(monkeypatch):
    model = _WarmStartedModel(element_bias=False)
    monkeypatch.setattr("carnet.training.run.load_model", lambda *args, **kwargs: model)
    config = {
        "freeze": {"element_bias": False},
        "loss": {},
        "metrics": {},
        "ema": {},
        "optimizer": {},
        "lr_scheduler": {},
    }

    loaded = load_warm_started_model("checkpoint.ckpt", config, nn.Module, True)

    assert loaded.model.readout.element_bias is not None
    assert loaded.hparams["other_hparams"]["model"]["element_bias"] is True


def test_freezing_missing_element_bias_is_a_noop():
    model = _LitModel()
    model.model.readout.register_parameter("element_bias", None)

    frozen = freeze_parameters(model, {"element_bias": True})

    assert frozen == []
    assert model.model.readout.element_bias is None
