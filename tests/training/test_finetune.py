import pytest
import torch
from ema_pytorch import EMA
from torch import nn

from carnet.model.readout import StructureScalar
from carnet.training.finetune import (
    add_element_bias,
    add_prediction_heads,
    build_warm_started_ip,
    freeze_parameters,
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
        self.prediction_heads = nn.ModuleList()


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
        self.prediction_heads = nn.ModuleList()
        self.backbone = nn.Module()
        self.backbone.atom_embedding = nn.Linear(1, 1)
        self.backbone.layers = nn.ModuleList([nn.Linear(1, 1)])
        self.readout = nn.Module()
        self.readout.weight = nn.Parameter(torch.ones(1))
        self.readout.element_bias = nn.Parameter(torch.ones(2))


class _LitModel:
    def __init__(self):
        self.model = _FineTuneModel()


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


def test_add_prediction_heads_clones_online_and_ema_readouts():
    model = _WarmStartedModel(element_bias=True)
    model.model.readout.element_bias.data.fill_(2.0)
    model.ema.ema_model.readout.element_bias.data.fill_(3.0)

    assert add_prediction_heads(model, 2) is True

    torch.testing.assert_close(
        model.model.prediction_heads[0].element_bias, torch.full((3,), 2.0)
    )
    torch.testing.assert_close(
        model.ema.ema_model.prediction_heads[0].element_bias, torch.full((3,), 3.0)
    )
    assert model.ema.ema_model.prediction_heads[0].element_bias.requires_grad is False
    assert model.hparams["other_hparams"]["model"]["num_prediction_heads"] == 2


@pytest.mark.parametrize(
    "freeze_config", [{}, {"element_bias": None}, {"element_bias": True}]
)
def test_warm_start_does_not_add_element_bias_unless_explicitly_unfrozen(
    monkeypatch, freeze_config
):
    model = _WarmStartedModel(element_bias=False)
    monkeypatch.setattr(
        "carnet.training.finetune.load_potential_checkpoint",
        lambda *args, **kwargs: model,
    )
    config = {
        "freeze": freeze_config,
        "loss": {},
        "metrics": {},
        "ema": {},
        "optimizer": {},
        "lr_scheduler": {},
    }

    loaded = build_warm_started_ip("checkpoint.ckpt", config, {})

    assert loaded.model.readout.element_bias is None
    assert loaded.hparams["other_hparams"]["model"]["element_bias"] is False


def test_warm_start_adds_element_bias_when_explicitly_unfrozen(monkeypatch):
    model = _WarmStartedModel(element_bias=False)
    monkeypatch.setattr(
        "carnet.training.finetune.load_potential_checkpoint",
        lambda *args, **kwargs: model,
    )
    config = {
        "freeze": {"element_bias": False},
        "loss": {},
        "metrics": {},
        "ema": {},
        "optimizer": {},
        "lr_scheduler": {},
    }

    loaded = build_warm_started_ip("checkpoint.ckpt", config, {})

    assert loaded.model.readout.element_bias is not None
    assert loaded.hparams["other_hparams"]["model"]["element_bias"] is True


def test_freezing_missing_element_bias_is_a_noop():
    model = _LitModel()
    model.model.readout.register_parameter("element_bias", None)

    frozen = freeze_parameters(model, {"element_bias": True})

    assert frozen == []
    assert model.model.readout.element_bias is None
