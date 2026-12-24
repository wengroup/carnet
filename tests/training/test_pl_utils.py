import lightning
import torch
from ema_pytorch import EMA
from lightning import LightningModule
from torch import nn

from carnet.model.readout import OneBodyMagneticEnergy
from carnet.training.utils import restore_model


class _ModelWithBuffer(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("scale", torch.as_tensor(scale), persistent=False)


class _LitModel(LightningModule):
    def __init__(self, model, other_hparams=None):
        super().__init__()
        self.save_hyperparameters(ignore=["model"])
        self.model = model
        self.ema = EMA(model, beta=0.9)


def test_restore_model_preserves_overridden_model_buffers(tmp_path):
    model = _ModelWithBuffer(2.0)
    model.weight.data.fill_(3.0)
    lit_model = _LitModel(model, other_hparams={"model": {"scale": 2.0}})
    checkpoint = {
        "state_dict": lit_model.state_dict(),
        "hyper_parameters": dict(lit_model.hparams),
        "pytorch-lightning_version": lightning.__version__,
    }
    checkpoint_path = tmp_path / "model.ckpt"
    torch.save(checkpoint, checkpoint_path)

    loaded = restore_model(
        _LitModel,
        _ModelWithBuffer,
        torch.load(checkpoint_path, weights_only=True),
        overrides={"other_hparams": {"model": {"scale": 5.0}}},
        params_load_mode="ema",
    )

    assert loaded.model.weight.item() == 3.0
    assert loaded.model.scale.item() == 5.0
    assert loaded.ema.ema_model.scale.item() == 5.0


def test_restore_model_accepts_non_model_overrides(tmp_path):
    model = _ModelWithBuffer(2.0)
    lit_model = _LitModel(model, other_hparams={"model": {"scale": 2.0}})
    checkpoint = {
        "state_dict": lit_model.state_dict(),
        "hyper_parameters": dict(lit_model.hparams),
        "pytorch-lightning_version": lightning.__version__,
    }
    checkpoint_path = tmp_path / "model.ckpt"
    torch.save(checkpoint, checkpoint_path)

    loaded = restore_model(
        _LitModel,
        _ModelWithBuffer,
        torch.load(checkpoint_path, weights_only=True),
        overrides={"other_hparams": {"label": "updated"}},
    )

    assert loaded.hparams["other_hparams"] == {"label": "updated"}


def test_magnetic_one_body_shift_is_not_checkpointed():
    shift = torch.tensor([[1.0], [2.0]])
    module = OneBodyMagneticEnergy(degree=0, m_cut=torch.tensor(3.0), W=shift)

    assert "W" not in module.state_dict()


def test_restore_model_resets_ema_state(tmp_path):
    """`reset_ema` zeroes the EMA step and clears the initialized flag, so fine-tuning
    starts a fresh averaging schedule from the loaded EMA weights."""
    model = _ModelWithBuffer(2.0)
    lit_model = _LitModel(model, other_hparams={"model": {"scale": 2.0}})

    # Simulate a checkpoint whose EMA schedule has already advanced.
    lit_model.ema.step.fill_(100)
    lit_model.ema.initted.fill_(True)

    checkpoint = {
        "state_dict": lit_model.state_dict(),
        "hyper_parameters": dict(lit_model.hparams),
        "pytorch-lightning_version": lightning.__version__,
    }
    checkpoint_path = tmp_path / "model.ckpt"
    torch.save(checkpoint, checkpoint_path)

    loaded = restore_model(
        _LitModel,
        _ModelWithBuffer,
        torch.load(checkpoint_path, weights_only=True),
        params_load_mode="ema",
        reset_ema=True,
    )

    assert loaded.ema.step.item() == 0
    assert not loaded.ema.initted.item()
