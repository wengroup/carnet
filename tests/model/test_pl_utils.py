import lightning
import pandas as pd
import torch
from ema_pytorch import EMA
from lightning import LightningModule
from scripts.finetune_ip import update_model_configs
from torch import nn

from carnet.model.pl.utils import load_model
from carnet.model.readout import OneBodyMagneticEnergy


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


def test_load_model_preserves_overridden_model_buffers(tmp_path):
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

    loaded = load_model(
        _LitModel,
        _ModelWithBuffer,
        checkpoint_path,
        overrides={"other_hparams": {"model": {"scale": 5.0}}},
        params_load_mode="ema",
    )

    assert loaded.model.weight.item() == 3.0
    assert loaded.model.scale.item() == 5.0
    assert loaded.ema.ema_model.scale.item() == 5.0


def test_load_model_accepts_non_model_overrides(tmp_path):
    model = _ModelWithBuffer(2.0)
    lit_model = _LitModel(model, other_hparams={"model": {"scale": 2.0}})
    checkpoint = {
        "state_dict": lit_model.state_dict(),
        "hyper_parameters": dict(lit_model.hparams),
        "pytorch-lightning_version": lightning.__version__,
    }
    checkpoint_path = tmp_path / "model.ckpt"
    torch.save(checkpoint, checkpoint_path)

    loaded = load_model(
        _LitModel,
        _ModelWithBuffer,
        checkpoint_path,
        overrides={"other_hparams": {"label": "updated"}},
    )

    assert loaded.hparams["other_hparams"] == {"label": "updated"}


def test_magnetic_shift_file_creates_coefficient_matrix(tmp_path):
    class Dataset:
        def get_magmom_value_range(self, atomic_numbers, fill_absent_with_global):
            return {"global_max": 2.0}

    shift_path = tmp_path / "shift.json"
    pd.DataFrame({"atomic_number": [13], "energy": [-5.0]}).to_json(shift_path)
    pretrained_shift = torch.ones(27, 3)
    config_ckpt = {
        "model": {
            "m_cut": torch.tensor(3.0),
            "atomic_energy_shift_basis_degree": 2,
            "atomic_energy_shift": pretrained_shift,
            "atomic_energy_scale": torch.tensor(1.0),
            "num_average_neigh": torch.tensor(4.0),
        }
    }
    config = {
        "data": {"atomic_number": [13, 26], "r_cut": 5.0},
        "model": {
            "m_cut": "auto",
            "atomic_energy_shift": str(shift_path),
            "atomic_energy_scale": None,
            "num_average_neigh": None,
        },
    }

    updated = update_model_configs(config_ckpt, config, dataset=Dataset())
    shift = updated["model"]["atomic_energy_shift"]

    torch.testing.assert_close(updated["model"]["m_cut"], torch.tensor(2.3))
    assert shift.shape == (27, 3)
    torch.testing.assert_close(shift[13], torch.tensor([-5.0, 0.0, 0.0]))
    torch.testing.assert_close(shift[26], pretrained_shift[26])


def test_magnetic_one_body_shift_is_not_checkpointed():
    shift = torch.tensor([[1.0], [2.0]])
    module = OneBodyMagneticEnergy(degree=0, m_cut=torch.tensor(3.0), W=shift)

    assert "W" not in module.state_dict()


def test_load_model_resets_ema_state_for_finetuning(tmp_path):
    """`reset_ema_step` zeroes the EMA step and clears the initialized flag, so
    fine-tuning starts a fresh averaging schedule from the loaded EMA weights."""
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

    loaded = load_model(
        _LitModel,
        _ModelWithBuffer,
        checkpoint_path,
        params_load_mode="ema",
        reset_ema_step=True,
    )

    assert loaded.ema.step.item() == 0
    assert not loaded.ema.initted.item()
