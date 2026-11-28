"""Exercise the compact magnetic training and prediction scripts on one batch."""

import json
from pathlib import Path

import pytest
import torch
from lightning import Callback
from scripts import predict_ip, train_ip

from carnet.compact.model import InteratomicPotential
from carnet.training.config import read_config
from carnet.training.pl_ip import InteratomicPotentialLitModule
from carnet.training.utils import load_model


class CheckStep(Callback):
    def on_train_start(self, trainer, module):
        self.initial = module.model.backbone.atom_embedding.weight.detach().clone()

    def on_before_optimizer_step(self, trainer, module, optimizer):
        grads = [p.grad for p in module.model.parameters() if p.grad is not None]
        assert grads and all(g.isfinite().all() for g in grads)

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        assert outputs["loss"].isfinite()
        assert trainer.global_step == 1
        assert not torch.equal(
            self.initial, module.model.backbone.atom_embedding.weight
        )
        module.eval()
        self.batch = batch.clone()
        self.before = [x.detach().clone() for x in module(self.batch.clone())]
        self.ema_energy = module.forward_ema(self.batch.clone())[0].detach().clone()
        module.train()


@pytest.mark.parametrize("mode", ["collinear", "time_reversal"])
def test_train_reload_predict(tmp_path, monkeypatch, mode):
    monkeypatch.chdir(tmp_path)
    previous_dtype = torch.get_default_dtype()
    source = tmp_path / "magnetic.json"
    row = dict(
        coords=[[0.0, 0.0, 0.0], [1.9, 0.1, 0.0], [0.3, 2.1, 0.2]],
        cell=(torch.eye(3) * 6).tolist(),
        atomic_number=[26] * 3,
        energy=0.75,
        forces=[[0.1, 0.2, -0.1]] * 3,
        magnetic_forces=[[0.2, -0.1, 0.3]] * 3,
        stress=torch.eye(3).tolist(),
        initial_moments=[[1.0, 0.2, 0.3], [-0.7, 0.4, 0.0], [0.3, -0.2, 1.0]],
    )
    source.write_text(json.dumps([row]))
    shift = tmp_path / "shift.json"
    shift.write_text(json.dumps([dict(atomic_number=26, energy=0.25, energy_1=0.5)]))
    flavor = "collinear" if mode == "collinear" else "magnetic"
    config = read_config(
        Path(train_ip.__file__).parent / "configs" / f"config_ip_{flavor}.yaml"
    )
    for split in ("train", "val", "test"):
        config["data"][f"{split}set_filename"] = str(source)
        config["data"][f"{split}_batch_size"] = 1
    config["data"]["column_names"] = {"magmom": "initial_moments"}
    if mode == "collinear":
        config["default_dtype"] = "float64"
    config["data"]["r_cut"] = 3.0
    config["model"].update(
        F=4,
        z2_sym_mode=mode,
        feature_max_L=1,
        polyadics_max_L=1,
        atomic_energy_shift=str(shift),
        atomic_energy_shift_basis_degree=1,
        atomic_energy_scale=None,
    )
    config["trainer"] = dict(
        max_epochs=1,
        accelerator="cpu",
        inference_mode=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        callbacks=[dict(class_path=f"{__name__}.CheckStep")],
    )
    try:
        trainer = train_ip.main(config, InteratomicPotential)
        step = next(cb for cb in trainer.callbacks if isinstance(cb, CheckStep))
        checkpoint = tmp_path / "last_epoch.ckpt"
        restored = load_model(
            InteratomicPotentialLitModule,
            InteratomicPotential,
            checkpoint,
            map_location="cpu",
        ).eval()
        torch.testing.assert_close(
            restored.model.backbone.magmom_scale,
            trainer.lightning_module.model.backbone.magmom_scale,
        )
        torch.testing.assert_close(
            restored.model.readout.one_body_magnetic.W, torch.tensor([[0.25, 0.5]])
        )
        for actual, expected in zip(
            restored(step.batch.clone()), step.before, strict=True
        ):
            assert actual.isfinite().all()
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.set_default_dtype(torch.float32)
        predicted = predict_ip.predict(
            source, checkpoint, model_class=InteratomicPotential
        )
        assert torch.get_default_dtype() == torch.float32
        torch.testing.assert_close(predicted, step.ema_energy, atol=0, rtol=0)
    finally:
        torch.set_default_dtype(previous_dtype)
