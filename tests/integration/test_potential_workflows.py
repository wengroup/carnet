"""Check public potential workflows against a real one-step training run."""

import copy
import json
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from ase import Atoms
from lightning import Callback
from scripts.ip import finetune as finetune_ip
from scripts.ip import train as train_ip
from scripts.ip.predict import main as predict_ip
from scripts.ip_magnetic import finetune as finetune_magnetic
from scripts.ip_magnetic import train as train_magnetic
from scripts.ip_magnetic.predict import main as predict_magnetic

from carnet.ext.ase.calculator import CarnetCalculator
from carnet.inference.export import export_potential
from carnet.model.ip import (
    Potential,
    PotentialCollinear,
    PotentialMagnetic,
)
from carnet.training.config import read_config
from carnet.training.utils import load_potential_checkpoint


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
        self.before = [
            x.detach().clone() if x is not None else None
            for x in module(self.batch.clone())
        ]
        self.ema_outputs = [
            x.detach().cpu() if x is not None else None
            for x in module.forward_ema(self.batch.clone())
        ]
        module.train()


MODES = ("no_parity", "parity", "collinear", "noncollinear")
BACKENDS = ("torch", "triton", "tilelang")


@dataclass
class TrainingRun:
    config: dict
    checkpoint: Path
    row: dict
    step: CheckStep
    magmom_scale: torch.Tensor | None


@pytest.fixture(scope="module")
def trained_run(mode, backend, tmp_path_factory):
    device = "cpu" if backend == "torch" else "cuda"
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        pytest.importorskip(backend)
    tmp_path = tmp_path_factory.mktemp(f"{mode}-{backend}")
    previous_dtype = torch.get_default_dtype()
    config, row = training_case(tmp_path, mode, backend, device)
    magnetic_mode = mode in ("collinear", "noncollinear")
    original = copy.deepcopy(config)
    train_script = train_magnetic if magnetic_mode else train_ip
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.chdir(tmp_path)
            trainer = train_script.main(config)
    finally:
        torch.set_default_dtype(previous_dtype)
    assert config == original
    step = next(cb for cb in trainer.callbacks if isinstance(cb, CheckStep))
    scale = (
        trainer.lightning_module.model.backbone.magmom_scale.detach().cpu()
        if magnetic_mode
        else None
    )

    return TrainingRun(config, tmp_path / "last_epoch.ckpt", row, step, scale)


def training_case(tmp_path, mode, backend, device):
    """Write a three-atom dataset and configure a single optimizer step."""
    source = tmp_path / "magnetic.json"
    row = dict(
        coords=[[0.0, 0.0, 0.0], [1.9, 0.1, 0.0], [0.3, 2.1, 0.2]],
        cell=(torch.eye(3) * 6).tolist(),
        atomic_number=[26] * 3,
        dft_energy=0.75,
        forces=[[0.1, 0.2, -0.1]] * 3,
        magnetic_forces=[[0.2, -0.1, 0.3]] * 3,
        stress=torch.eye(3).tolist(),
        initial_moments=[[1.0, 0.2, 0.3], [-0.7, 0.4, 0.0], [0.3, -0.2, 1.0]],
    )
    if mode == "collinear":
        row["initial_moments"] = [2, -2, 1]
        row["magnetic_forces"] = [[1, 0, 0], [-1, 0, 0], [0, 0, 0]]
    source.write_text(json.dumps([row]))
    shift = tmp_path / "shift.json"
    magnetic_mode = mode in ("collinear", "noncollinear")
    shift_row = dict(atomic_number=26, energy=0.25)
    if magnetic_mode:
        shift_row["energy_1"] = 0.5
    shift.write_text(json.dumps([shift_row]))
    config = read_config(
        Path(__file__).resolve().parents[2]
        / "scripts"
        / ("ip_magnetic" if magnetic_mode else "ip")
        / "configs"
        / (f"{mode}.yaml" if magnetic_mode else "train.yaml")
    )
    config["model"]["mode"] = mode
    config["data"]["atomic_number"] = [26]
    for split in ("train", "val", "test"):
        config["data"][f"{split}set_filename"] = str(source)
        config["data"][f"{split}_batch_size"] = 1
    config["data"]["column_names"] = {
        "energy": "dft_energy",
        "magmom": "initial_moments",
    }
    if mode == "collinear":
        config["data"]["magmom_format"] = "s"
        config["data"]["magnetic_forces_format"] = "x"

    if magnetic_mode and device == "cpu":
        config["default_dtype"] = "float64"
        scale_mode = (
            "magmom_scale_mode" if mode == "collinear" else "magmom_polyadics_mode"
        )
        config["model"][scale_mode] = "by_species"
    config["data"]["r_cut"] = 3.0
    config["model"].update(
        F=4,
        feature_max_L=1,
        polyadics_max_L=1,
        atomic_energy_shift=str(shift),
        atomic_energy_scale=None,
    )
    if mode == "no_parity" and backend == "torch":
        config["model"].update(num_prediction_heads=2, element_bias=False)
    if magnetic_mode:
        config["data"]["target_names"] = [
            "energy",
            "forces",
            "stress",
            "magnetic_forces",
        ]
        config["loss"]["magnetic_forces_ratio"] = 1.0
        config["loss"]["delta"]["magnetic_forces"] = 0.01
        config["model"]["atomic_energy_shift_basis_degree"] = 1
    config["backend"] = backend
    config["trainer"] = dict(
        max_epochs=1,
        accelerator="cpu" if device == "cpu" else "gpu",
        devices=1,
        inference_mode=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        callbacks=[dict(class_path=f"{__name__}.CheckStep")],
    )

    return config, row


@pytest.fixture(autouse=True)
def restore_default_dtype():
    previous = torch.get_default_dtype()
    yield
    torch.set_default_dtype(previous)


@pytest.mark.parametrize("mode", MODES, scope="module")
@pytest.mark.parametrize("backend", ["torch"], scope="module")
def test_finetune_checkpoint(trained_run, tmp_path, monkeypatch, mode):
    warm_start = copy.deepcopy(trained_run.config)
    checkpoint = trained_run.checkpoint
    magnetic_mode = mode in ("collinear", "noncollinear")
    monkeypatch.chdir(tmp_path)
    warm_start["checkpoint_path"] = str(checkpoint)
    warm_start["model"] = {}
    warm_start["data"].pop("atomic_number", None)
    if mode == "no_parity":
        warm_start["freeze"] = {"element_bias": False}
    warm_start["default_dtype"] = "float32"
    target_backend = "torch"
    if mode == "collinear" and torch.cuda.is_available():
        warm_start["backend"] = "triton"
        warm_start["trainer"]["accelerator"] = "gpu"
        target_backend = "triton"
    finetune_script = finetune_magnetic if magnetic_mode else finetune_ip
    requested = copy.deepcopy(warm_start)
    tuned = finetune_script.main(warm_start)
    assert warm_start == requested
    reloaded = load_potential_checkpoint(
        tmp_path / "last_epoch.ckpt",
        map_location="cpu",
    )
    assert reloaded.model.backbone.backend == target_backend
    assert tuned.strategy.root_device.type == (
        "cuda" if target_backend == "triton" else "cpu"
    )
    assert reloaded.hparams["other_hparams"]["backend"] == warm_start["backend"]
    for network in (reloaded.model, reloaded.ema.ema_model):
        assert network.backbone.atom_embedding.weight.dtype == torch.float32
        if magnetic_mode:
            torch.testing.assert_close(
                network.backbone.magmom_scale,
                trained_run.magmom_scale.float(),
            )
        if mode == "no_parity":
            assert len(network.prediction_heads) == 1
            for head in (network.readout, *network.prediction_heads):
                assert head.element_bias is not None
    assert tuned.global_step == 1
    assert tuned.lightning_module.model.mode == mode
    assert (
        type(tuned.lightning_module.model)
        is {
            "no_parity": Potential,
            "parity": Potential,
            "collinear": PotentialCollinear,
            "noncollinear": PotentialMagnetic,
        }[mode]
    )


@pytest.mark.parametrize("mode", MODES, scope="module")
@pytest.mark.parametrize("backend", BACKENDS, scope="module")
def test_checkpoint_reload(trained_run, mode, backend):
    device = "cpu" if backend == "torch" else "cuda"
    magnetic_mode = mode in ("collinear", "noncollinear")
    checkpoint, step = trained_run.checkpoint, trained_run.step
    restored = (
        load_potential_checkpoint(
            checkpoint,
            map_location=device,
        )
        .to(device)
        .eval()
    )
    assert restored.model.mode == mode
    if magnetic_mode:
        torch.testing.assert_close(
            restored.model.backbone.magmom_scale,
            trained_run.magmom_scale.to(device),
        )
        torch.testing.assert_close(
            restored.model.readout.one_body_magnetic.W,
            restored.model.readout.one_body_magnetic.W.new_tensor([[0.25, 0.5]]),
        )
    # GPU reductions can accumulate contributions in a different order on reload.
    reload_tol = (
        dict(rtol=1e-5, atol=1e-9) if device == "cuda" else dict(rtol=0, atol=0)
    )
    for actual, expected in zip(restored(step.batch.clone()), step.before, strict=True):
        if expected is None:
            assert actual is None
            continue
        assert actual.isfinite().all()
        torch.testing.assert_close(actual, expected, **reload_tol)


@pytest.mark.parametrize("mode", MODES, scope="module")
@pytest.mark.parametrize("backend", BACKENDS, scope="module")
def test_predict_unlabeled_structures(trained_run, tmp_path, mode, backend):
    device = "cpu" if backend == "torch" else "cuda"
    magnetic_mode = mode in ("collinear", "noncollinear")
    checkpoint, row, step = trained_run.checkpoint, trained_run.row, trained_run.step
    reload_tol = (
        dict(rtol=1e-5, atol=1e-9) if device == "cuda" else dict(rtol=0, atol=0)
    )
    torch.set_default_dtype(torch.float32)
    inputs = {key: row[key] for key in ("atomic_number", "coords", "cell")}
    if magnetic_mode:
        inputs["initial_moments"] = row["initial_moments"]
    source = tmp_path / "unlabeled.json"
    source.write_text(json.dumps([inputs]))
    predict = predict_magnetic if magnetic_mode else predict_ip
    predicted = predict(source, checkpoint, map_location=device)
    for name, expected in zip(
        ("energy", "forces", "stress", "magnetic_forces"),
        step.ema_outputs,
        strict=True,
    ):
        if expected is not None:
            torch.testing.assert_close(predicted[name], expected, **reload_tol)
    artifact = export_potential(
        checkpoint,
        tmp_path / "exported.pt",
        backend=backend,
        freeze=False,
        weights="ema",
    )
    dataset_options = {"column_names": trained_run.config["data"]["column_names"]}
    if mode == "collinear":
        dataset_options["magmom_format"] = "s"
    exported = predict(
        source,
        artifact,
        map_location=device,
        **dataset_options,
    )
    torch.testing.assert_close(exported, predicted, **reload_tol)
    assert predicted["num_atoms"].tolist() == [len(row["atomic_number"])]
    assert torch.get_default_dtype() == torch.float32


@pytest.mark.parametrize("mode", MODES, scope="module")
@pytest.mark.parametrize("backend", BACKENDS, scope="module")
def test_checkpoint_ase(trained_run, mode, backend):
    device = "cpu" if backend == "torch" else "cuda"
    checkpoint, row, step = trained_run.checkpoint, trained_run.row, trained_run.step
    if mode in ("collinear", "noncollinear"):
        with pytest.raises(ValueError, match="nonmagnetic checkpoint"):
            CarnetCalculator(checkpoint, device=device)
        return

    atoms = Atoms(
        numbers=row["atomic_number"],
        positions=row["coords"],
        cell=row["cell"],
        pbc=True,
    )
    for override in [None, "torch"] if device == "cuda" else [None]:
        atoms.calc = CarnetCalculator(
            checkpoint, use_ema_params=False, device=device, backend=override
        )
        if override == "torch":
            restored = load_potential_checkpoint(checkpoint, map_location=device).to(
                device
            )
            reference = dict(restored.model.named_parameters())
            for name, param in atoms.calc.model.named_parameters():
                torch.testing.assert_close(param, reference[name], rtol=0, atol=0)
        energy, forces, stress, _ = step.before
        observations = [
            (atoms.get_potential_energy(), energy.squeeze()),
            (atoms.get_forces(), forces),
            (atoms.get_stress(voigt=False), stress.squeeze(0)),
        ]
        for actual, expected in observations:
            torch.testing.assert_close(
                torch.as_tensor(actual, dtype=expected.dtype, device=expected.device),
                expected,
                atol=1e-6,
                rtol=2e-5 if override == "torch" else 1e-5,
                msg=lambda error: f"{mode}, {backend}, ASE backend={override}: {error}",
            )
