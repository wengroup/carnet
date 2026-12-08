"""Frozen radial interpolation and artifact publication regressions."""

import sys
from functools import partial

import lightning
import numpy as np
import pytest
import torch
import yaml
from tests.nacl import nacl_atoms, nacl_config, nacl_data
from torch_geometric.data import Batch

from carnet.backends.profiles import read_execution_profile
from carnet.ext.ase.calculator import CarnetCalculator
from carnet.inference.export import (
    _main,
    _publish,
    export_frozen,
    export_potential,
    load_potential,
    load_potential_frozen,
)
from carnet.model.ip import build_potential
from carnet.module.reciprocal import ReciprocalEdges
from carnet.training.pl_ip import PotentialLightningModule

pytestmark = pytest.mark.usefixtures("float64_default")


@pytest.mark.parametrize(
    ("mode", "backend", "freeze"),
    [
        ("no_parity", "torch", False),
        ("no_parity", "torch", True),
        ("noncollinear", "torch", True),
        ("no_parity", "tilelang", True),
        ("parity", "triton", True),
        ("collinear", "triton", True),
        ("noncollinear", "triton", True),
    ],
)
def test_export_derivatives(tmp_path, mode, backend, freeze):
    device = "cpu" if backend == "torch" else "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    _compare_export(tmp_path, mode, backend, freeze, device)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_compiled_frozen_derivatives(tmp_path):
    _compare_export(tmp_path, "noncollinear", "triton", True, "cuda", compiled=True)


def _compare_export(tmp_path, mode, backend, freeze, device, compiled=False):
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(17)
    config = dict(nacl_config(), mode=mode, tp_path_polar_only=False)
    magnetic = mode in ("collinear", "noncollinear")
    if magnetic:
        config.update(m_cut=5.0, magmom_scale=1.5)
    model = build_potential(**config).eval()
    module = PotentialLightningModule(
        model,
        loss_hparams=dict(
            type="mse",
            energy_ratio=1.0,
            forces_ratio=1.0,
            stress_ratio=1.0,
            magnetic_forces_ratio=float(magnetic),
        ),
        metrics_hparams=dict(type="mae", normalize=True),
        ema_hparams=dict(beta=0.9),
        other_hparams=dict(model=config),
    ).eval()
    checkpoint, artifact = tmp_path / "model.ckpt", tmp_path / "frozen.pt"
    _save_checkpoint(module, checkpoint)
    export_potential(checkpoint, artifact, backend=backend, freeze=freeze)
    frozen = load_potential(artifact, device=device, compile=compiled)
    batch = Batch.from_data_list([nacl_data(1, displacement=0.15)])
    if magnetic:
        batch.magmom = torch.randn(
            (batch.num_nodes, 3) if mode == "noncollinear" else (batch.num_nodes,)
        )
        batch.magmom[0] = 0
    reciprocal = ReciprocalEdges.from_graph(batch.edge_index, batch.shift_vector.long())
    batch = batch.to(device)
    reciprocal = reciprocal.to(device)
    ordinary = module._forward(
        batch.clone(), partial(model.to(device), reciprocal=reciprocal)
    )
    predicted = module._forward(batch.clone(), partial(frozen, reciprocal=reciprocal))
    *predicted_outputs, predicted_magnetic_forces = predicted
    *ordinary_outputs, ordinary_magnetic_forces = ordinary
    for actual, ref in zip(predicted_outputs, ordinary_outputs, strict=True):
        torch.testing.assert_close(actual, ref, atol=2e-6, rtol=3e-5)
    if magnetic:
        torch.testing.assert_close(
            predicted_magnetic_forces,
            ordinary_magnetic_forces,
            atol=1e-9,
            rtol=3e-5,
        )


@pytest.mark.parametrize("sharing", ["directed", "reciprocal"])
def test_export_preserves_radial_sharing(tmp_path, sharing):
    torch.set_default_dtype(torch.float32)
    config = dict(nacl_config(), radial_sharing=sharing)
    _, module = _model(config)
    checkpoint = tmp_path / "model.ckpt"
    hparams = dict(module.hparams)
    hparams["other_hparams"]["data"] = dict(
        atomic_number=config["atomic_numbers"], r_cut=config["r_cut"]
    )
    torch.save(
        {
            "hyper_parameters": hparams,
            "state_dict": module.state_dict(),
            "pytorch-lightning_version": lightning.__version__,
        },
        checkpoint,
    )
    for backend in (None, "torch"):
        calculator = CarnetCalculator(checkpoint, backend=backend)
        assert calculator.model.backbone.radial_sharing == sharing
        assert calculator.use_reciprocal == (sharing == "reciprocal")
    for freeze in (False, True):
        artifact = export_potential(checkpoint, backend="torch", freeze=freeze)
        assert torch.load(artifact, weights_only=True)["config"] == config
        calculator = CarnetCalculator(artifact)
        assert calculator.model.backbone.radial_sharing == sharing
        assert calculator.use_reciprocal == (sharing == "reciprocal")


def test_incomplete_custom_profile_rejected_before_export(tmp_path):
    _, module = _model(nacl_config())
    checkpoint = tmp_path / "model.ckpt"
    _save_checkpoint(module, checkpoint)
    profile = tmp_path / "incomplete.yaml"
    profile.write_text("model: {backend: torch, atom_strategy: dense}")
    destination = tmp_path / "export.pt"
    with pytest.raises(ValueError, match="kernel_profile"):
        export_potential(checkpoint, destination, backend=profile)
    assert not destination.exists()


@pytest.mark.parametrize(
    ("mode", "backend", "extra", "tile"),
    [
        ("no_parity", "torch", {"tiled_first_layer": True}, None),
        ("parity", "torch", {"collinear_mixing": None}, None),
        ("parity", "torch", {"path_weight_mode": "folded"}, None),
        ("collinear", "triton", {"moment_tp_strategy": "dense"}, None),
        ("noncollinear", "triton", {}, None),
        ("noncollinear", "triton", {}, {"block_edges": 64}),
        ("noncollinear", "triton", {}, {"block_edges": 0, "block_f": 32}),
    ],
)
def test_invalid_custom_profile_never_published(tmp_path, mode, backend, extra, tile):
    config = dict(nacl_config(), mode=mode, tp_path_polar_only=False)
    if mode in ("collinear", "noncollinear"):
        config.update(m_cut=5.0, magmom_scale=1.5)
    _, module = _model(config)
    checkpoint = tmp_path / "model.ckpt"
    _save_checkpoint(module, checkpoint)
    profile = read_execution_profile(backend)
    profile["modes"].setdefault(mode, {}).update(extra)
    if tile is not None:
        profile["noncollinear"] = {"first_layer_tile": tile}
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump(profile))
    destination = tmp_path / "export.pt"
    with pytest.raises(ValueError):
        export_potential(checkpoint, destination, backend=path)
    assert not destination.exists()


@pytest.mark.parametrize(
    ("freeze", "tiled"), [(False, True), (True, False), (True, True)]
)
def test_custom_triton_tile_only_needed_for_frozen_tiled_layer(tmp_path, freeze, tiled):
    config = dict(nacl_config(), mode="noncollinear", m_cut=5.0, magmom_scale=1.5)
    _, module = _model(config)
    checkpoint = tmp_path / "model.ckpt"
    _save_checkpoint(module, checkpoint)
    profile = read_execution_profile("triton")
    profile["modes"]["noncollinear"]["tiled_first_layer"] = tiled
    if freeze and tiled:
        profile["noncollinear"] = {
            "first_layer_tile": {"block_edges": 32, "block_f": 16}
        }
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump(profile))
    artifact = export_potential(checkpoint, backend=path, freeze=freeze)
    assert artifact.is_file()
    if freeze and torch.cuda.is_available():
        path.unlink()
        model = load_potential(artifact, device="cuda")
        tile = model.backbone.layers[0].atomic_moment.tp_pos.first_layer_tile
        assert tile == ((32, 16) if tiled else None)


@pytest.mark.parametrize("freeze", [False, True])
def test_custom_profile_cli_round_trip(tmp_path, monkeypatch, freeze):
    torch.set_default_dtype(torch.float32)
    _, module = _model(dict(nacl_config(), radial_sharing="directed"))
    checkpoint = tmp_path / "model.ckpt"
    _save_checkpoint(module, checkpoint)
    reference = export_potential(checkpoint, backend="torch", freeze=freeze)
    profile = read_execution_profile("torch")
    profile["modes"]["no_parity"]["path_weight_mode"] = "packed"
    path = tmp_path / "my_profile.yaml"
    path.write_text(yaml.safe_dump(profile))
    flag = "yes" if freeze else "no"
    monkeypatch.setattr(
        sys,
        "argv",
        ["export", str(checkpoint), "--backend", str(path), "--freeze", flag],
    )
    _main()
    path.unlink()
    output = tmp_path / f"model_backend-my_profile_freeze-{flag}.pt"
    calculator = CarnetCalculator(output)
    assert not calculator.use_reciprocal
    if not freeze:
        assert (
            calculator.model.backbone.layers[0].atomic_moment.path_weight_mode
            == "packed"
        )
    atoms = nacl_atoms(1)
    atoms.calc = CarnetCalculator(reference)
    energy, forces = atoms.get_potential_energy(), atoms.get_forces()
    atoms.calc = calculator
    np.testing.assert_allclose(atoms.get_potential_energy(), energy, atol=2e-6)
    np.testing.assert_allclose(atoms.get_forces(), forces, atol=2e-6)


def test_bessel_first_interval(tmp_path):
    config = dict(nacl_config(), radial_basis_type="bessel")
    model, module = _model(config)
    checkpoint = tmp_path / "bessel.ckpt"
    torch.save(
        {
            "hyper_parameters": dict(module.hparams),
            "state_dict": module.state_dict(),
            "pytorch-lightning_version": lightning.__version__,
        },
        checkpoint,
    )
    with torch.inference_mode():
        artifact = export_frozen(checkpoint)
    assert artifact == tmp_path / "bessel_backend-triton_freeze-yes.pt"
    model.double()
    payload = torch.load(artifact, weights_only=True)
    step = config["r_cut"] / payload["intervals"]
    h = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float64)[:, None]
    r = (step * h[:, 0]).requires_grad_()
    state = payload["state"]
    for i, layer in enumerate(model.backbone.layers):
        moment = layer.atomic_moment
        factors = moment.tp.packed_path_weights(
            moment.radial_mlp.layers[-1].weight
        ).flatten()

        def exact(r):
            return moment.radial_mlp(model.backbone.radial_module(r)) * factors

        a, b, c, d = state[f"backbone.layers.{i}.atomic_moment.coefficients"][
            0
        ].double()
        torch.testing.assert_close(
            a + h * (b + h * (c + h * d)), exact(r), atol=2e-7, rtol=1e-6
        )
        # Reverse-mode per-output derivative at the origin is analytically zero.
        _, slopes = torch.autograd.functional.jvp(exact, r[1:], torch.ones_like(r[1:]))
        expected = torch.cat((torch.zeros_like(slopes[:1]), slopes))
        torch.testing.assert_close(
            (b + h * (2 * c + 3 * h * d)) / step, expected, atol=3e-7, rtol=1e-4
        )


def test_retry_after_partial_write(tmp_path, monkeypatch):
    path = tmp_path / "export.pt"

    def fail(payload, stream):
        stream.write(b"partial")
        raise OSError("injected write failure")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", fail)
        with pytest.raises(OSError):
            _publish({}, path)
    assert list(tmp_path.iterdir()) == []
    _publish({"version": 1}, path)
    with pytest.raises(FileExistsError):
        _publish({"version": 2}, path)
    assert torch.load(path, weights_only=True) == {"version": 1}


def test_frozen_dtype_contract(tmp_path):
    model, module = _model(nacl_config())
    payload = dict(
        hyper_parameters=dict(module.hparams), state_dict=module.state_dict()
    )
    key = next(
        k
        for k in payload["state_dict"]
        if k.startswith("model.readout") and k.endswith("weight")
    )
    checkpoint, artifact = tmp_path / "regular.pt", tmp_path / "frozen.pt"
    original = payload["state_dict"][key]
    payload["state_dict"][key] = original.double().fill_(1.0000000009313226)
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="float32"):
        export_frozen(checkpoint, artifact)
    assert not artifact.exists()
    payload["state_dict"][key] = original
    torch.save(payload, checkpoint)
    # The float64_default fixture sets the default to FP64; the artifact must still be FP32.
    export_frozen(checkpoint, artifact, intervals=4)
    assert torch.load(artifact, weights_only=True)["inference_dtype"] == "float32"
    for device, backend in (("cpu", None), ("cuda", "torch")):
        with pytest.raises(ValueError):
            load_potential_frozen(artifact, device=device, backend=backend)


@pytest.mark.parametrize(
    ("backend", "device"),
    [
        ("torch", "cpu"),
        pytest.param(
            "triton",
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_frozen_reload_preserves_fp32_weights(tmp_path, backend, device):
    model, module = _model(nacl_config())
    checkpoint = tmp_path / "model.ckpt"
    _save_checkpoint(module, checkpoint)
    artifact = export_frozen(checkpoint, backend=backend, intervals=4)
    key, original = next(
        (k, v)
        for k, v in model.state_dict().items()
        if k.startswith("readout") and k.endswith("weight")
    )
    for dtype in (torch.float64, torch.float32):
        torch.set_default_dtype(dtype)
        restored = load_potential_frozen(artifact, device=device)
        assert {p.dtype for p in restored.parameters()} == {torch.float32}
        torch.testing.assert_close(
            restored.state_dict()[key], original.to(device), atol=0, rtol=0
        )


def _model(config):
    model = build_potential(**config).float()
    module = PotentialLightningModule(
        model,
        loss_hparams=dict(
            type="mse", normalize=True, energy_ratio=1.0, forces_ratio=1.0
        ),
        metrics_hparams=dict(type="mae", normalize=True),
        ema_hparams=dict(beta=0.9),
        other_hparams=dict(model=config),
    )

    return model, module


def _save_checkpoint(module, checkpoint):
    torch.save(
        dict(hyper_parameters=dict(module.hparams), state_dict=module.state_dict()),
        checkpoint,
    )
