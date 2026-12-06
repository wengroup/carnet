"""Frozen radial interpolation and artifact publication regressions."""

from functools import partial

import lightning
import pytest
import torch
from torch_geometric.data import Batch

from carnet.model.frozen import _publish, export_frozen, load_potential_frozen
from carnet.model.ip import build_potential
from carnet.module.reciprocal import ReciprocalEdges
from carnet.training.pl_ip import PotentialLightningModule
from tests.integration.test_acceptance import _config, _data

pytestmark = pytest.mark.usefixtures("float64_default")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", ["parity", "collinear", "noncollinear"])
def test_frozen_derivatives(tmp_path, mode):
    device = "cuda"
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(17)
    config = dict(_config(), mode=mode, tp_path_polar_only=False)
    magnetic = mode != "parity"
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
    torch.save(
        dict(hyper_parameters=dict(module.hparams), state_dict=module.state_dict()),
        checkpoint,
    )
    export_frozen(checkpoint, artifact)
    frozen = load_potential_frozen(artifact, device=device)
    batch = Batch.from_data_list([_data(1, displacement=0.15)])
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


def test_bessel_first_interval(tmp_path):
    config = dict(_config(), radial_basis_type="bessel")
    model, module = _model(config)
    checkpoint = tmp_path / "bessel.ckpt"
    artifact = tmp_path / "bessel.pt"
    torch.save(
        {
            "hyper_parameters": dict(module.hparams),
            "state_dict": module.state_dict(),
            "pytorch-lightning_version": lightning.__version__,
        },
        checkpoint,
    )
    with torch.inference_mode():
        export_frozen(checkpoint, artifact)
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
    model, module = _model(_config())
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
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        export_frozen(checkpoint, artifact, intervals=4)
        assert torch.load(artifact, weights_only=True)["inference_dtype"] == "float32"
        for device, preset in (("cpu", None), ("cuda", "torch")):
            with pytest.raises(ValueError):
                load_potential_frozen(artifact, device=device, execution_preset=preset)
        if not torch.cuda.is_available():
            return
        for dtype in (torch.float64, torch.float32):
            torch.set_default_dtype(dtype)
            restored = load_potential_frozen(artifact)
            assert {p.dtype for p in restored.parameters()} == {torch.float32}
            torch.testing.assert_close(
                restored.state_dict()[key.removeprefix("model.")],
                original.to(restored.state_dict()[key.removeprefix("model.")].device),
                atol=0,
                rtol=0,
            )
    finally:
        torch.set_default_dtype(previous)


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
