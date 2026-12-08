"""Compare compact GPU energies, derivatives, and parameter gradients against full-storage FP64 references."""

import json

import pytest
import torch
from torch_geometric.loader import DataLoader

from carnet.data.data import get_edge_vec_batch
from carnet.legacy.ip import InteratomicPotential as FullIP
from carnet.model.force_stress import apply_strain, compute_forces_stress
from carnet.model.ip import build_potential
from tests.nacl import nacl_config, nacl_data

pytestmark = pytest.mark.usefixtures("float64_default")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("backend", ["triton", "tilelang"])
@pytest.mark.parametrize(
    "layers, strategy, mode",
    [
        (2, "fused", "none"),
        (3, "fused", "none"),
        (2, "fused_harmonic", "none"),
        (2, "so2", "none"),
        (2, "fused", "parity"),
    ],
)
@pytest.mark.usefixtures("legacy_couplings")
def test_gpu_acceptance(backend, layers, strategy, mode, record_property):
    pytest.importorskip(backend)
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(17)
    config = nacl_config(F=128, layers=layers)
    if mode == "parity":
        config["tp_path_polar_only"] = False
    # Near-equilibrium forces cancel enough to obscure FP32 equivalence.
    data = next(
        iter(DataLoader([nacl_data(repeat=3, displacement=0.2)], batch_size=1))
    ).cuda()
    full = FullIP(**config, z2_sym_mode=mode).cuda()
    dense = build_potential(
        mode="no_parity" if mode == "none" else mode,
        **config,
        edge_strategy="dense",
        atom_strategy="dense",
    ).cuda()
    fused = build_potential(
        mode="no_parity" if mode == "none" else mode,
        **config,
        edge_strategy=strategy,
        atom_strategy="fused",
        backend=backend,
    ).cuda()
    for model in (dense, fused):
        model.load_state_dict(full.state_dict(), strict=True)
    # Promote identical float32 weights and geometry, not independently sampled inputs.
    # Build reference coefficients natively in float64, then load the shared weights.
    torch.set_default_dtype(torch.float64)
    oracle_model = FullIP(**config, z2_sym_mode=mode).cuda()
    oracle_model.load_state_dict(full.state_dict(), strict=True)
    oracle_data = data.clone()
    for key, value in oracle_data:
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            oracle_data[key] = value.double()
    oracle = _outputs(oracle_model, oracle_data)
    dense64 = build_potential(
        mode="no_parity" if mode == "none" else mode,
        **config,
        edge_strategy="dense",
        atom_strategy="dense",
    ).cuda()
    torch.set_default_dtype(torch.float32)
    dense64.load_state_dict(full.state_dict(), strict=True)
    exact = _outputs(dense64, oracle_data)
    for actual, expected in zip(exact, oracle):
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    metrics = {}
    for name, model in (("dense", dense), (backend, fused)):
        actual = _outputs(model, data)
        metrics[name] = {}
        for property_name, value, reference in zip(
            ("energy", "forces", "stress", "parameter_gradients"), actual, oracle
        ):
            assert torch.isfinite(value).all()
            error = value.double() - reference
            relative_l2 = (error.norm() / reference.norm().clamp_min(1e-12)).item()
            relative_peak = (
                error.abs().max() / reference.abs().max().clamp_min(1e-12)
            ).item()
            metrics[name][property_name] = dict(
                relative_l2=relative_l2, relative_peak=relative_peak
            )
            assert max(relative_l2, relative_peak) < 1e-4, (
                name,
                property_name,
                metrics[name][property_name],
            )
    record_property("errors", json.dumps(metrics))
    print(
        json.dumps(
            dict(backend=backend, layers=layers, mode=mode, atoms=216, errors=metrics)
        )
    )


def _outputs(model, batch):
    pos = batch.pos.detach().clone().requires_grad_()
    cell = batch.cell.reshape(-1, 3, 3)
    strain, strained_pos, strained_cell = apply_strain(pos, cell, batch.batch)
    vec = get_edge_vec_batch(
        strained_pos, batch.shift_vector, strained_cell, batch.edge_index, batch.batch
    )
    energy, _ = model(
        vec,
        batch.edge_index,
        batch.atom_type,
        batch.num_atoms,
        batch.batch,
    )
    forces, stress = compute_forces_stress(
        energy, strained_pos, strained_cell, strain, training=True
    )
    loss = (
        (energy / batch.num_atoms).square().mean()
        + forces.square().mean()
        + stress.square().mean()
    )
    params = dict(sorted(model.named_parameters()))
    grads = torch.autograd.grad(loss, tuple(params.values()), allow_unused=True)
    assert all(gradient is not None for gradient in grads)
    flat = torch.cat([gradient.flatten() for gradient in grads])

    return tuple(value.detach().double() for value in (energy, forces, stress, flat))
