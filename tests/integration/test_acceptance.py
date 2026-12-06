"""Nonmagnetic compact GPU acceptance and the training/checkpoint/ASE workflow.

Synthetic NaCl inputs test implementation equivalence and integration, not the
physical accuracy of a trained potential. GPU candidates always use float32;
float64 is restricted to the full-storage and compact dense PyTorch references.
"""

import json
from functools import partial

import numpy as np
import pytest
import torch
from ase import Atoms, units
from ase.build import bulk
from ase.calculators.calculator import PropertyNotImplementedError
from ase.md.verlet import VelocityVerlet
from lightning import Trainer
from torch_geometric.loader import DataLoader

from carnet.data.data import Config, get_edge_vec_batch
from carnet.data.species import SpeciesMap
from carnet.ext.ase.calculator import CarnetCalculator
from carnet.legacy.ip import InteratomicPotential as FullIP
from carnet.model.force_stress import apply_strain, compute_forces_stress
from carnet.model.frozen import export_frozen, load_potential_frozen
from carnet.model.ip import build_potential
from carnet.module.reciprocal import ReciprocalEdges
from carnet.training.pl_ip import PotentialLightningModule
from carnet.training.utils import load_potential_checkpoint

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
def test_gpu_acceptance(backend, layers, strategy, mode, record_property):
    pytest.importorskip(backend)
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(17)
    config = _config(F=128, layers=layers)
    if mode == "parity":
        config["tp_path_polar_only"] = False
    # Near-equilibrium forces cancel enough to obscure FP32 equivalence.
    data = next(
        iter(DataLoader([_data(repeat=3, displacement=0.2)], batch_size=1))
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


@pytest.mark.parametrize(
    "backend, strategy",
    [
        ("dense", "dense"),
        ("triton", "fused"),
        ("tilelang", "fused"),
        ("triton", "so2"),
        ("tilelang", "so2"),
    ],
)
def test_training_checkpoint_ase(tmp_path, backend, strategy):
    device = "cpu" if backend == "dense" else "cuda"
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        pytest.importorskip(backend)
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(23)
    config = _config()
    if backend != "dense":
        config.update(edge_strategy=strategy, atom_strategy="fused", backend=backend)
    model = build_potential(**config)
    initial = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }
    module = PotentialLightningModule(
        model,
        loss_hparams=dict(
            type="mse",
            normalize=True,
            energy_ratio=1.0,
            forces_ratio=1.0,
            stress_ratio=1.0,
        ),
        metrics_hparams=dict(type="mae", normalize=True),
        ema_hparams=dict(beta=0.9, update_after_step=0, update_every=1),
        optimizer_hparams=dict(class_path="torch.optim.AdamW", init_args=dict(lr=1e-4)),
        other_hparams=dict(model=config, data=dict(r_cut=6.0, atomic_number=[11, 17])),
    )
    loader = DataLoader([_data(repeat=2)], batch_size=1)
    trainer = Trainer(
        accelerator="cpu" if device == "cpu" else "gpu",
        devices=1,
        max_steps=3,
        max_epochs=3,
        limit_val_batches=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
        num_sanity_val_steps=0,
    )
    trainer.fit(module, train_dataloaders=loader)
    assert trainer.global_step == 3
    assert any(
        not torch.equal(parameter.detach().cpu(), initial[name])
        for name, parameter in model.named_parameters()
    )
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    checkpoint = tmp_path / "compact.ckpt"
    trainer.save_checkpoint(checkpoint)
    restored = load_potential_checkpoint(checkpoint, map_location=device)
    restored.eval()
    batch = next(iter(loader)).to(device)
    # Lightning releases its GPU placement when fit returns.
    module.to(device).eval()
    before = module(batch.clone())[:3]
    after = restored(batch.clone())[:3]
    for actual, expected in zip(after, before):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    if backend == "triton" and strategy == "fused":
        artifact = tmp_path / "frozen.pt"
        with torch.inference_mode():
            export_frozen(checkpoint, artifact, weights="ema")
        with torch.inference_mode():
            frozen = load_potential_frozen(artifact, device=device)
        reciprocal = ReciprocalEdges.from_graph(
            batch.edge_index, batch.shift_vector.long()
        )
        expected = restored._forward(
            batch.clone(), partial(restored.ema, reciprocal=reciprocal)
        )[:3]
        predicted = restored._forward(
            batch.clone(), partial(frozen, reciprocal=reciprocal)
        )[:3]
        for actual, reference in zip(predicted, expected):
            torch.testing.assert_close(actual, reference, rtol=3e-5, atol=2e-6)

        atoms = _atoms(repeat=2)
        atoms.calc = CarnetCalculator(
            artifact,
            device=device,
            execution_preset="rtx5090-triton-frozen",
        )
        for actual, reference in zip(
            (
                atoms.get_potential_energy(),
                atoms.get_forces(),
                atoms.get_stress(voigt=False),
            ),
            expected,
            strict=True,
        ):
            np.testing.assert_allclose(
                actual,
                reference.detach().cpu().numpy().squeeze(),
                rtol=1e-4,
                atol=1e-5,
            )

    for use_ema in (False, True):
        expected = restored.forward_ema(batch.clone())[:3] if use_ema else after
        atoms = _atoms(repeat=2)
        atoms.calc = CarnetCalculator(checkpoint, use_ema_params=use_ema, device=device)
        values = (
            atoms.get_potential_energy(),
            atoms.get_forces(),
            atoms.get_stress(voigt=False),
        )
        for actual, reference in zip(values, expected):
            np.testing.assert_allclose(
                actual, reference.detach().cpu().numpy().squeeze(), rtol=1e-4, atol=1e-5
            )
    if backend == "dense":
        cluster = Atoms(
            "Na2", positions=[[0, 0, 0], [2.5, 0, 0]], calculator=atoms.calc
        )
        energy = cluster.get_potential_energy()
        forces = cluster.get_forces()
        with pytest.raises(PropertyNotImplementedError):
            cluster.get_stress()
        cluster.set_cell([8, 8, 8])
        assert np.isfinite(cluster.get_stress()).all()
        np.testing.assert_allclose(cluster.get_potential_energy(), energy)
        np.testing.assert_allclose(cluster.get_forces(), forces)

        isolated_na = Atoms("Na", calculator=atoms.calc)
        cluster.positions[1, 0] = config["r_cut"] + 0.1
        np.testing.assert_allclose(
            cluster.get_potential_energy(),
            2 * isolated_na.get_potential_energy(),
            rtol=1e-6,
            atol=1e-7,
        )
        np.testing.assert_array_equal(cluster.get_forces(), np.zeros((2, 3)))
    # Exercise repeated ASE neighbor rebuilding and force evaluation, not physical accuracy.
    atoms.set_velocities(np.zeros((len(atoms), 3)))
    VelocityVerlet(atoms, timestep=0.1 * units.fs).run(2)
    assert np.isfinite(atoms.positions).all()
    assert np.isfinite(atoms.get_forces()).all()
    assert np.isfinite(atoms.get_stress()).all()


def _config(F=16, layers=2):
    return dict(
        F=F,
        feature_max_L=2,
        polyadics_max_L=2,
        atomic_numbers=[11, 17],
        r_cut=6.0,
        num_layers=layers,
        num_average_neigh=32.0,
        max_degree=3,
        radial_mlp_hidden_layers=[F, F],
        output_mlp_hidden_layers=[F, F],
        tp_path_polar_only=True,
        use_zbl=True,
    )


def _atoms(repeat, displacement=0.05):
    atoms = bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat((repeat,) * 3)
    atoms.positions += np.random.default_rng(0).normal(
        scale=displacement, size=atoms.positions.shape
    )

    return atoms


def _data(repeat, displacement=0.05):
    data = Config.from_ase(_atoms(repeat, displacement), r_cut=6.0)
    data.atom_type = SpeciesMap([11, 17]).to_atom_type(data.atomic_number)
    # Synthetic labels solely exercise all training losses.
    data.y = dict(
        energy=torch.zeros(1),
        forces=torch.zeros_like(data.pos),
        stress=torch.zeros(3, 3),
        has_stress_label=torch.tensor([True]),
    )

    return data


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
