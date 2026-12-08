"""ASE calculator predictions, cell handling, and molecular dynamics with trained potentials."""

from functools import partial

import numpy as np
import pytest
import torch
from ase import Atoms, units
from ase.calculators.calculator import PropertyNotImplementedError
from ase.md.verlet import VelocityVerlet
from tests.nacl import nacl_atoms

from carnet.ext.ase.calculator import CarnetCalculator
from carnet.inference.export import export_frozen, load_potential_frozen
from carnet.module.reciprocal import ReciprocalEdges

ALL_BACKENDS = pytest.mark.parametrize(
    "trained_potential",
    [
        ("dense", "dense"),
        ("triton", "fused"),
        ("tilelang", "fused"),
        ("triton", "so2"),
        ("tilelang", "so2"),
    ],
    indirect=True,
    scope="module",
)


@ALL_BACKENDS
def test_checkpoint_energy_forces_stress(trained_potential):
    run = trained_potential
    before = run.before
    restored, batch = run.restored, run.batch
    checkpoint, device = run.checkpoint, run.device
    after = restored(batch.clone())[:3]
    for actual, expected in zip(after, before):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    for use_ema in (False, True):
        expected = restored.forward_ema(batch.clone())[:3] if use_ema else after
        atoms = nacl_atoms(repeat=2)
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


@pytest.mark.parametrize(
    "trained_potential", [("triton", "fused")], indirect=True, scope="module"
)
def test_frozen_ema_energy_forces_stress(trained_potential, tmp_path):
    restored, batch = trained_potential.restored, trained_potential.batch
    checkpoint, device = trained_potential.checkpoint, trained_potential.device
    artifact = tmp_path / "frozen.pt"
    with torch.inference_mode():
        export_frozen(checkpoint, artifact, weights="ema")
    with torch.inference_mode():
        frozen = load_potential_frozen(artifact, device=device)
    reciprocal = ReciprocalEdges.from_graph(batch.edge_index, batch.shift_vector.long())
    expected = restored._forward(
        batch.clone(), partial(restored.ema, reciprocal=reciprocal)
    )[:3]
    predicted = restored._forward(
        batch.clone(), partial(frozen, reciprocal=reciprocal)
    )[:3]
    for actual, reference in zip(predicted, expected):
        torch.testing.assert_close(actual, reference, rtol=3e-5, atol=2e-6)

    atoms = nacl_atoms(repeat=2)
    atoms.calc = CarnetCalculator(
        artifact,
        device=device,
        backend="triton",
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


@pytest.mark.parametrize(
    "trained_potential", [("dense", "dense")], indirect=True, scope="module"
)
def test_cluster_volume_and_cutoff(trained_potential):
    calculator = CarnetCalculator(
        trained_potential.checkpoint, use_ema_params=True, device="cpu"
    )
    cluster = Atoms("Na2", positions=[[0, 0, 0], [2.5, 0, 0]], calculator=calculator)
    energy = cluster.get_potential_energy()
    forces = cluster.get_forces()
    with pytest.raises(PropertyNotImplementedError):
        cluster.get_stress()
    cluster.set_cell([8, 8, 8])
    assert np.isfinite(cluster.get_stress()).all()
    np.testing.assert_allclose(cluster.get_potential_energy(), energy)
    np.testing.assert_allclose(cluster.get_forces(), forces)

    isolated_na = Atoms("Na", calculator=calculator)
    cluster.positions[1, 0] = trained_potential.r_cut + 0.1
    np.testing.assert_allclose(
        cluster.get_potential_energy(),
        2 * isolated_na.get_potential_energy(),
        rtol=1e-6,
        atol=1e-7,
    )
    np.testing.assert_array_equal(cluster.get_forces(), np.zeros((2, 3)))


@ALL_BACKENDS
def test_md_rebuilds_neighbors(trained_potential):
    atoms = nacl_atoms(repeat=2)
    atoms.calc = CarnetCalculator(
        trained_potential.checkpoint,
        use_ema_params=True,
        device=trained_potential.device,
    )
    # Exercise repeated ASE neighbor rebuilding and force evaluation, not physical accuracy.
    atoms.set_velocities(np.zeros((len(atoms), 3)))
    VelocityVerlet(atoms, timestep=0.1 * units.fs).run(2)
    assert np.isfinite(atoms.positions).all()
    assert np.isfinite(atoms.get_forces()).all()
    assert np.isfinite(atoms.get_stress()).all()
