import pytest
import torch

from carnet.model.force_stress import (
    apply_strain,
    apply_strain_single_config,
    compute_forces,
    compute_forces_magnetic_forces,
    compute_forces_stress_magnetic_forces,
    compute_forces_stress_magnetic_forces_single_config,
    compute_magnetic_forces,
)


def test_compute_magnetic_forces():
    magmom = torch.tensor([[1.0, -2.0, 0.5], [0.2, 0.3, -0.4]], requires_grad=True)
    energy = (3.0 * magmom * magmom).sum().reshape(1)

    magnetic_forces = compute_magnetic_forces(energy, magmom)

    assert torch.allclose(magnetic_forces, -6.0 * magmom)


def test_force_and_magnetic_force_helpers_match_analytic_gradients():
    coords = torch.tensor([[0.1, -0.2, 0.3], [1.0, 0.5, -0.4]], requires_grad=True)
    energy = (coords * coords).sum().reshape(1)

    forces = compute_forces(energy, coords)

    assert torch.allclose(forces, -2.0 * coords)

    coords = torch.tensor([[0.1, -0.2, 0.3], [1.0, 0.5, -0.4]], requires_grad=True)
    magmom = torch.tensor([[1.0, -2.0, 0.5], [0.2, 0.3, -0.4]], requires_grad=True)
    energy = ((coords * coords).sum() + 3.0 * (magmom * magmom).sum()).reshape(1)

    forces_both, magnetic_forces = compute_forces_magnetic_forces(
        energy, coords, magmom
    )

    assert torch.allclose(forces_both, -2.0 * coords)
    assert torch.allclose(magnetic_forces, -6.0 * magmom)


@pytest.mark.parametrize(
    ("derivatives", "batched"),
    [
        (compute_forces_stress_magnetic_forces, True),
        (compute_forces_stress_magnetic_forces_single_config, False),
    ],
)
def test_force_stress_magnetic_derivatives(derivatives, batched):
    coords = torch.tensor([[0.1, -0.2, 0.3], [1.0, 0.5, -0.4]], requires_grad=True)
    magmom = torch.tensor([[1.0, -2.0, 0.5], [0.2, 0.3, -0.4]], requires_grad=True)
    cell = 2 * torch.eye(3)
    if batched:
        batch = torch.zeros(len(coords), dtype=torch.long)
        strain, strained_coords, strained_cell = apply_strain(
            coords, cell.unsqueeze(0), batch
        )
    else:
        strain, strained_coords, strained_cell = apply_strain_single_config(
            coords, cell
        )
    energy = (
        (strained_coords * strained_coords).sum() + 3.0 * (magmom * magmom).sum()
    ).reshape(1)

    forces, stress, magnetic_forces = derivatives(
        energy,
        strained_coords,
        magmom,
        strained_cell,
        strain,
    )
    # For E = sum_i |r_i|^2, dE/d(strain) = 2 sum_i r_i r_i^T.
    expected = 2 * coords.T @ coords / 8
    if batched:
        expected = expected.unsqueeze(0)
    assert stress.shape == expected.shape
    assert torch.allclose(stress, expected)
    assert torch.allclose(forces, -2.0 * coords)
    assert torch.allclose(magnetic_forces, -6.0 * magmom)
