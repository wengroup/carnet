import torch

from carnet.model.force_stress import compute_forces
from carnet.model.ip import (
    InteratomicPotential,
    InteratomicPotentialCollinear,
    InteratomicPotentialMagnetic,
)


def _make_magnetic_model_kwargs(num_atom_types):
    return dict(
        F=4,
        feature_max_L=1,
        polyadics_max_L=1,
        num_atom_types=num_atom_types,
        r_cut=5.0,
        num_layers=1,
        num_average_neigh=5.0,
        max_degree=2,
        radial_basis_degree=4,
        m_cut=3.8,
        m_radial_basis_degree=4,
        element_bias=False,
    )


# ---------------------------------------------------------------------------
# InteratomicPotentialMagnetic
# ---------------------------------------------------------------------------


def test_InteratomicPotentialMagnetic_output_shape(batched_config_info):
    coords, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = (
        batched_config_info
    )
    n_atoms = int(num_atoms.sum())

    magmom = torch.rand(n_atoms, 3)

    model = InteratomicPotentialMagnetic(**_make_magnetic_model_kwargs(num_atom_types))
    energy, e_atom = model(edge_vector, edge_idx, atom_type, num_atoms, magmom)

    assert energy.shape == (len(num_atoms),)
    assert e_atom.shape == (n_atoms,)


def test_InteratomicPotentialMagnetic_shift_degree0(batched_config_info):
    """With a degree=0 shift (per-element constant) the model runs without error."""
    _, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = batched_config_info
    n_atoms = int(num_atoms.sum())
    # atomic_number must be provided when the model uses one_body_magnetic (shift is 2D)
    atomic_number = atom_type + 1  # map type 0→Z=1, type 1→Z=2

    W = torch.zeros(3, 1)  # degree=0 → shape (max_Z+1, 1); max_Z=2 here
    model = InteratomicPotentialMagnetic(
        **_make_magnetic_model_kwargs(num_atom_types),
        atomic_energy_shift=W,
        atomic_energy_shift_basis_degree=0,
    )
    magmom = torch.rand(n_atoms, 3)
    energy, e_atom = model(
        edge_vector, edge_idx, atom_type, num_atoms, magmom, atomic_number=atomic_number
    )

    assert energy.shape == (len(num_atoms),)
    assert e_atom.shape == (n_atoms,)


def test_InteratomicPotentialMagnetic_shift_degree2(batched_config_info):
    """With a degree=2 shift (Chebyshev expansion) the model runs without error."""
    _, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = batched_config_info
    n_atoms = int(num_atoms.sum())
    atomic_number = atom_type + 1

    W = torch.zeros(3, 3)  # degree=2 → shape (max_Z+1, 3)
    model = InteratomicPotentialMagnetic(
        **_make_magnetic_model_kwargs(num_atom_types),
        atomic_energy_shift=W,
        atomic_energy_shift_basis_degree=2,
    )
    magmom = torch.rand(n_atoms, 3)
    energy, e_atom = model(
        edge_vector, edge_idx, atom_type, num_atoms, magmom, atomic_number=atomic_number
    )

    assert energy.shape == (len(num_atoms),)
    assert e_atom.shape == (n_atoms,)


def test_InteratomicPotentialMagnetic_forces(batched_config_info):
    coords, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = (
        batched_config_info
    )
    n_atoms = int(num_atoms.sum())
    magmom = torch.rand(n_atoms, 3)

    model = InteratomicPotentialMagnetic(**_make_magnetic_model_kwargs(num_atom_types))
    energy, _ = model(edge_vector, edge_idx, atom_type, num_atoms, magmom)
    forces = compute_forces(energy, coords)

    assert forces.shape == (n_atoms, 3)


def test_InteratomicPotentialMagnetic_per_species_m_cut(batched_config_info):
    """A per-atomic-number m_cut tensor: forward + forces run without NaN."""
    coords, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = (
        batched_config_info
    )
    n_atoms = int(num_atoms.sum())
    atomic_number = atom_type + 1  # Z in {1, 2}; max_Z = 2
    magmom = torch.rand(n_atoms, 3)

    kwargs = _make_magnetic_model_kwargs(num_atom_types)
    kwargs["m_cut"] = torch.tensor([1.0, 2.0, 4.0])  # indexed by atomic number
    model = InteratomicPotentialMagnetic(**kwargs)
    energy, e_atom = model(
        edge_vector, edge_idx, atom_type, num_atoms, magmom, atomic_number=atomic_number
    )
    forces = compute_forces(energy, coords)

    assert not energy.isnan().any()
    assert e_atom.shape == (n_atoms,)
    assert forces.shape == (n_atoms, 3)
    assert not forces.isnan().any()


# ---------------------------------------------------------------------------
# InteratomicPotentialCollinear
# ---------------------------------------------------------------------------


def _make_collinear_model_kwargs(num_atom_types):
    return dict(
        F=4,
        feature_max_L=1,
        polyadics_max_L=1,
        num_atom_types=num_atom_types,
        r_cut=5.0,
        num_layers=1,
        num_average_neigh=5.0,
        max_degree=2,
        radial_basis_degree=4,
        m_min=-4.0,
        m_max=4.0,
        m_radial_basis_degree=4,
        element_bias=False,
    )


def test_InteratomicPotentialCollinear_output_shape(batched_config_info):
    _, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = batched_config_info
    n_atoms = int(num_atoms.sum())

    magmom = torch.rand(n_atoms) * 4 - 2  # scalar moments in [-2, 2]

    model = InteratomicPotentialCollinear(
        **_make_collinear_model_kwargs(num_atom_types)
    )
    energy, e_atom = model(edge_vector, edge_idx, atom_type, num_atoms, magmom)

    assert energy.shape == (len(num_atoms),)
    assert e_atom.shape == (n_atoms,)


def test_InteratomicPotentialCollinear_shift_degree0(batched_config_info):
    """Collinear model with degree=0 shift (per-element constant)."""
    _, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = batched_config_info
    n_atoms = int(num_atoms.sum())
    atomic_number = atom_type + 1  # map type 0→Z=1, type 1→Z=2

    W = torch.zeros(3, 1)  # degree=0; max_Z=2
    model = InteratomicPotentialCollinear(
        **_make_collinear_model_kwargs(num_atom_types),
        atomic_energy_shift=W,
        atomic_energy_shift_basis_degree=0,
    )
    magmom = torch.rand(n_atoms) * 4 - 2
    energy, e_atom = model(
        edge_vector, edge_idx, atom_type, num_atoms, magmom, atomic_number=atomic_number
    )

    assert energy.shape == (len(num_atoms),)
    assert e_atom.shape == (n_atoms,)


def test_InteratomicPotentialCollinear_abs_not_norm(batched_config_info):
    """Collinear magmom is 1D; the shift must use abs(m), not norm(m).

    If the bug were present (using norm on a 1D tensor), the result would be a
    single scalar applied to all atoms identically. With abs(), per-atom magnitudes
    differ, so atoms with different |m| get different shift contributions.
    We verify that with a non-trivial degree=1 shift, different atoms indeed get
    different per-atom energies when their |m| values differ.
    """
    _, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = batched_config_info
    n_atoms = int(num_atoms.sum())
    atomic_number = atom_type + 1

    # Non-trivial W: T1 coefficient non-zero so energy depends on |m|
    W = torch.zeros(3, 2)  # degree=1; max_Z=2
    W[:, 1] = 1.0  # W[z, 1] * T1(|m| / m_max) differs between atoms

    model = InteratomicPotentialCollinear(
        **_make_collinear_model_kwargs(num_atom_types),
        atomic_energy_shift=W,
        atomic_energy_shift_basis_degree=1,
    )
    # Zero MLP weights so e_atom comes purely from the shift
    for p in model.parameters():
        p.data.zero_()

    # Give atoms distinct |m| values so per-atom shifts are distinct
    magmom = torch.linspace(-3.0, 3.0, n_atoms)
    _, e_atom = model(
        edge_vector, edge_idx, atom_type, num_atoms, magmom, atomic_number=atomic_number
    )

    # With distinct |m| and a non-zero T1 coefficient, not all per-atom energies
    # should be equal. If abs() were replaced by norm() they'd all be equal (same scalar).
    assert not torch.allclose(e_atom, e_atom[0].expand_as(e_atom))


def test_InteratomicPotentialCollinear_per_species_bounds(batched_config_info):
    """Per-atomic-number m_min/m_max tensors: forward runs without NaN."""
    _, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = batched_config_info
    n_atoms = int(num_atoms.sum())
    atomic_number = atom_type + 1  # Z in {1, 2}; max_Z = 2
    magmom = torch.rand(n_atoms) * 4 - 2

    kwargs = _make_collinear_model_kwargs(num_atom_types)
    kwargs["m_min"] = torch.tensor([-1.0, -2.0, -4.0])  # indexed by atomic number
    kwargs["m_max"] = torch.tensor([1.0, 2.0, 4.0])
    model = InteratomicPotentialCollinear(**kwargs)
    energy, e_atom = model(
        edge_vector, edge_idx, atom_type, num_atoms, magmom, atomic_number=atomic_number
    )

    assert not energy.isnan().any()
    assert e_atom.shape == (n_atoms,)


# ---------------------------------------------------------------------------
# InteratomicPotential (non-magnetic, existing)
# ---------------------------------------------------------------------------


def test_InteratomicPotential(batched_config_info):
    (
        coords,
        atom_type,
        edge_vector,
        edge_idx,
        num_atoms,
        num_atom_types,
    ) = batched_config_info

    F = 5
    max_L = 4

    model = InteratomicPotential(
        F=F,
        feature_max_L=max_L,
        polyadics_max_L=max_L,
        num_atom_types=num_atom_types,
        r_cut=5.0,
        num_layers=2,
        num_average_neigh=1.0,
    )

    energy, e_atom = model(edge_vector, edge_idx, atom_type, num_atoms)

    assert e_atom.shape == (num_atoms.sum(),)

    forces = compute_forces(energy, coords)
    assert forces.shape == (num_atoms.sum(), 3)
    assert torch.allclose(forces[:4], forces[4:])
