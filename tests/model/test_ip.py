import torch

from carnet.legacy.ip import (
    InteratomicPotential,
    InteratomicPotentialCollinear,
    InteratomicPotentialMagnetic,
)
from carnet.model.force_stress import compute_forces


def _make_magnetic_model_kwargs(num_atom_types):
    return dict(
        F=4,
        feature_max_L=1,
        polyadics_max_L=1,
        atomic_numbers=list(range(1, num_atom_types + 1)),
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


def test_InteratomicPotentialMagnetic_routes_each_graph_to_its_prediction_head(
    batched_config_info,
):
    _, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = batched_config_info
    n_atoms = int(num_atoms.sum())
    kwargs = _make_magnetic_model_kwargs(num_atom_types)
    kwargs.update(element_bias=True, num_prediction_heads=2)
    model = InteratomicPotentialMagnetic(**kwargs)
    magmom = torch.rand(n_atoms, 3)
    head = torch.arange(len(num_atoms)) % 2

    energy_base, e_atom_base = model(
        edge_vector,
        edge_idx,
        atom_type,
        num_atoms,
        magmom,
        prediction_head=torch.zeros_like(head),
    )
    with torch.no_grad():
        model.prediction_heads[0].element_bias.add_(1.0)
    energy, e_atom = model(
        edge_vector,
        edge_idx,
        atom_type,
        num_atoms,
        magmom,
        prediction_head=head,
    )

    torch.testing.assert_close(energy, energy_base + head * num_atoms)
    torch.testing.assert_close(
        e_atom, e_atom_base + torch.repeat_interleave(head, num_atoms)
    )


def test_InteratomicPotentialMagnetic_shift_degree0(batched_config_info):
    """With a degree=0 shift (per-element constant) the model runs without error."""
    _, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = batched_config_info
    n_atoms = int(num_atoms.sum())

    W = torch.zeros(3, 1)  # degree=0 → shape (max_Z+1, 1); max_Z=2 here
    model = InteratomicPotentialMagnetic(
        **_make_magnetic_model_kwargs(num_atom_types),
        atomic_energy_shift=W,
        atomic_energy_shift_basis_degree=0,
    )
    magmom = torch.rand(n_atoms, 3)
    energy, e_atom = model(edge_vector, edge_idx, atom_type, num_atoms, magmom)

    assert energy.shape == (len(num_atoms),)
    assert e_atom.shape == (n_atoms,)


def test_InteratomicPotentialMagnetic_shift_degree2(batched_config_info):
    """With a degree=2 shift (Chebyshev expansion) the model runs without error."""
    _, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = batched_config_info
    n_atoms = int(num_atoms.sum())

    W = torch.zeros(3, 3)  # degree=2 → shape (max_Z+1, 3)
    model = InteratomicPotentialMagnetic(
        **_make_magnetic_model_kwargs(num_atom_types),
        atomic_energy_shift=W,
        atomic_energy_shift_basis_degree=2,
    )
    magmom = torch.rand(n_atoms, 3)
    energy, e_atom = model(edge_vector, edge_idx, atom_type, num_atoms, magmom)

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
    magmom = torch.rand(n_atoms, 3)

    kwargs = _make_magnetic_model_kwargs(num_atom_types)
    kwargs["m_cut"] = torch.tensor([1.0, 2.0, 4.0])  # indexed by atomic number
    model = InteratomicPotentialMagnetic(**kwargs)
    energy, e_atom = model(edge_vector, edge_idx, atom_type, num_atoms, magmom)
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
        atomic_numbers=list(range(1, num_atom_types + 1)),
        r_cut=5.0,
        num_layers=2,
        num_average_neigh=5.0,
        max_degree=2,
        radial_basis_degree=4,
        m_cut=4.0,
        magmom_scale=torch.tensor(1.5),
        m_radial_basis_degree=4,
        tp_path_polar_only=True,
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

    W = torch.zeros(3, 1)  # degree=0; max_Z=2
    model = InteratomicPotentialCollinear(
        **_make_collinear_model_kwargs(num_atom_types),
        atomic_energy_shift=W,
        atomic_energy_shift_basis_degree=0,
    )
    magmom = torch.rand(n_atoms) * 4 - 2
    energy, e_atom = model(edge_vector, edge_idx, atom_type, num_atoms, magmom)

    assert energy.shape == (len(num_atoms),)
    assert e_atom.shape == (n_atoms,)


def test_InteratomicPotentialCollinear_one_body_in_m_squared(batched_config_info):
    """The one-body shift is expanded per atom in (m / m_cut)^2.

    With zero network weights and W[z, 1] = 1, each atom's energy is
    T_1((m / m_cut)^2) = (m / m_cut)^2.
    """
    _, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = batched_config_info
    n_atoms = int(num_atoms.sum())

    W = torch.zeros(3, 2)  # degree=1; max_Z=2
    W[:, 1] = 1.0

    model = InteratomicPotentialCollinear(
        **_make_collinear_model_kwargs(num_atom_types),
        atomic_energy_shift=W,
        atomic_energy_shift_basis_degree=1,
    )
    for p in model.parameters():
        p.data.zero_()

    magmom = torch.linspace(-3.0, 3.0, n_atoms)
    _, e_atom = model(edge_vector, edge_idx, atom_type, num_atoms, magmom)

    torch.testing.assert_close(e_atom, (magmom / 4.0) ** 2)


def test_InteratomicPotentialCollinear_per_species_cutoff_and_scale(
    batched_config_info,
):
    """Per-atomic-number m_cut and magmom_scale tensors: forward runs without NaN."""
    _, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = batched_config_info
    n_atoms = int(num_atoms.sum())
    magmom = torch.rand(n_atoms) * 4 - 2

    kwargs = _make_collinear_model_kwargs(num_atom_types)
    kwargs["m_cut"] = torch.tensor([1.0, 2.0, 4.0])  # indexed by atomic number
    kwargs["magmom_scale"] = torch.tensor([1.0, 0.5, 2.0])
    kwargs["magnetic_basis_weight_mode"] = "species_scale"
    model = InteratomicPotentialCollinear(**kwargs)
    energy, e_atom = model(edge_vector, edge_idx, atom_type, num_atoms, magmom)

    assert not energy.isnan().any()
    assert e_atom.shape == (n_atoms,)


def _collinear_energy_and_grads(model, edge_vector, edge_idx, atom_type, magmom):
    """Energy and its gradients w.r.t. the edge vectors and the moments."""
    edge_vector = edge_vector.detach().clone().requires_grad_(True)
    magmom = magmom.detach().clone().requires_grad_(True)
    num_atoms = torch.tensor([len(atom_type)])
    energy, _ = model(edge_vector, edge_idx, atom_type, num_atoms, magmom)
    d_edge, d_magmom = torch.autograd.grad(energy.sum(), [edge_vector, magmom])

    return energy.detach(), d_edge, d_magmom


def _make_collinear_symmetry_model(num_atom_types):
    torch.manual_seed(0)
    model = InteratomicPotentialCollinear(
        **_make_collinear_model_kwargs(num_atom_types)
    )

    return model.double()


def test_InteratomicPotentialCollinear_time_reversal(config_info):
    """E and positional derivatives are even, magnetic forces odd, under m -> -m."""
    _, atom_type, edge_vector, edge_idx, _, num_atom_types = config_info
    model = _make_collinear_symmetry_model(num_atom_types)
    ev = edge_vector.detach().double()
    magmom = torch.tensor([2.0, -1.5, 0.3, -2.2], dtype=torch.float64)

    e, d_edge, d_m = _collinear_energy_and_grads(model, ev, edge_idx, atom_type, magmom)
    e_tr, d_edge_tr, d_m_tr = _collinear_energy_and_grads(
        model, ev, edge_idx, atom_type, -magmom
    )

    torch.testing.assert_close(e_tr, e)
    torch.testing.assert_close(d_edge_tr, d_edge)
    torch.testing.assert_close(d_m_tr, -d_m)


def test_InteratomicPotentialCollinear_smooth_at_zero_moment(config_info):
    """The magnetic force is continuous as one moment crosses zero."""
    _, atom_type, edge_vector, edge_idx, _, num_atom_types = config_info
    model = _make_collinear_symmetry_model(num_atom_types)
    ev = edge_vector.detach().double()

    grads = []
    for t in [1e-7, -1e-7]:
        magmom = torch.tensor([t, -1.5, 0.3, -2.2], dtype=torch.float64)
        _, _, d_m = _collinear_energy_and_grads(model, ev, edge_idx, atom_type, magmom)
        grads.append(d_m[0])

    # A kink would make the two one-sided slopes differ by ~|dE/dm| (~1e-4 at init).
    torch.testing.assert_close(grads[0], grads[1], atol=1e-9, rtol=0)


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
        atomic_numbers=list(range(1, num_atom_types + 1)),
        r_cut=5.0,
        num_layers=2,
        num_average_neigh=1.0,
    )

    energy, e_atom = model(edge_vector, edge_idx, atom_type, num_atoms)

    assert e_atom.shape == (num_atoms.sum(),)

    forces = compute_forces(energy, coords)
    assert forces.shape == (num_atoms.sum(), 3)
    assert torch.allclose(forces[:4], forces[4:])


def test_species_map_zbl_and_elemental_shift():
    """Unsorted input elements select the same physical rows in readout and ZBL."""
    from carnet.ext.lammps.mliap import LAMMPS_MLIAP_CarNet

    numbers = torch.tensor([26, 6])
    shift = torch.arange(27, dtype=torch.get_default_dtype())
    model = InteratomicPotential(
        F=2,
        feature_max_L=0,
        polyadics_max_L=0,
        atomic_numbers=[26, 6],
        r_cut=4.0,
        num_layers=1,
        num_average_neigh=1,
        use_zbl=True,
        atomic_energy_shift=shift,
    )
    model.r_cut = 4.0
    assert LAMMPS_MLIAP_CarNet(model).element_types == ["C", "Fe"]
    types = model.species_map.to_atom_type(numbers)
    assert types.tolist() == [1, 0]
    assert model.readout.atomic_shift.tolist() == [6, 26]
    for p in model.readout.parameters():
        p.data.zero_()
    idx = torch.tensor([[0, 1], [1, 0]])
    vec = torch.tensor([[1.0, 0, 0], [-1.0, 0, 0]])
    _, atomic_energy = model(vec, idx, types, torch.tensor([2]))
    torch.testing.assert_close(
        atomic_energy, model.zbl(vec, idx, numbers) + shift[numbers]
    )
