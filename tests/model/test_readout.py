import pytest
import torch

from carnet.model.readout import (
    AtomicTensor,
    OneBodyMagneticEnergy,
    StructureScalar,
    StructureScalarMagnetic,
    StructureTensor,
)

# ---------------------------------------------------------------------------
# OneBodyMagneticEnergy
# ---------------------------------------------------------------------------


def test_OneBodyMagneticEnergy_wrong_W_shape_raises():
    """W with wrong shape[1] must raise ValueError."""
    with pytest.raises(ValueError, match="degree\\+1"):
        OneBodyMagneticEnergy(
            degree=2, m_cut=torch.tensor(4.0), W=torch.zeros(10, 5)
        )  # 5 != 3


def test_OneBodyMagneticEnergy_degree0_constant_shift():
    """degree=0 (W shape (max_Z+1, 1)): output is W[z,0] for every atom, independent
    of magmom magnitude, because T0=1 always."""
    e_H, e_O = -1.5, -3.0
    W = torch.zeros(10, 1)
    W[0, 0] = e_H
    W[1, 0] = e_O
    module = OneBodyMagneticEnergy(degree=0, m_cut=torch.tensor(4.0), W=W)

    atomic_number = torch.tensor([0, 0, 1, 1])
    expected = torch.tensor([e_H, e_H, e_O, e_O])

    # Should be the same for any magmom magnitude
    for mags in [torch.zeros(4), torch.tensor([0.5, 2.0, 1.0, 3.5])]:
        out = module(mags, atomic_number)
        assert torch.allclose(out, expected, atol=1e-6), f"Failed at mags={mags}"


def test_one_body_degree_two_energy():
    weights = torch.tensor([[0.0, 0.0, 0.0], [0.5, 1.0, 2.0]])
    module = OneBodyMagneticEnergy(degree=2, m_cut=torch.tensor(4.0), W=weights)
    squared_moments = torch.tensor([0.0, 0.0, 8.0, 16.0])
    species = torch.tensor([0, 1, 1, 1])
    # For species 1, E = 0.5 + x + 2(2x² - 1), with x = |m|² / 16.
    expected = torch.tensor([0.0, -1.5, 0.0, 3.5])
    actual = module(squared_moments, species)
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected)


def test_OneBodyMagneticEnergy_per_species_m_cut():
    """A per-atomic-number m_cut tensor normalizes each species by its own cutoff."""
    W = torch.zeros(10, 2)  # degree=1
    W[1, 1] = 1.0  # T1 coefficient for species 1
    W[8, 1] = 1.0  # T1 coefficient for species 8
    m_cut = torch.ones(10)
    m_cut[1] = 2.0  # species 1 cutoff
    m_cut[8] = 4.0  # species 8 cutoff
    module = OneBodyMagneticEnergy(degree=1, m_cut=m_cut, W=W)

    # magmom magnitude 2.0 for both: x = (m/m_cut)^2 gives 1.0 and 0.25.
    out = module(torch.tensor([4.0, 4.0]), torch.tensor([1, 8]))
    assert torch.allclose(out, torch.tensor([1.0, 0.25]), atol=1e-6)


# ---------------------------------------------------------------------------
# StructureScalar — magnetic mode
# ---------------------------------------------------------------------------


def test_StructureScalar_magnetic_shift_wrong_degree_raises():
    """W.shape[1] must equal degree+1; mismatch raises ValueError."""
    with pytest.raises(ValueError, match="degree\\+1"):
        StructureScalarMagnetic(
            num_layers=1,
            in_features=4,
            hidden_features=1,
            num_atom_types=2,
            element_bias=False,
            atomic_shift=torch.zeros(
                10, 3
            ),  # degree+1=3, but one_body_degree=0 → expects shape[1]=1
            m_cut=torch.tensor(4.0),
            m_one_body_degree=0,
        )


def test_StructureScalar_magnetic_forward_shape(batched_config_info):
    """StructureScalar with magnetic shift runs forward and returns correct shapes."""
    _, atom_type, _, _, num_atoms, num_atom_types = batched_config_info
    n_configs = len(num_atoms)
    total_num_atoms = int(num_atoms.sum())

    W = torch.zeros(10, 3)  # degree=2
    F, Nz, num_layers = 4, 2, 1
    atom_feats = [torch.zeros(total_num_atoms, Nz, F, 1)]
    magmom_squared = torch.rand(total_num_atoms)

    module = StructureScalarMagnetic(
        num_layers=num_layers,
        in_features=F,
        hidden_features=1,
        num_atom_types=num_atom_types,
        element_bias=False,
        atomic_shift=W,
        m_cut=torch.tensor(4.0),
        m_one_body_degree=2,
    )
    v, v_atom = module(
        atom_feats,
        atom_type,
        num_atoms,
        magmom_squared=magmom_squared,
    )
    assert v.shape == (n_configs,)
    assert v_atom.shape == (total_num_atoms,)


@pytest.mark.parametrize("use_shift", [False, True])
def test_StructureScalar_magnetic_shift_applied_correctly(
    batched_config_info, use_shift
):
    """With zero MLP weights and no element_bias, the output equals the magnetic shift sum."""
    _, atom_type, _, _, num_atoms, num_atom_types = batched_config_info
    total_num_atoms = int(num_atoms.sum())
    atomic_number = torch.where(atom_type == 0, torch.tensor(1), torch.tensor(8))

    # degree=0: shift is just W[z, 0] regardless of magmom magnitude
    e_H, e_O = -1.5, -3.0
    W = torch.zeros(10, 1)
    W[0, 0] = e_H
    W[1, 0] = e_O

    F, Nz, num_layers = 4, 2, 1
    module = StructureScalarMagnetic(
        num_layers=num_layers,
        in_features=F,
        hidden_features=1,
        num_atom_types=num_atom_types,
        element_bias=False,
        atomic_shift=W if use_shift else None,
        m_cut=torch.tensor(4.0),
    )
    # Zero out the MLP so it contributes nothing
    for p in module.parameters():
        p.data.zero_()

    atom_feats = [torch.zeros(total_num_atoms, Nz, F, 1)]
    magmom_squared = torch.rand(total_num_atoms)  # values don't matter for degree=0

    _, v_atom = module(
        atom_feats,
        atom_type,
        num_atoms,
        magmom_squared=magmom_squared,
    )

    expected = torch.where(atomic_number == 1, torch.tensor(e_H), torch.tensor(e_O))
    if not use_shift:
        expected = torch.zeros_like(expected)
    assert torch.allclose(v_atom, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# StructureScalar — element mode (existing, non-magnetic)
# ---------------------------------------------------------------------------


def test_StructureScalar(batched_config_info):
    (
        coords,
        atom_type,
        edge_vector,
        edge_idx,
        num_atoms,
        num_atom_types,
    ) = batched_config_info
    n_configs = len(num_atoms)
    total_num_atoms = num_atoms.sum()

    F = 5
    T = 1
    Nz = 1  # Z2 symmetry sector (1 for mode="none")
    num_layers = 2

    # create some dummy data with Nz axis
    atom_feats = torch.ones(total_num_atoms, Nz, F, T)
    atom_feats = [atom_feats] * num_layers

    module = StructureScalar(
        num_layers=num_layers,
        in_features=F,
        hidden_features=2,
        num_atom_types=num_atom_types,
    )
    out, out_atom = module(atom_feats, atom_type, num_atoms)

    assert out.shape == (n_configs,)
    assert out_atom.shape == (total_num_atoms,)


def test_AtomicTensor(batched_config_info):
    (
        coords,
        atom_type,
        edge_vector,
        edge_idx,
        num_atoms,
        num_atom_types,
    ) = batched_config_info
    total_num_atoms = num_atoms.sum()

    F = 5
    T = (3 ** (2 + 1) - 1) // 2
    Nz = 1  # Z2 symmetry sector (1 for mode="none")
    num_layers = 2

    # create some dummy data with Nz axis
    atom_feats = torch.ones(total_num_atoms, Nz, F, T)
    atom_feats = [atom_feats] * num_layers

    output_signature = {0: 2, 2: 4}
    module = AtomicTensor(
        num_layers=num_layers,
        in_features=F,
        hidden_features=2,
        output_signature=output_signature,
        num_atom_types=num_atom_types,
    )
    out = module(atom_feats, atom_type)

    for l, n in output_signature.items():
        assert out[l].shape == (total_num_atoms, n, 3**l)


def test_StructureTensor(batched_config_info):
    (
        coords,
        atom_type,
        edge_vector,
        edge_idx,
        num_atoms,
        num_atom_types,
    ) = batched_config_info
    n_configs = len(num_atoms)
    total_num_atoms = num_atoms.sum()

    F = 5
    T = (3 ** (2 + 1) - 1) // 2
    Nz = 1  # Z2 symmetry sector (1 for mode="none")
    num_layers = 2

    # create some dummy data with Nz axis
    atom_feats = torch.ones(total_num_atoms, Nz, F, T)
    atom_feats = [atom_feats] * num_layers

    output_signature = {0: 2, 2: 4}
    module = StructureTensor(
        num_layers=num_layers,
        in_features=F,
        hidden_features=2,
        output_signature=output_signature,
        num_atom_types=num_atom_types,
    )
    out = module(atom_feats, atom_type, num_atoms)

    for l, n in output_signature.items():
        assert out[l].shape == (n_configs, n, 3**l)
