import pytest
import torch

from carnet.model.readout import (
    AtomicTensor,
    OneBodyMagneticEnergy,
    StructureScalar,
    StructureTensor,
)

# ---------------------------------------------------------------------------
# OneBodyMagneticEnergy
# ---------------------------------------------------------------------------


def test_OneBodyMagneticEnergy_output_shape():
    """Forward returns per-atom scalar, shape (n_atoms,)."""
    W = torch.zeros(10, 3)  # degree=2, max_Z=9
    module = OneBodyMagneticEnergy(degree=2, m_cut=torch.tensor(4.0), W=W)
    magmom_magnitude = torch.tensor([0.5, 1.0, 2.0, 3.0])
    atomic_number = torch.tensor([1, 1, 8, 8])
    out = module(magmom_magnitude, atomic_number)
    assert out.shape == (4,)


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
    W[1, 0] = e_H
    W[8, 0] = e_O
    module = OneBodyMagneticEnergy(degree=0, m_cut=torch.tensor(4.0), W=W)

    atomic_number = torch.tensor([1, 1, 8, 8])
    expected = torch.tensor([e_H, e_H, e_O, e_O])

    # Should be the same for any magmom magnitude
    for mags in [torch.zeros(4), torch.tensor([0.5, 2.0, 1.0, 3.5])]:
        out = module(mags, atomic_number)
        assert torch.allclose(out, expected, atol=1e-6), f"Failed at mags={mags}"


def test_OneBodyMagneticEnergy_degree2_magnitude_sensitive():
    """degree=2: output changes when magmom magnitude changes (m-dependent terms)."""
    W = torch.zeros(10, 3)
    W[1, 1] = 1.0  # non-zero T1 coefficient for species 1
    module = OneBodyMagneticEnergy(degree=2, m_cut=torch.tensor(4.0), W=W)

    atomic_number = torch.tensor([1, 1])
    mags_low = torch.tensor([0.0, 0.0])
    mags_high = torch.tensor([2.0, 2.0])

    out_low = module(mags_low, atomic_number)
    out_high = module(mags_high, atomic_number)
    # T1 = x = m / m_cut, so different magnitudes → different outputs
    assert not torch.allclose(out_low, out_high)


def test_OneBodyMagneticEnergy_per_species_m_cut():
    """A per-atomic-number m_cut tensor normalizes each species by its own cutoff."""
    W = torch.zeros(10, 2)  # degree=1
    W[1, 1] = 1.0  # T1 coefficient for species 1
    W[8, 1] = 1.0  # T1 coefficient for species 8
    m_cut = torch.ones(10)
    m_cut[1] = 2.0  # species 1 cutoff
    m_cut[8] = 4.0  # species 8 cutoff
    module = OneBodyMagneticEnergy(degree=1, m_cut=m_cut, W=W)

    # magmom magnitude 2.0 for both: x = m/m_cut → 1.0 for species 1, 0.5 for species 8.
    out = module(torch.tensor([2.0, 2.0]), torch.tensor([1, 8]))
    assert torch.allclose(out, torch.tensor([1.0, 0.5]), atol=1e-6)


# ---------------------------------------------------------------------------
# StructureScalar — magnetic mode
# ---------------------------------------------------------------------------


def test_StructureScalar_magnetic_shift_registers_one_body():
    """When mode='magnetic' and shift is 2D, one_body_magnetic is created with W."""
    W = torch.zeros(10, 3)  # degree=2 → shape[1]=3
    module = StructureScalar(
        num_layers=1,
        in_features=4,
        hidden_features=1,
        num_atom_types=2,
        element_bias=False,
        atomic_energy_shift_mode="magnetic",
        atomic_shift=W,
        m_cut=torch.tensor(4.0),
        m_one_body_degree=2,
    )
    assert module.one_body_magnetic is not None
    assert module.one_body_magnetic.W is not None
    assert module.atomic_shift is None  # W stored inside one_body_magnetic


def test_StructureScalar_magnetic_shift_none():
    """When mode='magnetic' and shift is None, one_body_magnetic is not created
    (no shift is applied) and atomic_shift buffer is also None."""
    module = StructureScalar(
        num_layers=1,
        in_features=4,
        hidden_features=1,
        num_atom_types=2,
        element_bias=False,
        atomic_energy_shift_mode="magnetic",
        atomic_shift=None,
        m_cut=torch.tensor(4.0),
        m_one_body_degree=0,
    )
    assert module.one_body_magnetic is None
    assert module.atomic_shift is None


def test_StructureScalar_magnetic_shift_wrong_degree_raises():
    """W.shape[1] must equal degree+1; mismatch raises ValueError."""
    with pytest.raises(ValueError, match="degree\\+1"):
        StructureScalar(
            num_layers=1,
            in_features=4,
            hidden_features=1,
            num_atom_types=2,
            element_bias=False,
            atomic_energy_shift_mode="magnetic",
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

    # atomic_number: use small Z values so they index into W
    atomic_number = torch.where(atom_type == 0, torch.tensor(1), torch.tensor(8))

    W = torch.zeros(10, 3)  # degree=2
    F, Nz, num_layers = 4, 2, 1
    atom_feats = [torch.zeros(total_num_atoms, Nz, F, 1)]
    magmom_magnitude = torch.rand(total_num_atoms)

    module = StructureScalar(
        num_layers=num_layers,
        in_features=F,
        hidden_features=1,
        num_atom_types=num_atom_types,
        element_bias=False,
        atomic_energy_shift_mode="magnetic",
        atomic_shift=W,
        m_cut=torch.tensor(4.0),
        m_one_body_degree=2,
    )
    v, v_atom = module(
        atom_feats,
        atom_type,
        atomic_number,
        num_atoms,
        magmom_magnitude=magmom_magnitude,
    )
    assert v.shape == (n_configs,)
    assert v_atom.shape == (total_num_atoms,)


def test_StructureScalar_magnetic_shift_applied_correctly(batched_config_info):
    """With zero MLP weights and no element_bias, the output equals the magnetic shift sum."""
    _, atom_type, _, _, num_atoms, num_atom_types = batched_config_info
    total_num_atoms = int(num_atoms.sum())
    atomic_number = torch.where(atom_type == 0, torch.tensor(1), torch.tensor(8))

    # degree=0: shift is just W[z, 0] regardless of magmom magnitude
    e_H, e_O = -1.5, -3.0
    W = torch.zeros(10, 1)
    W[1, 0] = e_H
    W[8, 0] = e_O

    F, Nz, num_layers = 4, 2, 1
    module = StructureScalar(
        num_layers=num_layers,
        in_features=F,
        hidden_features=1,
        num_atom_types=num_atom_types,
        element_bias=False,
        atomic_energy_shift_mode="magnetic",
        atomic_shift=W,
        m_cut=torch.tensor(4.0),
    )
    # Zero out the MLP so it contributes nothing
    for p in module.parameters():
        p.data.zero_()

    atom_feats = [torch.zeros(total_num_atoms, Nz, F, 1)]
    magmom_magnitude = torch.rand(total_num_atoms)  # values don't matter for degree=0

    _, v_atom = module(
        atom_feats,
        atom_type,
        atomic_number,
        num_atoms,
        magmom_magnitude=magmom_magnitude,
    )

    expected = torch.where(atomic_number == 1, torch.tensor(e_H), torch.tensor(e_O))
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

    # create dummy atomic number
    atomic_number = torch.ones(len(atom_type), dtype=torch.long)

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
    out, out_atom = module(atom_feats, atom_type, atomic_number, num_atoms)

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
