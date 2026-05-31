import torch
from natt.utils import is_symmetric, is_traceless

from carnet.core.unit_vector import Polyadics
from carnet.module.atomic_moment import (
    AtomicMoment,
    AtomicMomentCollinear,
    AtomicMomentMagnetic,
    AtomicMomentMagneticFirst,
)
from carnet.module.radial import MagneticCollinearBasis, RadialBasis
from carnet.utils import smooth_norm, smooth_normalize

from ..conftest import create_feature_tensors


def test_AtomicMoment(config_info):
    coords, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = config_info

    F = 5
    L1 = L2 = L3 = 4
    x = create_feature_tensors(num_atoms, F, L1)

    # Need radial basis
    radial_basis_degree = 8
    r_cut = torch.tensor(5.0)
    radial = RadialBasis(radial_basis_degree, r_cut, envelope=6)

    radial_basis = radial(
        torch.linalg.vector_norm(edge_vector, dim=-1),
    )

    am = AtomicMoment(
        F,
        L1,
        L2,
        L3,
        num_atom_types,
        num_average_neigh=1.0,
        radial_output_dim=radial.output_dim,
    )
    out = am(edge_vector, edge_idx, atom_type, x, radial_basis=radial_basis)

    # Check the total shape; Nz=1 for mode="none"
    assert out.shape == (num_atoms, 1, F, (3 ** (L3 + 1) - 1) // 2)

    # Check each l is a natural tensor (select sector 0)
    out_s0 = out[:, 0, :, :]  # (num_atoms, F, T)
    for l3 in range(L3 + 1):
        sliced = out_s0[..., (3**l3 - 1) // 2 : (3 ** (l3 + 1) - 1) // 2]

        # change the shape to (num_atoms, F, 3, 3, ...)
        sliced = sliced.reshape(num_atoms, F, *(3,) * l3)

        assert is_symmetric(sliced, start_dim=2, atol=1e-6), f"l={l3} is not symmetric"
        assert is_traceless(sliced, start_dim=2, atol=1e-6), f"l={l3} is not traceless"


def test_AtomicMomentMagneticFirst(config_info):
    coords, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = config_info
    Na = num_atoms.sum()

    F = 5
    L1 = 0
    L2 = L3 = 2
    # First layer input: (Na, 2, F, 1) - only sector 0 is non-zero
    x = torch.zeros(Na, 2, F, 1)
    x[:, 0, :, 0] = torch.randn(Na, F)

    # Magmom
    magmom = torch.randn(Na, 3)
    magmom_polyadics_module = Polyadics(L2, normalize="unity")
    magmom_poly = magmom_polyadics_module(smooth_normalize(magmom))

    radial_mag = RadialBasis(8, torch.tensor(5.0), basis_type="bessel")
    magmom_radial = radial_mag(smooth_norm(magmom))

    # Position radial
    radial_pos = RadialBasis(8, torch.tensor(5.0), basis_type="bessel")
    radial_basis = radial_pos(torch.linalg.vector_norm(edge_vector, dim=-1))

    am = AtomicMomentMagneticFirst(
        F=F,
        L1=L1,
        L2=L2,
        L3=L3,
        num_atom_types=num_atom_types,
        num_average_neigh=1.0,
        radial_output_dim=radial_pos.output_dim,
        m_radial_output_dim=radial_mag.output_dim,
    )

    out = am(
        edge_vector,
        edge_idx,
        atom_type,
        x,
        radial_basis,
        None,
        magmom_radial,
        magmom_poly,
    )

    assert out.shape == (Na, 2, F, (3 ** (L3 + 1) - 1) // 2)


def test_AtomicMomentMagnetic(config_info):
    coords, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = config_info
    Na = num_atoms.sum()

    F = 5
    L1 = L2 = L3 = 2
    # Later layers input: (Na, 2, F, T)
    T1 = (3 ** (L1 + 1) - 1) // 2
    x = torch.randn(Na, 2, F, T1)

    # Magmom
    magmom = torch.randn(Na, 3)
    magmom_polyadics_module = Polyadics(L2, normalize="unity")
    magmom_poly = magmom_polyadics_module(smooth_normalize(magmom))

    radial_mag = RadialBasis(8, torch.tensor(5.0), basis_type="bessel")
    magmom_radial = radial_mag(smooth_norm(magmom))

    # Position radial
    radial_pos = RadialBasis(8, torch.tensor(5.0), basis_type="bessel")
    radial_basis = radial_pos(torch.linalg.vector_norm(edge_vector, dim=-1))

    am = AtomicMomentMagnetic(
        F=F,
        L1=L1,
        L2=L2,
        L3=L3,
        num_atom_types=num_atom_types,
        num_average_neigh=1.0,
        radial_output_dim=radial_pos.output_dim,
        m_radial_output_dim=radial_mag.output_dim,
    )

    out = am(
        edge_vector,
        edge_idx,
        atom_type,
        x,
        radial_basis,
        None,
        magmom_radial,
        magmom_poly,
    )

    assert out.shape == (Na, 2, F, (3 ** (L3 + 1) - 1) // 2)


def test_AtomicMomentCollinear(config_info):
    coords, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = config_info
    Na = num_atoms.sum()

    F = 5
    L1 = L2 = L3 = 2
    T1 = (3 ** (L1 + 1) - 1) // 2
    x = torch.randn(Na, 1, F, T1)

    # Scalar magnetic moments (collinear)
    magmom = torch.randn(Na)
    mag_basis_module = MagneticCollinearBasis(
        radial_basis_degree=2,
        m_min=torch.tensor(-4.0),
        m_max=torch.tensor(4.0),
        num_atom_types=num_atom_types,
    )
    magnetic_basis = mag_basis_module(magmom, atom_type)

    # Position radial
    radial_pos = RadialBasis(8, torch.tensor(5.0), basis_type="bessel")
    radial_basis = radial_pos(torch.linalg.vector_norm(edge_vector, dim=-1))

    am = AtomicMomentCollinear(
        F=F,
        L1=L1,
        L2=L2,
        L3=L3,
        num_atom_types=num_atom_types,
        num_average_neigh=1.0,
        radial_output_dim=radial_pos.output_dim,
        m_radial_output_dim=mag_basis_module.output_dim,
    )

    out = am(edge_vector, edge_idx, atom_type, x, radial_basis, magnetic_basis)
    assert out.shape == (Na, 1, F, (3 ** (L3 + 1) - 1) // 2)
