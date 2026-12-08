import torch
from natt.utils import is_symmetric, is_traceless

from carnet.legacy.core.unit_vector import Polyadics
from carnet.legacy.layer import Layer, LayerMagnetic
from carnet.module.radial import RadialBasis
from carnet.utils import smooth_norm, smooth_normalize
from tests.legacy.helpers import create_feature_tensors


def test_Layer(config_info):
    coords, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = config_info

    F = 5
    L1 = L2 = L3 = 4
    max_out_L = 4

    x = create_feature_tensors(num_atoms, F, L1)

    # Need radial basis
    radial_basis_degree = 8
    r_cut = torch.tensor(5.0)
    radial = RadialBasis(radial_basis_degree, r_cut, envelope=6)

    radial_basis = radial(
        torch.linalg.vector_norm(edge_vector, dim=-1),
    )

    layer = Layer(
        F,
        L1,
        L2,
        L3,
        num_atom_types=num_atom_types,
        num_average_neigh=1.0,
        radial_output_dim=radial.output_dim,
        out_max_L=max_out_L,
    )

    out = layer(edge_vector, edge_idx, atom_type, x, radial_basis, None)

    # Check the total shape; Nz=1 for mode="none"
    assert out.shape == (num_atoms, 1, F, (3 ** (max_out_L + 1) - 1) // 2)

    # Check each l is a natural tensor (select sector 0)
    out_s0 = out[:, 0, :, :]  # (num_atoms, F, T)
    for l3 in range(max_out_L + 1):
        sliced = out_s0[..., (3**l3 - 1) // 2 : (3 ** (l3 + 1) - 1) // 2]

        # change the shape to (num_atoms, F, 3, 3, ...)
        sliced = sliced.reshape(num_atoms, F, *(3,) * l3)

        assert is_symmetric(sliced, start_dim=2, atol=1e-6), f"l={l3} is not symmetric"
        assert is_traceless(sliced, start_dim=2, atol=1e-5), f"l={l3} is not traceless"


def test_LayerMagnetic(config_info):
    coords, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = config_info
    Na = num_atoms.sum()

    F = 5
    L1 = 0
    L2 = L3 = 2
    max_out_L = 2

    # First layer input: (Na, 2, F, 1)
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

    layer = LayerMagnetic(
        F=F,
        feature_max_L=L1,
        polyadics_max_L=L2,
        atomic_moment_max_L=L3,
        num_atom_types=num_atom_types,
        num_average_neigh=1.0,
        radial_output_dim=radial_pos.output_dim,
        m_radial_output_dim=radial_mag.output_dim,
        out_max_L=max_out_L,
        layer_index=0,
    )

    out = layer(
        edge_vector,
        edge_idx,
        atom_type,
        x,
        radial_basis,
        None,
        magmom_poly,
        magmom_radial,
    )

    # Check the total shape; Nz=2 for magnetic mode
    assert out.shape == (Na, 2, F, (3 ** (max_out_L + 1) - 1) // 2)

    # Later layer
    L1_later = 2
    x_later = torch.randn(Na, 2, F, (3 ** (L1_later + 1) - 1) // 2)
    layer_later = LayerMagnetic(
        F=F,
        feature_max_L=L1_later,
        polyadics_max_L=L2,
        atomic_moment_max_L=L3,
        num_atom_types=num_atom_types,
        num_average_neigh=1.0,
        radial_output_dim=radial_pos.output_dim,
        m_radial_output_dim=radial_mag.output_dim,
        out_max_L=max_out_L,
        layer_index=1,
    )

    out_later = layer_later(
        edge_vector,
        edge_idx,
        atom_type,
        x_later,
        radial_basis,
        None,
        magmom_poly,
        magmom_radial,
    )

    assert out_later.shape == (Na, 2, F, (3 ** (max_out_L + 1) - 1) // 2)
