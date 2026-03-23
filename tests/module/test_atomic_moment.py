import torch
from natt.utils import is_symmetric, is_traceless

from carnet.module.atomic_moment import AtomicMoment
from carnet.module.radial import RadialBasis

from ..conftest import create_feature_tensors


def test_AtomicMoment(config_info):
    coords, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = config_info

    F = 5
    L1 = L2 = L3 = 4
    x = create_feature_tensors(num_atoms, F, L1)

    # Need radial basis
    radial_basis_degree = 8
    r_cut = 5.0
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

    # Check the total shape; Nd=1 for mode="none"
    assert out.shape == (num_atoms, 1, F, (3 ** (L3 + 1) - 1) // 2)

    # Check each l is a natural tensor (select sector 0)
    out_s0 = out[:, 0, :, :]  # (num_atoms, F, T)
    for l3 in range(L3 + 1):
        sliced = out_s0[..., (3**l3 - 1) // 2 : (3 ** (l3 + 1) - 1) // 2]

        # change the shape to (num_atoms, F, 3, 3, ...)
        sliced = sliced.reshape(num_atoms, F, *(3,) * l3)

        assert is_symmetric(sliced, start_dim=2, atol=1e-6), f"l={l3} is not symmetric"
        assert is_traceless(sliced, start_dim=2, atol=1e-6), f"l={l3} is not traceless"
