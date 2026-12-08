import torch
from natt.utils import is_symmetric, is_traceless

from carnet.legacy.hyper_moment import HyperMoment
from tests.legacy.helpers import create_feature_tensors


def test_HyperMoment(config_info):
    coords, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = config_info

    F = 5
    L = 4
    max_out_L = 4
    x = create_feature_tensors(num_atoms, F, L)

    hm = HyperMoment(F, atomic_moment_max_L=L, out_max_L=max_out_L)
    out = hm(x, atom_type)

    # Check the total shape; Nz=1 for mode="none"
    assert out.shape == (num_atoms, 1, F, (3 ** (max_out_L + 1) - 1) // 2)

    # Check each l is a natural tensor (select sector 0)
    out_s0 = out[:, 0, :, :]  # (num_atoms, F, T)
    for l3 in range(max_out_L + 1):
        sliced = out_s0[..., (3**l3 - 1) // 2 : (3 ** (l3 + 1) - 1) // 2]

        # change the shape to (num_atoms, F, 3, 3, ...)
        sliced = sliced.reshape(num_atoms, F, *(3,) * l3)

        assert is_symmetric(sliced, start_dim=2, atol=1e-5), f"l={l3} is not symmetric"
        assert is_traceless(sliced, start_dim=2, atol=1e-5), f"l={l3} is not traceless"


def test_HyperMoment_species_full(config_info):
    """species_full HyperMoment stays equivariant (natural-tensor sectors)."""
    coords, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = config_info
    del coords, edge_vector, edge_idx

    F = 5
    L = 3
    max_out_L = 2
    x = create_feature_tensors(num_atoms, F, L)

    hm = HyperMoment(
        F,
        atomic_moment_max_L=L,
        out_max_L=max_out_L,
        num_atom_types=num_atom_types,
        hyper_path_weight_mode="species_full",
        hyper_degree_weight_mode="species_full",
    )
    out = hm(x, atom_type)

    # Nz=1 for the default (non-Z2) feature tensors.
    assert out.shape == (num_atoms, 1, F, (3 ** (max_out_L + 1) - 1) // 2)

    out_s0 = out[:, 0, :, :]  # (num_atoms, F, T)
    for l3 in range(max_out_L + 1):
        sliced = out_s0[..., (3**l3 - 1) // 2 : (3 ** (l3 + 1) - 1) // 2]
        sliced = sliced.reshape(num_atoms, F, *(3,) * l3)

        assert is_symmetric(sliced, start_dim=2, atol=1e-5), f"l={l3} is not symmetric"
        assert is_traceless(sliced, start_dim=2, atol=1e-5), f"l={l3} is not traceless"


def test_HyperMoment_species_full_perturbation_is_species_local():
    """Perturbing one species' weights changes only that species' output."""
    torch.manual_seed(0)

    num_atoms = 4
    num_atom_types = 2
    atom_type = torch.tensor([0, 1, 0, 1])
    F = 3
    L = 2
    max_out_L = 1
    x = create_feature_tensors(num_atoms, F, L)

    hm = HyperMoment(
        F,
        atomic_moment_max_L=L,
        out_max_L=max_out_L,
        max_degree=3,
        num_atom_types=num_atom_types,
        hyper_path_weight_mode="species_full",
        hyper_degree_weight_mode="species_full",
    )

    out_before = hm(x, atom_type)

    with torch.no_grad():
        hm.linear_degree.weight[1].add_(0.5)
        for tp in hm.tp:
            for kernel in tp.kernels:
                if kernel is not None:
                    kernel.weight[1].add_(0.5)

    out_after = hm(x, atom_type)

    assert torch.allclose(out_before[atom_type == 0], out_after[atom_type == 0])
    assert not torch.allclose(out_before[atom_type == 1], out_after[atom_type == 1])
