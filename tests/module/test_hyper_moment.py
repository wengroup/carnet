from natt.utils import is_symmetric, is_traceless

from carnet.module.hyper_moment import HyperMoment

from ..conftest import create_feature_tensors


def test_HyperMoment(config_info):
    coords, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = config_info

    F = 5
    L = 4
    max_out_L = 4
    x = create_feature_tensors(num_atoms, F, L)

    hm = HyperMoment(F, L, max_out_L)
    out = hm(x)

    # Check the total shape; Nd=1 for mode="none"
    assert out.shape == (num_atoms, 1, F, (3 ** (max_out_L + 1) - 1) // 2)

    # Check each l is a natural tensor (select sector 0)
    out_s0 = out[:, 0, :, :]  # (num_atoms, F, T)
    for l3 in range(max_out_L + 1):
        sliced = out_s0[..., (3**l3 - 1) // 2 : (3 ** (l3 + 1) - 1) // 2]

        # change the shape to (num_atoms, F, 3, 3, ...)
        sliced = sliced.reshape(num_atoms, F, *(3,) * l3)

        assert is_symmetric(sliced, start_dim=2, atol=1e-5), f"l={l3} is not symmetric"
        assert is_traceless(sliced, start_dim=2, atol=1e-5), f"l={l3} is not traceless"
