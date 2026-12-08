import torch
from natto.natural_projector import get_symmetric_traceless_part


def get_T(rank: int):
    """Create a tensor of rank `rank` for testing."""
    if rank == 0:
        return torch.tensor(1.0)
    t = torch.arange(3**rank).reshape([3] * rank).to(torch.float32)
    return t / t.mean()


def get_NT(rank: int):
    """Create a natural tensor of rank `rank` for testing."""
    t = get_T(rank)

    return torch.as_tensor(get_symmetric_traceless_part(t.numpy()), dtype=t.dtype)


def create_feature_tensors(n_atoms: int, F: int, L: int, Nz: int = 1):
    """
    Create atomic features for testing.

    Args:
        n_atoms: number of atoms
        Nz: Z2 symmetry sector dim (1 for mode="none")
        F: channel dimension
        L: maximum rank of natural tensors, the feature tensor will have ranks up to L.

    Returns:
        Tensor of shape (n_atoms, Nz, F, T), where T = (3**(L+1) - 1) // 2. The values
        across n_atoms, Nz, and F dims are the same.

    """
    x = torch.cat([get_NT(l).view(-1) for l in range(L + 1)])
    x = x.repeat(n_atoms, F, 1)  # (n_atoms, F, T)
    x = x.unsqueeze(1).expand(n_atoms, Nz, F, -1).clone()  # (n_atoms, Nz, F, T)

    return x


def squared_radial_input(model):
    """Give a full-array magnetic model the |m|^2 radial input of the compact model."""
    basis = model.magmom_radial_module
    forward = basis.forward
    basis.forward = lambda r, idx=None: forward(r**2, idx)
