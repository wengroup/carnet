import functools

import pytest
import torch
from natto.natural_projector import get_symmetric_traceless_part

from carnet.data.data import get_edge_vec_batch


@pytest.fixture(autouse=True, scope="session")
def _cache_coupling_file():
    # carnet.legacy.product reloads its coupling file for every TP it builds
    # (about 0.7 s each); load it once per dtype in tests
    product = pytest.importorskip("carnet.legacy.product")
    base = product._TensorProductBase
    original = base.__dict__["_get_H_tensor_and_rule"]
    load = functools.cache(lambda cls, dtype: original.__func__(cls))
    base._get_H_tensor_and_rule = classmethod(
        lambda cls: load(cls, torch.get_default_dtype())
    )
    yield
    base._get_H_tensor_and_rule = original


@pytest.fixture
def processed_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def find(stem):
        (path,) = (tmp_path / "processed").glob(f"{stem}_processed_*.pt")

        return path

    return find


@pytest.fixture(scope="session")
def T0():
    return get_T(0)


@pytest.fixture(scope="session")
def T1():
    return get_T(1)


@pytest.fixture(scope="session")
def T2():
    return get_T(2)


@pytest.fixture(scope="session")
def T3():
    return get_T(3)


@pytest.fixture(scope="session")
def T4():
    return get_T(4)


@pytest.fixture(scope="session")
def NT0():
    return get_NT(0)


@pytest.fixture(scope="session")
def NT1():
    return get_NT(1)


@pytest.fixture(scope="session")
def NT2():
    return get_NT(2)


@pytest.fixture(scope="session")
def NT3():
    return get_NT(3)


@pytest.fixture(scope="session")
def NT4(T4):
    return get_NT(4)


@pytest.fixture(scope="session")
def T0_chunk(NT0, mul=2):
    # adding a dummy leading dimension 1
    return torch.stack([NT0, NT0]).reshape(1, mul * 1)


@pytest.fixture(scope="session")
def T0_shaped_chunk(NT0, mul=2):
    # adding a dummy leading dimension 1
    return torch.stack([NT0, NT0]).reshape(1, mul, 1)


@pytest.fixture(scope="session")
def T1_chunk(NT1, mul=2):
    return torch.cat([NT1.flatten()] * mul, dim=-1).reshape(1, mul * 3)


@pytest.fixture(scope="session")
def T1_shaped_chunk(NT1, mul=2):
    return torch.cat([NT1.flatten()] * mul, dim=-1).reshape(1, mul, 3)


@pytest.fixture(scope="session")
def T2_chunk(NT2, mul=2):
    return torch.cat([NT2.flatten()] * mul, dim=-1).reshape(1, mul * 9)


@pytest.fixture(scope="session")
def T2_shaped_chunk(NT2, mul=2):
    return torch.cat([NT2.flatten()] * mul, dim=-1).reshape(1, mul, 3, 3)


@pytest.fixture(scope="session")
def T3_chunk(NT3, mul=2):
    return torch.cat([NT3.flatten()] * mul, dim=-1).reshape(1, mul * 27)


@pytest.fixture(scope="session")
def T3_shaped_chunk(NT3, mul=2):
    return torch.cat([NT3.flatten()] * mul, dim=-1).reshape(1, mul, 3, 3, 3)


@pytest.fixture(scope="session")
def T4_chunk(NT4, mul=2):
    return torch.cat([NT4.flatten()] * mul, dim=-1).reshape(1, mul * 81)


@pytest.fixture(scope="session")
def T4_shaped_chunk(T4, mul=2):
    return torch.cat([T4.flatten()] * mul, dim=-1).reshape(1, mul, 3, 3, 3, 3)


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


@pytest.fixture
def config_info():
    """Create an atomic configuration with 4 atoms and 2 atom types.

    Function-scoped (not session): ``coords`` tracks gradients and ``edge_vector``
    carries autograd history back to it, so each test must get a fresh graph.
    A shared instance would let one test's backward free the graph that a later
    force-computing test still needs ("backward through the graph a second time").
    """
    # 4 atoms
    atom_types = torch.tensor([0, 1, 1, 1])
    coords = torch.zeros(4, 3)
    coords[1, 0] = 3.0
    coords[2, 1] = 4.0
    coords[3, 2] = 1.0

    coords.requires_grad_(True)

    edge_idx = torch.tensor(
        [
            [0, 0, 0, 1, 1, 2, 2, 3, 3, 3],
            [1, 2, 3, 0, 3, 0, 3, 0, 1, 2],
        ]
    )
    edge_vector = torch.stack([coords[j] - coords[i] for i, j in edge_idx.T])

    num_atoms = torch.max(edge_idx) + 1
    num_atom_types = atom_types.max() + 1

    return coords, atom_types, edge_vector, edge_idx, num_atoms, num_atom_types


@pytest.fixture
def batched_config_info(config_info):
    """Create a batched of two atomic configurations.

    Function-scoped for the same reason as :func:`config_info`: the batched
    ``edge_vector`` retains autograd history to ``coords``.
    """
    coords, atom_types, edge_vector, edge_idx, num_atoms, num_atom_types = config_info

    coords = torch.vstack([coords, coords])
    atom_types = torch.hstack([atom_types, atom_types])
    edge_idx = torch.hstack([edge_idx, edge_idx + num_atoms])
    num_atoms = torch.tensor([num_atoms, num_atoms])
    num_atom_types = num_atom_types

    shift_vec = torch.zeros_like(edge_vector)
    shift_vec = torch.vstack([shift_vec, shift_vec])
    cell = torch.eye(3)
    cell = torch.vstack([cell, cell]).reshape(2, 3, 3)
    batch = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])

    edge_vector = get_edge_vec_batch(coords, shift_vec, cell, edge_idx, batch=batch)

    return coords, atom_types, edge_vector, edge_idx, num_atoms, num_atom_types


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


@pytest.fixture
def float64_default():
    # set per test, not at import, so the default does not leak to the rest of the suite
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)
