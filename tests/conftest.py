import pytest
import torch

from carnet.data.data import get_edge_vec_batch

pytest_plugins = ["tests.legacy.fixtures"]


@pytest.fixture
def processed_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def find(stem):
        (path,) = (tmp_path / "processed").glob(f"{stem}_processed_*.pt")

        return path

    return find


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


@pytest.fixture
def float64_default():
    # set per test, not at import, so the default does not leak to the rest of the suite
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)
