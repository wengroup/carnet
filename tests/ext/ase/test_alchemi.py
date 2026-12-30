"""Compare ALCHEMI topology and derivatives with fresh periodic graphs."""

from collections import Counter

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.neighborlist import neighbor_list
from tests.nacl import nacl_atoms

from carnet.ext.ase.calculator import CarnetCalculator

pytest.importorskip("nvalchemiops")
from carnet.data.neighbor_alchemi import AlchemiNeighbors


@pytest.mark.parametrize("reciprocal", [True, False])
@pytest.mark.parametrize("skin", [0.0, 0.6])
def test_moving_graph(reciprocal, skin):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    graph = AlchemiNeighbors(6.0, skin, reciprocal, device)
    atoms = nacl_atoms(repeat=1)
    atoms.cell[1, 0] += 0.5

    def check():
        i, j, shifts = neighbor_list("ijS", atoms, 6.0 + skin)
        expected = Counter(zip(i, j, *shifts.T))
        data, pairs = graph.graph(
            atoms.positions, atoms.cell.array, atoms.pbc, torch.float32
        )
        edges = data.edge_index.cpu().numpy()
        images = data.shift_vector.cpu().numpy()
        assert Counter(zip(*edges, *images.T)) == expected
        if reciprocal:
            a = pairs.representative_edge.cpu().numpy()
            b = pairs.reverse_edge.cpu().numpy()
            np.testing.assert_array_equal(edges[:, a], edges[::-1, b])
            np.testing.assert_array_equal(images[a], -images[b])

    check()
    atoms.positions[0] += atoms.cell[0]
    check()
    atoms.pbc[1] = False
    check()
    atoms.set_cell(atoms.cell * 1.1)
    check()
    atoms = Atoms("Na2", positions=[[0, 0, 0], [6.05, 0, 0]])
    check()
    # Cross the physical cutoff. A cached list already contains this pair.
    atoms.positions[1, 0] -= 0.1
    check()
    # Start outside the skin, then move each atom just over half the skin.
    atoms.positions[1, 0] = 6.65
    check()
    atoms.positions[:, 0] += [0.35, -0.35]
    check()


@pytest.mark.parametrize(
    "trained_potential",
    [("dense", "dense"), ("triton", "fused")],
    indirect=True,
    scope="module",
)
def test_alchemi_predictions(trained_potential):
    run = trained_potential
    atoms = nacl_atoms(repeat=1)
    on_cuda = torch.device(run.device).type == "cuda"
    reference = CarnetCalculator(
        run.checkpoint,
        device=run.device,
        neighbor_backend="matscipy" if on_cuda else None,
    )
    calc = CarnetCalculator(
        run.checkpoint,
        device=run.device,
        neighbor_backend=None if on_cuda else "alchemi",
    )
    assert reference._neighbors is None
    assert isinstance(calc._neighbors, AlchemiNeighbors)
    cached = CarnetCalculator(
        run.checkpoint, device=run.device, neighbor_backend="alchemi", skin=0.5
    )
    for move in (0.0, 0.02, 0.3):
        atoms.positions[0, 0] += move
        reference.calculate(atoms)
        for candidate in (calc, cached):
            candidate.calculate(atoms)
            for key in ("energy", "forces", "stress"):
                np.testing.assert_allclose(
                    candidate.results[key], reference.results[key], rtol=1e-4, atol=1e-5
                )
