"""Compare compact ML-IAP ghost exchange with the same graph on one domain."""

import pytest
import torch
from tests.helpers import cluster

from carnet.ext.lammps.mliap import LAMMPS_MLIAP_CarNet
from carnet.model.ip import InteratomicPotential

pytestmark = pytest.mark.usefixtures("float64_default")


class ImageExchange:
    """One ghost image per owned atom, in the same order as its owner."""

    def __init__(self, count):
        self.nlocal = count
        self.ntotal = 2 * count
        self.exchanges = 0
        self.reverse_exchanges = 0

    def forward_exchange(self, source, target, width):
        self.exchanges += 1
        target[: self.nlocal].copy_(source[: self.nlocal])
        target[self.nlocal :].copy_(source[: self.nlocal])

    def reverse_exchange(self, source, target, width):
        self.reverse_exchanges += 1
        target.zero_()
        target[: self.nlocal].copy_(source[: self.nlocal] + source[self.nlocal :])


@pytest.mark.parametrize("mode", ["none", "parity"])
def test_local_energies_and_pair_gradients(mode):
    model = InteratomicPotential(
        F=4,
        feature_max_L=2,
        polyadics_max_L=2,
        atomic_numbers=[1, 6],
        r_cut=4.0,
        num_layers=2,
        num_average_neigh=2,
        z2_sym_mode=mode,
    ).double()
    pos, edges = cluster(4)
    vectors = (pos[edges[1]] - pos[edges[0]]).double().requires_grad_()
    types = torch.tensor([0, 1, 0, 1])
    counts = torch.tensor([4])
    _, expected = model(vectors, edges, types, counts)
    (gradient,) = torch.autograd.grad(expected.sum(), vectors)
    images = ImageExchange(len(types))
    ghost_edges = torch.stack([edges[0], edges[1] + len(types)])
    wrapper = LAMMPS_MLIAP_CarNet(model)
    actual, forces = wrapper._model_forward(
        vectors.detach(),
        ghost_edges,
        types.repeat(2),
        counts,
        torch.zeros(4, dtype=torch.long),
        images,
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(forces, gradient)
    assert images.exchanges == images.reverse_exchanges == 1


def test_isolated_atom_keeps_its_energy():
    from types import SimpleNamespace

    model = InteratomicPotential(
        F=4,
        feature_max_L=2,
        polyadics_max_L=2,
        atomic_numbers=[26],
        r_cut=4.0,
        num_layers=2,
        num_average_neigh=3,
        atomic_energy_shift={26: 2.5},
    ).double()
    types = torch.zeros(1, dtype=torch.long)
    _, expected = model(
        torch.empty((0, 3), dtype=torch.float64),
        torch.empty((2, 0), dtype=torch.long),
        types,
        torch.tensor([1]),
    )
    data = SimpleNamespace(nlocal=1, ntotal=1, npairs=0, elems=types)
    LAMMPS_MLIAP_CarNet(model).compute_forces(data)
    torch.testing.assert_close(torch.from_numpy(data.eatoms), expected.detach())
    assert data.energy == pytest.approx(expected.item())
