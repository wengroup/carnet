"""Compact prediction routing agrees with separate structures and full storage."""

import pytest
import torch
from torch_geometric.data import Data

from carnet.model.ip import Potential
from carnet.training.pl_ip import PotentialLightningModule
from tests.helpers import cluster, matched_potentials, potential_config

pytestmark = pytest.mark.usefixtures("float64_default")


@pytest.mark.parametrize("mode", ["no_parity", "parity"])
@pytest.mark.parametrize("use_zbl", [False, True])
@pytest.mark.usefixtures("legacy_couplings")
def test_mixed_heads(mode, use_zbl):
    full, compact = matched_potentials(
        **potential_config(1, mode, num_prediction_heads=2, use_zbl=use_zbl)
    )
    p0, i0 = cluster(3, seed=4)
    p1, i1 = cluster(2, seed=8)
    pos = torch.cat([p0, p1])
    idx = torch.cat([i0, i1 + 3], dim=1)
    types = torch.tensor([0, 1, 2, 1, 0])
    numbers = torch.tensor([1, 6, 8, 6, 1])
    counts = torch.tensor([3, 2])
    heads = torch.tensor([0, 1])
    results = []
    for model in (full, compact):
        p = pos.clone().requires_grad_()
        energy, atomic = model(
            p[idx[1]] - p[idx[0]], idx, types, counts, prediction_head=heads
        )
        forces = -torch.autograd.grad(energy.sum(), p, create_graph=True)[0]
        loss = energy.square().sum() + forces.square().sum()
        grads = torch.autograd.grad(
            loss,
            tuple(p for _, p in sorted(model.named_parameters())),
            allow_unused=True,
        )
        results.append((energy, atomic, forces, grads))
    for expected, actual in zip(results[0][:3], results[1][:3]):
        torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-12)
    for expected, actual in zip(results[0][3], results[1][3]):
        if expected is None:
            assert actual is None
        else:
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-11)

    # Independent structure calls check selection, including atomic and force routing.
    for head, (p, edges, sl) in enumerate(
        [(p0, i0, slice(0, 3)), (p1, i1, slice(3, 5))]
    ):
        p = p.clone().requires_grad_()
        energy, atomic = compact(
            p[edges[1]] - p[edges[0]],
            edges,
            types[sl],
            torch.tensor([len(p)]),
            prediction_head=head,
        )
        force = -torch.autograd.grad(energy.sum(), p)[0]
        torch.testing.assert_close(energy[0], results[1][0][head])
        torch.testing.assert_close(atomic, results[1][1][sl])
        torch.testing.assert_close(force, results[1][2][sl])

    lit = PotentialLightningModule(
        compact,
        loss_hparams={"type": "mse", "forces_ratio": 1.0},
        metrics_hparams={"type": "mae"},
        ema_hparams={},
    )
    batch = Data(
        pos=pos.clone(),
        edge_index=idx,
        atom_type=types,
        atomic_number=numbers,
        num_atoms=counts,
        batch=torch.tensor([0, 0, 0, 1, 1]),
        shift_vector=torch.zeros(idx.shape[1], 3),
        prediction_head=heads,
        y={},
    )
    energy, force, _, _ = lit(batch)
    torch.testing.assert_close(energy, results[1][0])
    torch.testing.assert_close(force, results[1][2])


def test_explicit_single_head_preserves_default_state():
    model = Potential(r_cut=4.0, **potential_config(1))
    explicit = Potential(r_cut=4.0, **potential_config(1, num_prediction_heads=1))
    explicit.load_state_dict(model.state_dict(), strict=True)
    pos, idx = cluster(3)
    args = (pos[idx[1]] - pos[idx[0]], idx, torch.tensor([0, 1, 2]), torch.tensor([3]))
    expected = model(*args)
    for head in (None, 0, torch.tensor([0])):
        actual = explicit(*args, prediction_head=head)
        for x, y in zip(actual, expected):
            torch.testing.assert_close(x, y)
