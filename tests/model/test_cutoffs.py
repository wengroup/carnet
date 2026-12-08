"""Physical cutoff regressions independent of full/compact agreement."""

import pytest
import torch

from carnet.legacy.ip import InteratomicPotential as FullIP
from carnet.model.ip import Potential as CompactIP
from carnet.model.zbl import ZBLEnergy
from tests.helpers import scramble


@pytest.mark.parametrize("model_cls", [FullIP, CompactIP])
@pytest.mark.parametrize("mode", ["none", "parity"])
@pytest.mark.usefixtures("legacy_couplings")
def test_spatial_cutoff(model_cls, mode):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        model = model_cls(
            F=3,
            feature_max_L=1,
            polyadics_max_L=1,
            atomic_numbers=[14],
            r_cut=4.0,
            num_layers=2,
            num_average_neigh=2.0,
            **(
                {"z2_sym_mode": mode}
                if model_cls is FullIP
                else {"mode": "no_parity" if mode == "none" else mode}
            ),
            radial_mlp_hidden_layers=[4, 5],
            max_degree=2,
        )
        scramble(model)
        for layer in model.backbone.layers:
            mlp = layer.atomic_moment.radial_mlp
            assert all(
                m.bias is None for m in mlp.modules() if isinstance(m, torch.nn.Linear)
            )
            r = torch.tensor([4.0], requires_grad=True)
            weight = mlp(model.backbone.radial_module(r)).sum()
            first = torch.autograd.grad(weight, r, create_graph=True)[0]
            second = torch.autograd.grad(first.sum(), r)[0]
            for value in (weight, first, second):
                torch.testing.assert_close(
                    value, torch.zeros_like(value), atol=1e-12, rtol=0
                )

        # Atom 0 keeps a neighbor at -1 A while another crosses the 4 A cutoff.
        # Compare rebuilt graphs with a reference omitting just the crossing pair.
        def evaluate(distance, include_pair):
            r = torch.tensor(distance, requires_grad=True)
            zero = r * 0
            pos = torch.stack(
                [torch.stack([x, zero, zero]) for x in (zero, zero - 1, r)]
            )
            edges = [[0, 1], [1, 0]]
            if include_pair:
                edges += [[0, 2], [2, 0]]
            idx = torch.tensor(edges).T
            energy = model(
                pos[idx[1]] - pos[idx[0]],
                idx,
                torch.zeros(3, dtype=torch.long),
                torch.tensor([3]),
            )[0].sum()
            first = torch.autograd.grad(energy, r, create_graph=True)[0]
            second = torch.autograd.grad(first, r)[0]

            return torch.stack([energy, first, second]).detach()

        errors = []
        for delta in (1e-2, 1e-3, 1e-4):
            errors.append(
                (evaluate(4 - delta, True) - evaluate(4 - delta, False)).abs()
            )
        assert torch.all(errors[-1] < errors[0] * 0.03 + 1e-12)
        torch.testing.assert_close(
            evaluate(4.0, True), evaluate(4.0, False), atol=1e-11, rtol=0
        )
    finally:
        torch.set_default_dtype(previous)


@pytest.mark.parametrize("p", [3, 6])
@pytest.mark.parametrize("numbers", [[14, 14], [6, 8]])
def test_zbl_cutoff(p, numbers):
    model = ZBLEnergy(p=p).double()
    z = torch.tensor(numbers)
    cutoff = model.covalent_radii[z].sum()
    idx = torch.tensor([[0, 1], [1, 0]])
    r = (
        cutoff * torch.tensor([0.8, 0.999, 1.0, 1.001], dtype=torch.float64)
    ).requires_grad_()
    energies = []
    for distance in r:
        vec = torch.stack([distance, distance * 0, distance * 0])
        energies.append(model(torch.stack([vec, -vec]), idx, z).sum())
    energy = torch.stack(energies)
    first = torch.autograd.grad(energy.sum(), r, create_graph=True)[0]
    second = torch.autograd.grad(first.sum(), r, create_graph=True)[0]

    # Independent expression for screened Coulomb repulsion and its switch.
    a = (
        torch.nn.functional.softplus(model.a_prefactor)
        / (z ** torch.nn.functional.softplus(model.a_pow)).sum()
    )
    phi = (model.coefficients * torch.exp(-r[:, None] / a * model.exponents)).sum(-1)
    x = r / cutoff
    switch = (
        1
        - (p + 1) * (p + 2) / 2 * x**p
        + p * (p + 2) * x ** (p + 1)
        - p * (p + 1) / 2 * x ** (p + 2)
    )
    expected = model.factor * z.prod() * phi / r * torch.where(x < 1, switch, 0)
    expected_first = torch.autograd.grad(expected.sum(), r, create_graph=True)[0]
    expected_second = torch.autograd.grad(expected_first.sum(), r)[0]
    for actual, reference in zip(
        (energy, first, second), (expected, expected_first, expected_second)
    ):
        torch.testing.assert_close(actual, reference, atol=1e-10, rtol=1e-9)
        torch.testing.assert_close(
            actual[2:], torch.zeros_like(actual[2:]), atol=1e-10, rtol=0
        )
    (energy.square().sum() + first.square().sum()).backward()
    assert all(torch.isfinite(param.grad).all() for param in model.parameters())


def test_zbl_setup_rejects_a_truncated_pair():
    zbl = ZBLEnergy()
    with pytest.raises(ValueError, match="Si-Si"):
        zbl.validate_cutoff([1, 14], 2.0)
    zbl.validate_cutoff([1, 14], 2.22)
