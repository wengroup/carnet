"""Physical derivative equivalence on partially reciprocal periodic graphs."""

from functools import partial

import pytest
import torch

from carnet.compact.model import InteratomicPotential
from carnet.compact.reciprocal import ReciprocalEdges

from .helpers import energy_forces_stress, periodic
from .test_model import config


@pytest.mark.parametrize(
    ("backend", "symmetry"),
    [("torch", "none"), ("torch", "parity"), ("triton", "none"), ("tilelang", "none")],
)
def test_reciprocal_periodic_energy_and_derivatives(backend, symmetry):
    if backend != "torch":
        if not torch.cuda.is_available():
            pytest.skip("CUDA required")
        pytest.importorskip(backend)
    device = "cpu" if backend == "torch" else "cuda"
    dtype = torch.float64 if backend == "torch" else torch.float32
    pos, cell, idx, shifts = periodic(5)
    perm = torch.randperm(idx.shape[1], generator=torch.Generator().manual_seed(7))[1:]
    idx, shifts = idx[:, perm], shifts[perm]
    mapping = ReciprocalEdges.from_graph(idx, shifts.long()).to(device)
    assert 2 * len(mapping.representative_edge) == idx.shape[1] + 1
    pos, cell, idx, shifts = (
        pos.to(device, dtype),
        cell.to(device, dtype),
        idx.to(device),
        shifts.to(device, dtype),
    )
    types = torch.tensor([0, 1, 2, 0, 1], device=device)
    kwargs = config(
        mode=symmetry,
        backend=backend,
        edge_strategy="fused",
        atom_strategy="fused",
        path_weight_mode="original" if symmetry == "parity" else "folded",
    )
    torch.manual_seed(83)
    model = InteratomicPotential(r_cut=4.0, **kwargs).to(device, dtype)
    directed = InteratomicPotential(r_cut=4.0, radial_sharing="directed", **kwargs).to(
        device, dtype
    )
    directed.load_state_dict(model.state_dict())

    def evaluate(m):
        energy, forces, stress = energy_forces_stress(
            partial(m, reciprocal=mapping), pos, cell, idx, shifts, types
        )
        gradients = torch.autograd.grad(
            energy.square().sum() + forces.square().sum() + stress.square().sum(),
            tuple(m.parameters()),
            allow_unused=True,
        )
        return [energy, forces, stress, *gradients]

    radial_counts = []
    model.backbone.radial_module.register_forward_pre_hook(
        lambda _, inputs: radial_counts.append(len(inputs[0]))
    )
    for actual, reference in zip(evaluate(model), evaluate(directed), strict=True):
        if reference is None:
            assert actual is None
        else:
            torch.testing.assert_close(
                actual,
                reference,
                rtol=5e-6 if backend != "torch" else 1e-10,
                atol=1e-7 if backend != "torch" else 1e-12,
            )
    assert radial_counts == [len(mapping.representative_edge)]
