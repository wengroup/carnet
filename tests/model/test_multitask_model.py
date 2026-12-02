"""Compare multitask property predictions with independent single-task readouts."""

import copy

import pytest
import torch

from carnet.model.multitask_model import MultiTaskModel
from carnet.model.tensor_model import AtomicTensorModel, StructureTensorModel


@pytest.mark.parametrize("all_layers", [True, False])
def test_multitask_shared_backbone(all_layers):
    common = dict(
        F=4,
        max_L=2,
        num_atom_types=2,
        r_cut=4.0,
        num_layers=2,
        num_average_neigh=2.0,
        output_from_all_layers=all_layers,
    )
    signatures = {
        "shielding_tensor": {0: 1, 1: 1, 2: 1},
        "polarizability_tensor": {0: 1, 2: 1},
        "dipole_moment_tensor": {1: 1},
    }
    model = MultiTaskModel(
        **common,
        target_name=["energy", "forces", *signatures],
        output_signature=signatures,
    )
    edges = torch.tensor([[0, 1, 1, 2, 3, 4], [1, 0, 2, 1, 4, 3]])
    vec = torch.randn(6, 3, requires_grad=True)
    types = torch.tensor([0, 1, 0, 0, 1])
    counts = torch.tensor([3, 2])
    selected = torch.tensor([True, False, True, True, False])
    result = model(vec, edges, types, counts, atomic_selector=selected)
    assert result["energy"].shape == (2,)
    assert torch.isfinite(
        torch.autograd.grad(result["energy"].sum(), vec, retain_graph=True)[0]
    ).all()
    for name, signature in signatures.items():
        if name == "shielding_tensor":
            single = AtomicTensorModel(**common, output_signature=signature)
        else:
            single = StructureTensorModel(
                **common, output_signature=signature, reduce="sum"
            )
        # A joint backbone retains the largest rank requested by any property.
        single.backbone = copy.deepcopy(model.backbone)
        single.readout.load_state_dict(model.output_heads[name].state_dict())
        expected = single(vec, edges, types, counts, atomic_selector=selected)
        for rank, reference in expected.items():
            torch.testing.assert_close(result[name][rank], reference)
        actual_loss = sum(x.square().sum() for x in result[name].values())
        reference_loss = sum(x.square().sum() for x in expected.values())
        torch.testing.assert_close(
            torch.autograd.grad(actual_loss, vec, retain_graph=True)[0],
            torch.autograd.grad(reference_loss, vec)[0],
        )
