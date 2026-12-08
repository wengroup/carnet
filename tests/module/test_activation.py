import math

import pytest
import torch

from carnet.module.activation import elu, relu, shifted_softplus, silu


@pytest.mark.parametrize(
    ("activation", "gates"),
    [
        (relu, [0.0, 0.0, 1.0]),
        (elu, [1.0 - math.exp(-1), 1.0, 1.0]),
        (silu, [1 / (1 + math.e), 0.5, 1 / (1 + math.exp(-1))]),
        (
            shifted_softplus,
            [
                math.log(2) - math.log1p(math.exp(-1)),
                0.5,
                math.log1p(math.e) - math.log(2),
            ],
        ),
    ],
)
def test_scalar_component_gates_all_components(activation, gates):
    features = torch.tensor([[-1.0, 2.0], [0.0, 2.0], [1.0, 2.0]])
    expected = torch.tensor(gates)[:, None] * features
    assert torch.allclose(activation(features), expected)
