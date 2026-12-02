import pytest
import torch
from natto.intrinsic_symmetry import impose_symmetry

from carnet.data.convert import Converter


@pytest.mark.parametrize(
    "symmetry",
    [
        "ij",
        "ij=ji",
        "ijk",
        "ijk=ikj",
        "ijk=ikj=jik",
        "ijkl",
        "ijkl=jikl=klij",
        "ijkl=jikl=kjil=ljki",
    ],
)
def test_Converter(symmetry):

    torch.manual_seed(35)

    rank = len(set(symmetry.replace("=", "").replace(" ", "")))
    T = torch.randn(*[3] * rank)

    converter = Converter(symmetry)

    T = torch.from_numpy(impose_symmetry(T.numpy(), symmetry))

    X = converter.to_natural_tensor(T)
    T_2 = converter.to_ordinary_tensor(X)

    assert torch.allclose(T, T_2, atol=1e-6), f"Failed for rank {rank}."


def test_natto_vector_channel_order():
    converter = Converter("ijk=ikj").double()
    physical = torch.zeros(3, 3, 3, dtype=torch.float64)
    physical[0, 1, 1] = 1
    physical.requires_grad_()
    natural = converter.to_natural_tensor(physical)
    expected = physical.new_tensor([[-0.1, 0, 0], [0.4, 0, 0]])
    torch.testing.assert_close(natural[1], expected)
    reconstructed = converter.to_ordinary_tensor(natural, flatten_tensor_dim=True)
    torch.testing.assert_close(reconstructed, physical.flatten())
    (gradient,) = torch.autograd.grad(reconstructed.square().sum(), physical)
    torch.testing.assert_close(gradient, 2 * physical)
