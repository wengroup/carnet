import pytest
import torch
from natto import act, get_extraction_operators
from natto.intrinsic_symmetry import impose_symmetry
from natto.ops import selection

from carnet.data.dataset_phys_tensor import TensorConverter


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
def test_round_trip(symmetry):

    torch.manual_seed(35)

    rank = len(set(symmetry.replace("=", "").replace(" ", "")))
    T = torch.randn(*[3] * rank)

    converter = TensorConverter(symmetry)

    T = torch.from_numpy(impose_symmetry(T.numpy(), symmetry))

    X = converter.to_natural_tensor(T)
    T_2 = converter.to_cartesian_tensor(X)

    assert torch.allclose(T, T_2, atol=1e-6), f"Failed for rank {rank}."


def test_natto_vector_channel_order():
    converter = TensorConverter("ijk=ikj").double()
    physical = torch.zeros(3, 3, 3, dtype=torch.float64)
    physical[0, 1, 1] = 1
    physical.requires_grad_()
    natural = converter.to_natural_tensor(physical)
    expected = physical.new_tensor([[-0.1, 0, 0], [0.4, 0, 0]])
    torch.testing.assert_close(natural[1], expected)
    reconstructed = converter.to_cartesian_tensor(natural, flatten_tensor_dim=True)
    torch.testing.assert_close(reconstructed, physical.flatten())
    (gradient,) = torch.autograd.grad(reconstructed.square().sum(), physical)
    torch.testing.assert_close(gradient, 2 * physical)


@pytest.mark.usefixtures("float64_default")
@pytest.mark.parametrize(
    "n, symmetry",
    [(2, None), (2, "ij=ji"), (3, None), (3, "ijk=ikj"), (4, "ijkl=jikl=klij")],
)
@pytest.mark.parametrize("basis", ["dual", "orthonormal"])
def test_tensor_converter(n, symmetry, basis):
    tm = TensorConverter(symmetry or "ijkl"[:n], basis=basis)
    T = torch.randn((6,) + (3,) * n)
    if symmetry is not None:
        T = torch.stack(
            [torch.as_tensor(impose_symmetry(t.numpy(), symmetry)) for t in T]
        )
    q = tm.to_natural_tensor(T)
    torch.testing.assert_close(tm.to_cartesian_tensor(q), T)
    # Frobenius product from compact coordinates
    S = torch.randn_like(T)
    if symmetry is not None:
        S = torch.stack(
            [torch.as_tensor(impose_symmetry(t.numpy(), symmetry)) for t in S]
        )
    torch.testing.assert_close(
        tm.inner(q, tm.to_natural_tensor(S)), (T * S).flatten(1).sum(-1)
    )
    # each channel is the gather of natto's full extraction
    full = get_extraction_operators(n, symmetry=symmetry, basis=basis)
    for (l, p), op in full.items():
        X = torch.as_tensor(act(op, T.numpy())).reshape(len(T), -1)
        torch.testing.assert_close(q[l][:, p - 1], X @ X.new_tensor(selection(l)).T)


def test_tensor_converter_signature():
    assert TensorConverter("ijkl=jikl=klij").signature == {0: 2, 2: 2, 4: 1}
    assert TensorConverter("ij=ji").signature == {0: 1, 2: 1}
