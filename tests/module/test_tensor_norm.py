import pytest
import torch

from carnet.legacy.layout import to_compact, to_full
from carnet.module.tensor_norm import NORMALIZATIONS, LayerNorm
from tests.helpers import random_ict, rotate, rotation, scramble

pytestmark = pytest.mark.usefixtures("float64_default")


def test_layer_norm_cartesian_components():
    norm = LayerNorm(4, 3, normalization="cartesian_component")
    scramble(norm)
    q, x = random_ict((5, 1, 4), 3)
    actual = to_full(norm(q), 3)
    for rank, block in enumerate(x.split([1, 3, 9, 27], dim=-1)):
        if rank == 0:
            block = block - block.mean(dim=-2, keepdim=True)
        rms = (block.square().mean(dim=(-2, -1), keepdim=True) + norm.eps).sqrt()
        expected = block / rms * norm.a[:, rank, None]
        if rank == 0:
            expected = expected + norm.b
        start = (3**rank - 1) // 2
        torch.testing.assert_close(actual[..., start : start + 3**rank], expected)


@pytest.mark.parametrize("normalization", NORMALIZATIONS)
def test_layer_norm_invariance(normalization):
    norm = LayerNorm(4, 3, normalization=normalization)
    scramble(norm)
    q, x = random_ict((5, 2, 4), 3)
    R = rotation(1)
    rotated = []
    for l in range(4):
        s = slice((3**l - 1) // 2, (3 ** (l + 1) - 1) // 2)
        T = x[..., s].reshape(x.shape[:-1] + (3,) * l)
        rotated.append(rotate(T, R, l).reshape(x.shape[:-1] + (-1,)))
    qr = to_compact(torch.cat(rotated, -1), 3)
    # normalizing commutes with the rotation
    out, out_r = to_full(norm(q), 3), to_full(norm(qr), 3)
    for l in range(4):
        s = slice((3**l - 1) // 2, (3 ** (l + 1) - 1) // 2)
        T = out[..., s].reshape(out.shape[:-1] + (3,) * l)
        torch.testing.assert_close(
            out_r[..., s], rotate(T, R, l).reshape(out.shape[:-1] + (-1,))
        )


def test_layer_norm_parity():
    # the bias is invariant: it must not enter the odd sector
    norm = LayerNorm(4, 2)
    scramble(norm)
    q = torch.zeros(3, 2, 4, 9)
    q[:, 1] = torch.randn(3, 4, 9)
    out = norm(q)
    flipped = q.clone()
    flipped[:, 1] = -flipped[:, 1]
    torch.testing.assert_close(norm(flipped)[:, 1], -out[:, 1])
