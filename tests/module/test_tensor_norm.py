import pytest
import torch

from carnet.legacy.layout import to_compact, to_full
from carnet.module.tensor_norm import NORMALIZATIONS, LayerNorm
from tests.helpers import random_ict, rotate, rotation, scramble

pytestmark = pytest.mark.usefixtures("float64_default")


def test_layer_norm_full():
    from carnet.module.normalize import LayerNorm as FullLayerNorm

    a = FullLayerNorm(4, [1, 3, 9, 27], normalization="component")
    b = LayerNorm(4, 3, normalization="cartesian_component")
    scramble(a)
    b.load_state_dict(a.state_dict())
    q, x = random_ict((5, 1, 4), 3)
    torch.testing.assert_close(b(q), to_compact(a(x), 3))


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
