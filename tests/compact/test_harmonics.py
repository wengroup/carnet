import pytest
import torch

from carnet.compact.harmonics import Harmonics
from carnet.compact.operators import rank_slice, to_compact, to_full, width

from .helpers import frobenius, random_ict, rotation


@pytest.mark.parametrize("L", range(5))
def test_layout(L):
    q, full = random_ict((4,), L)
    assert full.shape[-1] == (3 ** (L + 1) - 1) // 2
    torch.testing.assert_close(to_compact(full, L), q, rtol=0, atol=0)
    sq = torch.stack(
        [
            full[..., (3**l - 1) // 2 : (3 ** (l + 1) - 1) // 2].pow(2).sum(-1)
            for l in range(L + 1)
        ],
        dim=-1,
    )
    torch.testing.assert_close(frobenius(q, L), sq)


@pytest.mark.parametrize("L", range(5))
def test_harmonics_full(L):
    from carnet.core.unit_vector import Polyadics

    n = torch.nn.functional.normalize(torch.randn(20, 3), dim=-1)
    h = Harmonics(L)(n)
    assert h.shape == (20, width(L))
    torch.testing.assert_close(to_full(h, L), Polyadics(L)(n))


@pytest.mark.parametrize("proper", [True, False])
def test_harmonics_covariance(proper):
    # h_l(R n) = det(R)^l D_l(R) h_l(n); here checked through the full layout
    L = 4
    R = rotation(3, proper)
    n = torch.nn.functional.normalize(torch.randn(7, 3), dim=-1)
    H = Harmonics(L)
    left = to_full(H(n @ R.T), L)
    right = to_full(H(n), L)
    for l in range(L + 1):
        s = slice((3**l - 1) // 2, (3 ** (l + 1) - 1) // 2)
        T = right[:, s].reshape((-1,) + (3,) * l)
        for axis in range(1, l + 1):
            T = torch.movedim(torch.tensordot(T, R, dims=([axis], [1])), -1, axis)
        torch.testing.assert_close(left[:, s], T.reshape(len(n), -1))


def test_harmonics_derivatives():
    H = Harmonics(3)
    n = torch.nn.functional.normalize(torch.randn(3, 3), dim=-1).requires_grad_(True)
    assert torch.autograd.gradcheck(H, (n,))
    assert torch.autograd.gradgradcheck(H, (n,))


def test_rank_slice():
    assert [rank_slice(l) for l in range(3)] == [slice(0, 1), slice(1, 4), slice(4, 9)]
    assert width(2) == 9
