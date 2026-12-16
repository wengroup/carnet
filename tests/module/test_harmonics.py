import pytest
import torch
from natto.ops import width

from carnet.legacy.layout import to_compact, to_full
from carnet.module.harmonics import Harmonics
from tests.helpers import frobenius, random_ict

pytestmark = pytest.mark.usefixtures("float64_default")


@pytest.mark.parametrize("L", [0, 4])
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


@pytest.mark.parametrize("L", [2, 4])
def test_harmonics_full(L):
    from carnet.legacy.core.unit_vector import Polyadics

    unit = torch.nn.functional.normalize(torch.randn(20, 3), dim=-1)
    n = torch.cat([unit, torch.randn(20, 3), torch.zeros(1, 3)])
    h = Harmonics(L)(n)
    assert h.shape == (len(n), width(L))
    torch.testing.assert_close(to_full(h, L), Polyadics(L)(n))
