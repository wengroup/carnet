"""Conversions between the compact layout and CarNet's full layout.

The compact layout (:mod:`natto.ops`) stores the 2l + 1 retained
components of each weight l; CarNet's full layout concatenates all 3^l Cartesian
components of each weight. The conversions are for tests and interfaces with the
full-array model, not part of the compact model.
"""

import torch
from natto.ops import lift, selection
from torch import Tensor


def to_full(q: Tensor, L: int) -> Tensor:
    """Compact (..., (L+1)^2) to CarNet's full layout (..., (3^(L+1) - 1) / 2)."""
    U = _block_diag([lift(l) for l in range(L + 1)], q)

    return q @ U.T


def to_compact(x: Tensor, L: int) -> Tensor:
    """CarNet's full layout (..., (3^(L+1) - 1) / 2) to compact (..., (L+1)^2).

    A gather: it is exact for features whose weight blocks are symmetric and
    traceless, and does not project anything else.
    """
    S = _block_diag([selection(l) for l in range(L + 1)], x)

    return x @ S.T


def _block_diag(blocks, like: Tensor) -> Tensor:
    return torch.block_diag(*[torch.tensor(b) for b in blocks]).to(like)
