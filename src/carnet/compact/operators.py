"""Compact feature layout and the natto operators behind it.

A compact feature tensor stores, for each weight l = 0, ..., L, the 2l + 1
retained Cartesian components of `natto.compact` (at most one z index per
component), concatenated in weight order. Its last axis therefore has width
W_L = (L + 1)^2, and weight l occupies ``[l^2, (l + 1)^2)``. At L = 2 that is
nine values per channel and sector: 1 + (x, y, z) + (xx, xy, yy, xz, yz).

Every coefficient comes from natto, built exactly and converted to float here,
once per configuration. The arrays are cached as float64 numpy arrays; modules
hold them through :class:`ExactBuffers`, so that their buffers are correct at
whatever dtype the module is cast to. The cached arrays are shared, so they are
read-only: copy one to change it.
"""

import functools

import numpy as np
import torch
from natto import compact
from torch import Tensor, nn


class ExactBuffers(nn.Module):
    """Base of modules with coefficient buffers known to float64 accuracy.

    Casting a plain buffer down and up again keeps the rounded values, so a model
    built under a float32 default and then cast with ``.double()`` would compute
    with float32 coefficients. Here each coefficient keeps its float64 source, and
    its buffer is regenerated from that source on every cast, never from the
    rounded copy. The buffers are not part of the state dict.
    """

    def __init__(self):
        super().__init__()
        self._exact: dict[str, Tensor] = {}

    def register_exact(self, name: str, value) -> None:
        """Register a coefficient buffer, in the default dtype, from a float64 source.

        Args:
            name: Buffer name.
            value: The coefficient, as a tensor, array or number, which is copied.
                Its precision must be float64 for the buffer to be exact.
        """
        if isinstance(value, Tensor):
            exact = value.to(torch.float64, copy=True)
        else:
            exact = torch.tensor(value, dtype=torch.float64)
        self._exact[name] = exact
        self.register_buffer(
            name, exact.to(torch.get_default_dtype()), persistent=False
        )

    def exact(self, name: str, like: Tensor) -> Tensor:
        """The coefficient at the dtype and device of ``like``, from its source."""
        buffer = self._buffers[name]
        if buffer.dtype == like.dtype and buffer.device == like.device:
            return buffer

        return self._exact[name].to(like)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        for name, exact in self._exact.items():
            self._buffers[name] = exact.to(self._buffers[name])

        return self


class ExactBufferList(ExactBuffers):
    """A list of coefficient buffers, see :class:`ExactBuffers`."""

    def __init__(self, values: list):
        super().__init__()
        for i, value in enumerate(values):
            self.register_exact(str(i), value)

    def __getitem__(self, index: int) -> Tensor:
        return self._buffers[str(index)]

    def __len__(self) -> int:
        return len(self._buffers)


def width(L: int) -> int:
    """Width of a compact feature tensor of max weight L: (L + 1)^2."""
    return (L + 1) ** 2


def rank_slice(l: int) -> slice:
    """Slice of weight l in the last axis of a compact feature tensor."""
    return slice(l * l, (l + 1) * (l + 1))


def slice_sizes(L: int) -> list[int]:
    """Number of components of each weight 0, ..., L: [1, 3, 5, ...]."""
    return [2 * l + 1 for l in range(L + 1)]


@functools.cache
def coupling(l1: int, l2: int, l3: int) -> np.ndarray:
    """Compact coupling of a path, shape (2 l3 + 1, 2 l1 + 1, 2 l2 + 1).

    Legendre normalization, the same scale as CarNet's ``unity`` H tensors.
    """
    return _read_only(compact.get_compact_coupling(l1, l2, l3).numpy())


@functools.cache
def harmonic(l: int) -> tuple[np.ndarray, tuple[tuple[int, int, int], ...]]:
    """Compact harmonic of weight l, as a matrix over monomials, and the monomials.

    Row j, column m is the coefficient of monomial m = (a, b, c), meaning
    x^a y^b z^c of a unit vector, in retained component j.
    """
    return _read_only(compact.get_compact_harmonic(l).numpy()), compact.get_monomials(l)


@functools.cache
def metric(l: int) -> np.ndarray:
    """Metric G_l with <T, T'>_F = q^T G_l q', shape (2l + 1, 2l + 1)."""
    return _read_only(compact.get_metric(l).numpy())


@functools.cache
def lift(l: int) -> np.ndarray:
    """Lift U_l from compact to full components, shape (3^l, 2l + 1)."""
    return _read_only(compact.get_lift(l).numpy().reshape(3**l, 2 * l + 1))


@functools.cache
def selection(l: int) -> np.ndarray:
    """Selection S_l from full to compact components, shape (2l + 1, 3^l)."""
    return _read_only(compact.get_selection(l).numpy().reshape(2 * l + 1, 3**l))


def block_diag(blocks: list[np.ndarray], dtype=None) -> Tensor:
    """A torch block-diagonal matrix of numpy blocks."""
    return torch.block_diag(*[torch.tensor(b, dtype=dtype) for b in blocks])


def to_full(q: Tensor, L: int) -> Tensor:
    """Compact (..., (L+1)^2) to CarNet's full layout (..., (3^(L+1) - 1) / 2).

    The full layout concatenates the 3^l components of each weight. This is a
    conversion for tests and interfaces, not part of the model.
    """
    U = block_diag([lift(l) for l in range(L + 1)], dtype=q.dtype).to(q.device)
    return q @ U.T


def to_compact(x: Tensor, L: int) -> Tensor:
    """CarNet's full layout (..., (3^(L+1) - 1) / 2) to compact (..., (L+1)^2).

    A gather: it is exact for features whose weight blocks are symmetric and
    traceless, and does not project anything else.
    """
    S = block_diag([selection(l) for l in range(L + 1)], dtype=x.dtype).to(x.device)
    return x @ S.T


def _read_only(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)

    return array
