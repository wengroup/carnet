"""Triton elementwise kernels for the first two SiLU derivatives."""

import triton
import triton.language as tl


@triton.jit
def _derivative(X, G, U, DG, DX, n, SECOND: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < n, other=0.0)
    g = tl.load(G + i, i < n, other=0.0)
    p = tl.sigmoid(x)
    v = p * (1.0 - p)
    first = p + x * v
    if SECOND:
        u = tl.load(U + i, i < n, other=0.0)
        tl.store(DG + i, u * first, i < n)
        tl.store(DX + i, u * g * v * (2.0 + x * (1.0 - 2.0 * p)), i < n)
    else:
        tl.store(DG + i, g * first, i < n)


def launch(x, grad, result, upstream=None, dx=None):
    """Write a SiLU derivative, or both double-backward outputs."""
    second = upstream is not None
    _derivative[(triton.cdiv(x.numel(), 256),)](
        x,
        grad,
        upstream if second else grad,
        result,
        dx if second else result,
        x.numel(),
        second,
        256,
    )
