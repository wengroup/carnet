"""Triton kernels for collinear sector mixing and its adjoints."""

import triton
import triton.language as tl


@triton.jit
def contract(
    A,
    B,
    O,
    N,
    C: tl.constexpr,
    F: tl.constexpr,
    R: tl.constexpr,
    OUT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    nf = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n, f = nf // F, nf % F
    r = tl.program_id(1)
    valid = n < N
    start, size = r * r, 2 * r + 1
    width: tl.constexpr = C
    base = (n.to(tl.int64) * 2 * F + f) * width + start
    w = (n.to(tl.int64) * 4 * R + r) * F + f
    s: tl.constexpr = F * width
    t: tl.constexpr = R * F
    if OUT != 2:
        a = tl.load(B + w, valid, 0)
        b = tl.load(B + w + t, valid, 0)
        c = tl.load(B + w + 2 * t, valid, 0)
        d = tl.load(B + w + 3 * t, valid, 0)
    aa = tl.full((BLOCK,), 0, tl.float32)
    bb = tl.full((BLOCK,), 0, tl.float32)
    cc = tl.full((BLOCK,), 0, tl.float32)
    dd = tl.full((BLOCK,), 0, tl.float32)
    for k in range(size):
        p = tl.load(A + base + k, valid, 0)
        q = tl.load(A + base + s + k, valid, 0)
        if OUT == 2:
            u = tl.load(B + base + k, valid, 0)
            v = tl.load(B + base + s + k, valid, 0)
            aa += p * u
            bb += q * u
            cc += q * v
            dd += p * v
        elif OUT == 0:
            tl.store(O + base + k, a * p + d * q, valid)
            tl.store(O + base + s + k, c * q + b * p, valid)
        else:
            tl.store(O + base + k, a * p + b * q, valid)
            tl.store(O + base + s + k, c * q + d * p, valid)
    if OUT == 2:
        tl.store(O + w, aa, valid)
        tl.store(O + w + t, bb, valid)
        tl.store(O + w + 2 * t, cc, valid)
        tl.store(O + w + 3 * t, dd, valid)
