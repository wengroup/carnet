"""Triton event/channel tiles for the first noncollinear contraction."""

import triton
import triton.language as tl


@triton.jit
def kernel(
    output,
    features,
    angles,
    weights,
    moments,
    moment_weights,
    Dst,
    Src,
    Bond,
    index,
    coef,
    start,
    E,
    F: tl.constexpr,
    dims: tl.constexpr,
    slot: tl.constexpr,
    distance_grad=None,
    Table=None,
    Intervals: tl.constexpr = 0,
    Scale: tl.constexpr = 0,
    BE: tl.constexpr = 4,
    BF: tl.constexpr = 32,
):
    edge = (tl.program_id(0) * BE + tl.arange(0, BE)).to(tl.int64)
    f = tl.program_id(1) * BF + tl.arange(0, BF)
    c = tl.program_id(2)
    src = tl.load(Src + edge, edge < E, 0).to(tl.int64)
    dst = tl.load(Dst + edge, edge < E, 0).to(tl.int64)
    bond = tl.load(Bond + edge, edge < E, 0).to(tl.int64)
    if Intervals:
        q = tl.load(weights + bond, edge < E, 0) * Scale
        cell = tl.minimum(q.to(tl.int32), Intervals - 1)
        h = (q - cell)[:, None]
        D: tl.constexpr = dims[3] * F
    acc = tl.full((BE, BF), 0, tl.float32)
    for k in range(tl.load(start + c), tl.load(start + c + 1)):
        value = tl.load(coef + k)
        if slot != 0:
            value = value * tl.load(
                output
                + (dst[:, None] * dims[0] + tl.load(index + k * 6 + 0)) * F
                + f[None, :],
                (edge < E)[:, None] & (f < F)[None, :],
                0,
            )
        if slot != 1:
            value = value * tl.load(
                features
                + (src[:, None] * dims[1] + tl.load(index + k * 6 + 1)) * F
                + f[None, :],
                (edge < E)[:, None] & (f < F)[None, :],
                0,
            )
        if slot != 2:
            value = value * tl.load(
                angles + (edge[:, None] * dims[2] + tl.load(index + k * 6 + 2)),
                (edge < E)[:, None],
                0,
            )
        if slot != 3:
            if Intervals:
                ptr = (
                    Table
                    + cell[:, None] * (4 * D)
                    + tl.load(index + k * 6 + 3) * F
                    + f[None, :]
                )
                mask = (edge < E)[:, None] & (f < F)[None, :]
                a = tl.load(ptr, mask, 0)
                b = tl.load(ptr + D, mask, 0)
                cc = tl.load(ptr + 2 * D, mask, 0)
                d = tl.load(ptr + 3 * D, mask, 0)
                value = value * (a + h * (b + h * (cc + h * d)))
            else:
                value = value * tl.load(
                    weights
                    + (bond[:, None] * dims[3] + tl.load(index + k * 6 + 3)) * F
                    + f[None, :],
                    (edge < E)[:, None] & (f < F)[None, :],
                    0,
                )
        if slot != 4:
            value = value * tl.load(
                moments + (src[:, None] * dims[4] + tl.load(index + k * 6 + 4)),
                (edge < E)[:, None],
                0,
            )
        if slot != 5:
            value = value * tl.load(
                moment_weights
                + (src[:, None] * dims[5] + tl.load(index + k * 6 + 5)) * F
                + f[None, :],
                (edge < E)[:, None] & (f < F)[None, :],
                0,
            )
        acc += value
    if slot == 0:
        tl.atomic_add(
            output + (dst[:, None] * dims[0] + c) * F + f[None, :],
            acc,
            (edge < E)[:, None] & (f < F)[None, :],
            sem="relaxed",
        )
    if slot == 1:
        tl.atomic_add(
            features + (src[:, None] * dims[1] + c) * F + f[None, :],
            acc,
            (edge < E)[:, None] & (f < F)[None, :],
            sem="relaxed",
        )
    if slot == 2:
        tl.atomic_add(
            angles + edge * dims[2] + c, tl.sum(acc, 1), edge < E, sem="relaxed"
        )
    if slot == 3:
        if Intervals:
            ptr = Table + cell[:, None] * (4 * D) + c * F + f[None, :]
            mask = (edge < E)[:, None] & (f < F)[None, :]
            b = tl.load(ptr + D, mask, 0)
            cc = tl.load(ptr + 2 * D, mask, 0)
            d = tl.load(ptr + 3 * D, mask, 0)
            tl.atomic_add(
                distance_grad + bond,
                tl.sum(
                    tl.where(mask, acc * (b + h * (2 * cc + 3 * h * d)) * Scale, 0), 1
                ),
                edge < E,
                sem="relaxed",
            )
        else:
            tl.atomic_add(
                weights + (bond[:, None] * dims[3] + c) * F + f[None, :],
                acc,
                (edge < E)[:, None] & (f < F)[None, :],
                sem="relaxed",
            )
    if slot == 4:
        tl.atomic_add(
            moments + src * dims[4] + c, tl.sum(acc, 1), edge < E, sem="relaxed"
        )
    if slot == 5:
        tl.atomic_add(
            moment_weights + (src[:, None] * dims[5] + c) * F + f[None, :],
            acc,
            (edge < E)[:, None] & (f < F)[None, :],
            sem="relaxed",
        )
