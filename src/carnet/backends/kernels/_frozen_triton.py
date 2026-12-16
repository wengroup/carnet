"""Model-only frozen radial lookup in each of the four sparse edge contractions."""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from natto.ops.codegen import compile_source, emit
from torch.autograd.function import once_differentiable


@triton.jit
def poly(
    T,
    base,
    h,
    component,
    ff,
    F: tl.constexpr,
    D: tl.constexpr,
    derivative: tl.constexpr,
    scale: tl.constexpr,
):
    ptr = T + base * (4 * D) + component * F + ff
    a1 = tl.load(ptr + D)
    a2 = tl.load(ptr + 2 * D)
    a3 = tl.load(ptr + 3 * D)
    if derivative:
        return (a1 + h * (2 * a2 + 3 * h * a3)) * scale
    else:
        return tl.load(ptr) + h * (a1 + h * (a2 + h * a3))


@lru_cache(maxsize=128)
def factory(plan, out, inputs):
    lines = [
        "@triton.jit",
        "def kern(O,X,Y,G,R,T,I,J,M,C, sx0:tl.constexpr,sx1:tl.constexpr,sx2:tl.constexpr,sg0:tl.constexpr,sg1:tl.constexpr,sg2:tl.constexpr,sy0:tl.constexpr,sy1:tl.constexpr,F:tl.constexpr,D:tl.constexpr,scale:tl.constexpr,N:tl.constexpr,B:tl.constexpr):",
        "    e=tl.program_id(0)",
        "    ff=tl.program_id(1)*B+tl.arange(0,B)",
        "    i=tl.load(I+e).to(tl.int64)",
        "    j=tl.load(J+e).to(tl.int64)",
        "    m=tl.load(M+e).to(tl.int64)",
        "    t=tl.load(R+m)*scale",
        "    base=tl.minimum(tl.maximum(t.to(tl.int32),0),N-1)",
        "    h=t-base",
    ]

    def ld(slot, col):
        key = inputs[slot]
        if key == "w":
            return f"poly(T,base,h,{col},ff,F,D,False,scale)"
        if key == "y":
            return f"tl.load(Y+e*sy0+{col}*sy1)"
        if key == "x":
            return f"tl.load(X+j*sx0+ff*sx1+{col}*sx2)"
        return f"tl.load(G+i*sg0+ff*sg1+{col}*sg2)"

    width = len(plan)
    if out == "w":
        lines.append("    total=tl.full((B,),0,tl.float32)")
    for c, groups in enumerate(plan):
        if not groups:
            continue
        lines.extend(
            "    " + line for line in emit(groups, ld, lambda k: f"tl.load(C+{k})")
        )
        if out in ("g", "x"):
            row = "i" if out == "g" else "j"
            lines.append(
                f'    tl.atomic_add(O+({row}*{width}+{c})*F+ff,value,sem="relaxed")'
            )
        elif out == "y":
            lines.append(
                f'    tl.atomic_add(O+e*{width}+{c},tl.sum(value,0),sem="relaxed")'
            )
        else:
            lines.append(f"    total+=value*poly(T,base,h,{c},ff,F,D,True,scale)")
    if out == "w":
        lines.append('    tl.atomic_add(O+m,tl.sum(total,0),sem="relaxed")')
    return compile_source(
        "\n".join(lines) + "\n",
        dict(__name__=__name__, tl=tl, triton=triton, poly=poly),
        "kern",
    )


def launch(slot, x, y, r, t, receiver, sender, pair, table, cutoff, g=None):
    atoms, f, _ = x.shape
    plan, inputs = table.for_slot(slot)
    width = len(plan)
    if slot in ("g", "x"):
        # Adjacent lanes add to adjacent channels. Keep the public (N, F, D) axes.
        result = x.new_zeros((atoms, width, f)).transpose(1, 2)
    else:
        result = x.new_zeros(y.shape if slot == "y" else r.shape)
    g = x if g is None else g
    if pair.shape[0] == 0:
        return result
    # Select a divisor of F so every lane owns a valid channel.
    block = min(32, f & -f)
    pair = pair.contiguous()
    r = r.contiguous()
    factory(plan, slot, inputs)[(pair.shape[0], f // block)](
        result,
        x,
        y,
        g,
        r,
        t,
        receiver,
        sender,
        pair,
        table.coefficients,
        *x.stride(),
        *g.stride(),
        *y.stride(),
        f,
        t.shape[-1],
        len(t) / cutoff,
        len(t),
        block,
        num_warps=1,
    )
    return result


class Message(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, r, t, receiver, sender, pair, table, cutoff):
        receiver, sender = receiver.contiguous(), sender.contiguous()
        ctx.save_for_backward(x, y, r, t, receiver, sender, pair)
        ctx.table = table
        ctx.cutoff = cutoff
        return launch("g", x, y, r, t, receiver, sender, pair, table, cutoff)

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        data = ctx.saved_tensors
        return (
            tuple(
                launch(s, *data, ctx.table, ctx.cutoff, g) if need else None
                for s, need in zip(("x", "y", "w"), ctx.needs_input_grad[:3])
            )
            + (None,) * 6
        )


@triton.jit
def _radial_lookup(
    Q,
    C,
    Grad,
    Out,
    D: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    # The flattened edge-by-channel tensor can exceed 2**31 elements.
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    q = tl.load(Q + row)
    cell = tl.minimum(q.to(tl.int32), N - 1)
    h = q - cell
    ptr = C + cell * (4 * D) + col
    mask = col < D
    b = tl.load(ptr + D, mask, 0)
    c = tl.load(ptr + 2 * D, mask, 0)
    d = tl.load(ptr + 3 * D, mask, 0)
    if BACKWARD:
        grad = tl.load(Grad + row * D + col, mask, 0)
        tl.store(
            Out + row * tl.num_programs(1) + tl.program_id(1),
            tl.sum(grad * (b + h * (2 * c + 3 * h * d)), 0),
        )
    else:
        a = tl.load(ptr, mask, 0)
        tl.store(Out + row * D + col, a + h * (b + h * (c + h * d)), mask)


class RadialLookup(torch.autograd.Function):
    """Interpolate all spatial path channels with gradients for distances."""

    @staticmethod
    def forward(ctx, q, coefficients):
        width = coefficients.shape[-1]
        grid = (q.numel(), triton.cdiv(width, 128))
        output = q.new_empty((q.numel(), width))
        q = q.contiguous()
        if q.numel():
            _radial_lookup[grid](
                q, coefficients, output, output, width, len(coefficients), 128, False
            )
        ctx.save_for_backward(q, coefficients)

        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        q, coefficients = ctx.saved_tensors
        width = coefficients.shape[-1]
        grid = (q.numel(), triton.cdiv(width, 128))
        partial = q.new_empty(grid)
        if q.numel():
            _radial_lookup[grid](
                q,
                coefficients,
                grad.contiguous(),
                partial,
                width,
                len(coefficients),
                128,
                True,
            )

        return partial.sum(1), None
