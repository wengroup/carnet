"""Model-only frozen radial lookup in each of the four sparse edge contractions."""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from natto.ops.codegen import compile_source, emit, expressions
from natto.ops.fused import INDEX, SLOTS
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
                f'    tl.atomic_add(O+({row}*F+ff)*{width}+{c},value,sem="relaxed")'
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


def launch(slot, x, y, r, t, idx, pair, table, cutoff, g=None):
    atoms, f, _ = x.shape
    width = table.sizes[INDEX[slot]]
    inputs = tuple(s for s in SLOTS if s != slot)
    plan = expressions(
        table.component_indices,
        "qabc".index(INDEX[slot]),
        tuple("qabc".index(INDEX[s]) for s in inputs),
        width,
    )
    shapes = {"g": (atoms, f, width), "x": x.shape, "y": y.shape, "w": r.shape}
    result = x.new_zeros(shapes[slot])
    g = x if g is None else g
    if not len(pair):
        return result
    # Select a divisor of F so every lane owns a valid channel.
    block = min(32, f & -f)
    idx = idx.contiguous()
    pair = pair.contiguous()
    r = r.contiguous()
    factory(plan, slot, inputs)[(len(pair), f // block)](
        result,
        x,
        y,
        g,
        r,
        t,
        idx[0],
        idx[1],
        pair,
        table.exact("coef", x),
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
    def forward(ctx, x, y, r, t, idx, pair, table, cutoff):
        ctx.save_for_backward(x, y, r, t, idx, pair)
        ctx.table = table
        ctx.cutoff = cutoff
        return launch("g", x, y, r, t, idx, pair, table, cutoff)

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        data = ctx.saved_tensors
        return (
            tuple(
                launch(s, *data, ctx.table, ctx.cutoff, g) if need else None
                for s, need in zip(("x", "y", "w"), ctx.needs_input_grad[:3])
            )
            + (None,) * 5
        )
