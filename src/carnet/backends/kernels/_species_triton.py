"""Species-grouped FP32 channel mixing for the Triton backbone."""

import torch
import triton
import triton.language as tl

from carnet.module.linear import SlicedLinearMap2, SlicedLinearMap3


class SpeciesGroups:
    """Share a device-side permutation across channel maps in one backbone call.

    Args:
        atom_type: Consecutive species indices for this graph, shape (N,).
        species: Number of species in the model, including absent species.
    """

    def __init__(self, atom_type, species):
        self.types = atom_type
        self.species = species
        self.plans = {}
        self.order = None

    def apply(self, module, x):
        """Mix each rank separately with full or scaled species weights.

        Args:
            module: A sliced channel map from the backbone.
            x: Features with shape (atoms, sectors, channels, components).

        Returns:
            Mixed features in the original atom order.
        """
        if not isinstance(module, (SlicedLinearMap2, SlicedLinearMap3)):
            return module(x, self.types)
        scaled = isinstance(module, SlicedLinearMap3)

        parts = []
        for layer, sl in zip(module.linear, module.slices, strict=True):
            part = x[..., sl]
            n, z, f, t = part.shape
            rows = z * t
            plan = self._plan(rows)
            columns = part.transpose(2, 3).reshape(n * rows, f)
            # For a scaled map, apply both diagonal factors in the tile.
            # No per-species copy of the shared matrix is needed.
            left = layer.scale_out if scaled else None
            right = layer.scale_in if scaled else None
            y = _Map.apply(columns, layer.weight, layer.bias, left, right, plan, rows)
            parts.append(y.reshape(n, z, t, f))

        # Keep channels contiguous so the next product can flatten sectors
        # and components without packing the features again.
        mixed = parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)

        return mixed.transpose(2, 3)

    def _plan(self, rows):
        if self.order is None:
            keys, self.order = self.types.sort()
            boundaries = torch.arange(1, self.species + 1, device=keys.device)
            self.ends = torch.searchsorted(keys, boundaries)
            self.counts = torch.diff(self.ends, prepend=self.ends.new_zeros(1))
        if rows not in self.plans:
            tiles = ((self.counts * rows + 63) // 64).cumsum(0)
            self.plans[rows] = (self.order, self.ends * rows, tiles, self.types)

        return self.plans[rows]


class _Map(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias, left, right, plan, rows):
        # An input adjoint only needs the matrix and scales.
        need_x = ctx.needs_input_grad[1] or any(ctx.needs_input_grad[3:5])
        ctx.save_for_backward(x if need_x else None, w, left, right)
        ctx.plan = plan
        ctx.rows = rows
        order, ends, tiles, _ = plan
        s = len(ends)
        f = x.size(1)
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        # At most one partial tile per species. Extra programs exit on device.
        # Use a narrower output tile when it avoids a partial 64-wide tile.
        width = 64 if f % 64 == 0 else 32
        grid = (triton.cdiv(len(x), 64) + s, (f + width - 1) // width)
        with torch.cuda.device(x.device):
            _blocks[grid](
                x.contiguous(),
                w,
                order,
                ends,
                tiles,
                out,
                bias,
                left,
                right,
                rows,
                f,
                w.stride(0) if w.ndim == 3 else 0,
                w.stride(-2),
                w.stride(-1),
                s,
                triton.next_power_of_2(s),
                64,
                width,
                num_warps=2,
            )

        return out

    @staticmethod
    def backward(ctx, g):
        x, w, left, right = ctx.saved_tensors
        plan, rows = ctx.plan, ctx.rows
        dx = dw = db = None
        if ctx.needs_input_grad[0]:
            dx = _Map.apply(g, w.transpose(-1, -2), None, right, left, plan, rows)
        if left is not None and x is not None:
            dw, dl, dr, db = _ScaledGrad.apply(
                g, x, w, left, right, plan, rows, ctx.needs_input_grad[2]
            )

            return dx, dw, db, dl, dr, None, None

        if ctx.needs_input_grad[1]:
            dw = _Outer.apply(g, x, plan, rows)
        if ctx.needs_input_grad[2]:
            # Only the even scalar row receives a bias.
            db = g.new_zeros(len(plan[1]), g.size(1)).index_add(0, plan[3], g[::rows])

        return dx, dw, db, None, None, None, None


def _gradient_grid(groups, f):
    # CUDA limits grid.y to 65535. Fold one weight axis into grid.x when needed.
    axis = (f + 31) // 32
    if axis * axis > 65535:
        return groups * axis, axis

    return groups, axis * axis


class _Outer(torch.autograd.Function):
    """Accumulate per-species weight gradients with differentiable adjoints."""

    @staticmethod
    def forward(ctx, g, x, plan, rows):
        ctx.save_for_backward(g, x)
        ctx.plan = plan
        ctx.rows = rows
        f = x.size(1)
        s = len(plan[1])
        out = x.new_zeros(s, f, f)
        splits = 16 if s > 8 else 32
        with torch.cuda.device(x.device):
            _reduce[(*_gradient_grid(s, f), splits)](
                g.contiguous(), x.contiguous(), *plan[:2], out, rows, f, splits, s
            )

        return out

    @staticmethod
    def backward(ctx, u):
        g, x = ctx.saved_tensors
        args = (None, None, None, ctx.plan, ctx.rows)
        dg = _Map.apply(x, u, *args)
        dx = _Map.apply(g, u.transpose(1, 2), *args)

        return dg, dx, None, None


class _ScaledGrad(torch.autograd.Function):
    """Reduce shared weight, species scale and scalar bias gradients together."""

    @staticmethod
    def forward(ctx, g, x, w, left, right, plan, rows, bias):
        ctx.save_for_backward(g, x, w, left, right)
        ctx.meta = plan, rows
        f = x.size(1)
        dw = x.new_zeros(f, f)
        dl, dr = torch.zeros_like(left), torch.zeros_like(right)
        db = torch.zeros_like(left) if bias else None
        order, ends, tiles, _ = plan
        with torch.cuda.device(x.device):
            _scaled_grad[_gradient_grid(triton.cdiv(len(x), 64) + len(ends), f)](
                g.contiguous(),
                x.contiguous(),
                w,
                left,
                right,
                order,
                ends,
                tiles,
                dw,
                dl,
                dr,
                db,
                rows,
                f,
                w.stride(0),
                w.stride(1),
                len(ends),
                triton.next_power_of_2(len(ends)),
                num_warps=2,
            )

        return dw, dl, dr, db

    @staticmethod
    def backward(ctx, uw, ul, ur, ub):
        # Only used if the first derivative explicitly targets model parameters.
        # Force training differentiates the input adjoint instead.
        g, x, w, left, right = ctx.saved_tensors
        plan, rows = ctx.meta
        idx = plan[3].repeat_interleave(rows)
        a, b = right[idx], left[idx]
        da, db = ur[idx], ul[idx]
        dg = (x * a) @ uw.T * b + (x * da) @ w.T * b + (x * a) @ w.T * db
        if ub is not None:
            dg[::rows] += ub[plan[3]]
        dx = (g * b) @ uw * a + (g * b) @ w * da + (g * db) @ w * a
        dw = (g * b).T @ (x * da) + (g * db).T @ (x * a)
        dl = torch.zeros_like(left).index_add(
            0, idx, g * ((x * a) @ uw.T + (x * da) @ w.T)
        )
        dr = torch.zeros_like(right).index_add(
            0, idx, x * ((g * b) @ uw + (g * db) @ w)
        )
        return dg, dx, dw, dl, dr, None, None, None


@triton.jit
def _blocks(
    X,
    W,
    Order,
    Ends,
    Tiles,
    Y,
    Bias,
    ScaleOut,
    ScaleIn,
    R: tl.constexpr,
    F: tl.constexpr,
    D: tl.constexpr,
    A: tl.constexpr,
    B: tl.constexpr,
    S: tl.constexpr,
    SPAN: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    block = tl.program_id(0)
    ids = tl.arange(0, SPAN)
    bounds = tl.load(Tiles + ids, ids < S, 2147483647)
    species = tl.sum((bounds <= block).to(tl.int32), 0)
    if species >= S:
        return
    if S * D >= 2147483648:
        species = species.to(tl.int64)
    start = tl.load(Ends + species - 1, species > 0, 0)
    stop = tl.load(Ends + species)
    first = tl.load(Tiles + species - 1, species > 0, 0)
    m = start + (block - first) * M + tl.arange(0, M)
    row = tl.load(Order + m // R, m < stop, 0) * R + m % R
    j = tl.program_id(1) * N + tl.arange(0, N)
    if F * F >= 2147483648:
        j = j.to(tl.int64)
    acc = tl.zeros((M, N), tl.float32)
    for i in range(0, F, 32):
        k = i + tl.arange(0, 32)
        if F * F >= 2147483648:
            k = k.to(tl.int64)
        if F % N == 0:
            x = tl.load(X + row[:, None] * F + k[None, :], m[:, None] < stop, 0.0)
            w = tl.load(W + species * D + k[:, None] * B + j[None, :] * A)
            if ScaleOut is not None:
                x *= tl.load(ScaleIn + species * F + k)[None, :]
        else:
            x = tl.load(
                X + row[:, None] * F + k[None, :],
                (m[:, None] < stop) & (k[None, :] < F),
                0.0,
            )
            w = tl.load(
                W + species * D + k[:, None] * B + j[None, :] * A,
                (k[:, None] < F) & (j[None, :] < F),
                0.0,
            )
            if ScaleOut is not None:
                x *= tl.load(ScaleIn + species * F + k, k < F, 0.0)[None, :]
        acc = tl.dot(x, w, acc, input_precision="ieee")
    valid = j < F if F % N else None
    if ScaleOut is not None:
        acc *= tl.load(ScaleOut + species * F + j, mask=valid)[None, :]
    if Bias is not None:
        bias = tl.load(Bias + species * F + j, mask=valid)
        acc += tl.where((m % R == 0)[:, None], bias[None, :], 0.0)
    if F % N == 0:
        tl.store(Y + row[:, None] * F + j[None, :], acc, m[:, None] < stop)
    else:
        tl.store(
            Y + row[:, None] * F + j[None, :], acc, (m[:, None] < stop) & valid[None, :]
        )


@triton.jit
def _gradient_tile(F: tl.constexpr):
    group = tl.program_id(0)
    tile = tl.program_id(1)
    axis: tl.constexpr = (F + 31) // 32
    if axis * axis > 65535:
        return group // axis, (group % axis) * axis + tile

    return group, tile


@triton.jit
def _reduce(
    G,
    X,
    Order,
    Ends,
    Out,
    R: tl.constexpr,
    F: tl.constexpr,
    SPLITS: tl.constexpr,
    S: tl.constexpr,
):
    species, tile = _gradient_tile(F)
    start = tl.load(Ends + species - 1, species > 0, 0)
    stop = tl.load(Ends + species)
    begin = start + tl.program_id(2) * 32
    if begin >= stop:
        return
    tiles_per_axis: tl.constexpr = (F + 31) // 32
    i = (tile // tiles_per_axis) * 32 + tl.arange(0, 32)
    j = (tile % tiles_per_axis) * 32 + tl.arange(0, 32)
    if F * F >= 2147483648:
        i = i.to(tl.int64)
    acc = tl.zeros((32, 32), tl.float32)
    for p in range(begin, stop, SPLITS * 32):
        m = p + tl.arange(0, 32)
        row = tl.load(Order + m // R, m < stop, 0) * R + m % R
        if F % 32 == 0:
            g = tl.load(G + row[:, None] * F + i[None, :], m[:, None] < stop, 0.0)
            x = tl.load(X + row[:, None] * F + j[None, :], m[:, None] < stop, 0.0)
        else:
            g = tl.load(
                G + row[:, None] * F + i[None, :],
                (m[:, None] < stop) & (i[None, :] < F),
                0.0,
            )
            x = tl.load(
                X + row[:, None] * F + j[None, :],
                (m[:, None] < stop) & (j[None, :] < F),
                0.0,
            )
        acc = tl.dot(tl.trans(g), x, acc, input_precision="ieee")
    if S * F * F >= 2147483648:
        species = species.to(tl.int64)
    tl.atomic_add(
        Out + species * F * F + i[:, None] * F + j[None, :],
        acc,
        mask=(i[:, None] < F) & (j[None, :] < F) if F % 32 else None,
        sem="relaxed",
    )


@triton.jit
def _scaled_grad(
    G,
    X,
    W,
    L,
    R,
    Order,
    Ends,
    Tiles,
    DW,
    DL,
    DR,
    DB,
    Rows: tl.constexpr,
    F: tl.constexpr,
    A: tl.constexpr,
    B: tl.constexpr,
    S: tl.constexpr,
    Span: tl.constexpr,
):
    block, tile = _gradient_tile(F)
    ids = tl.arange(0, Span)
    bounds = tl.load(Tiles + ids, ids < S, 2147483647)
    s = tl.sum((bounds <= block).to(tl.int32), 0)
    if s >= S:
        return
    start = tl.load(Ends + s - 1, s > 0, 0)
    stop = tl.load(Ends + s)
    first = tl.load(Tiles + s - 1, s > 0, 0)
    tiles_per_axis: tl.constexpr = (F + 31) // 32
    i = tile // tiles_per_axis * 32 + tl.arange(0, 32)
    j = tile % tiles_per_axis * 32 + tl.arange(0, 32)
    if F * F >= 2147483648:
        i = i.to(tl.int64)
        j = j.to(tl.int64)
    if F % 32 == 0:
        left = tl.load(L + s * F + i)
        right = tl.load(R + s * F + j)
        w = tl.load(W + i[:, None] * A + j[None, :] * B)
    else:
        left = tl.load(L + s * F + i, i < F, 0.0)
        right = tl.load(R + s * F + j, j < F, 0.0)
        w = tl.load(
            W + i[:, None] * A + j[None, :] * B,
            (i[:, None] < F) & (j[None, :] < F),
            0.0,
        )
    m = start + (block - first) * 64 + tl.arange(0, 64)
    row = tl.load(Order + m // Rows, m < stop, 0) * Rows + m % Rows
    if F % 32 == 0:
        g = tl.load(G + row[:, None] * F + i[None, :], m[:, None] < stop, 0.0)
        x = tl.load(X + row[:, None] * F + j[None, :], m[:, None] < stop, 0.0)
    else:
        g = tl.load(
            G + row[:, None] * F + i[None, :],
            (m[:, None] < stop) & (i[None, :] < F),
            0.0,
        )
        x = tl.load(
            X + row[:, None] * F + j[None, :],
            (m[:, None] < stop) & (j[None, :] < F),
            0.0,
        )
    # H = G^T X stays in registers. Contract H with W and the opposite
    # scale to get each scale gradient without dividing by a scale.
    h = tl.dot(tl.trans(g), x, input_precision="ieee")
    tl.atomic_add(
        DW + i[:, None] * F + j[None, :],
        h * left[:, None] * right[None, :],
        mask=(i[:, None] < F) & (j[None, :] < F) if F % 32 else None,
        sem="relaxed",
    )
    tl.atomic_add(
        DL + s * F + i,
        tl.sum(h * w * right[None, :], 1),
        mask=i < F if F % 32 else None,
        sem="relaxed",
    )
    tl.atomic_add(
        DR + s * F + j,
        tl.sum(h * w * left[:, None], 0),
        mask=j < F if F % 32 else None,
        sem="relaxed",
    )
    if DB is not None:
        if tile % tiles_per_axis == 0:
            tl.atomic_add(
                DB + s * F + i,
                tl.sum(tl.where((m % Rows == 0)[:, None], g, 0.0), 0),
                mask=i < F if F % 32 else None,
                sem="relaxed",
            )
