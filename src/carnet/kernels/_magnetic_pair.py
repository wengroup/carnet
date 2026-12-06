"""Tiled composition of the first spatial and sender-moment tensor products."""

from collections import defaultdict
from functools import lru_cache
from typing import NamedTuple

import torch
from torch.autograd.function import once_differentiable


class SpatialSpline(NamedTuple):
    """Clamped bond distances and the frozen spatial cubic table."""

    distances: torch.Tensor
    coefficients: torch.Tensor
    cutoff: float
    first_layer_tile: tuple[int, int] | None


def tiled_pair(
    spatial,
    moment,
    edges,
    sender,
    angles,
    weights,
    moment_angles,
    moment_weights,
    reciprocal,
):
    """Accumulate directed first-layer features into their receiver atoms."""
    spline = weights if isinstance(weights, SpatialSpline) else None
    weights = spline.distances if spline is not None else weights
    if not sender.is_cuda or any(
        value.dtype != torch.float32
        for value in (sender, angles, weights, moment_angles, moment_weights)
    ):
        raise ValueError("The tiled first layer requires CUDA float32 operands")
    dst, src = edges
    bond = (
        torch.arange(len(dst), device=dst.device)
        if reciprocal is None
        else reciprocal.weight_rows.for_kernel(len(dst), len(weights), dst.device)
    )
    tables = (
        spatial.contraction_table(1, 1, weights),
        moment.contraction_table(1, moment_weights.shape[1], moment_weights),
    )
    widths, schedules = _schedule(*tables, sender.device)
    operands = tuple(
        t.contiguous()
        for t in (
            sender.transpose(1, 2),
            angles.unsqueeze(-1),
            weights if spline is not None else weights.flatten(1, 2),
            moment_angles.unsqueeze(-1),
            moment_weights.flatten(1, 2),
        )
    )
    channels = sender.shape[1]
    shapes = ((len(sender), widths[0], channels), *(t.shape for t in operands))
    maps = tuple(row.to(dtype=torch.int64).contiguous() for row in (dst, src, bond))
    meta = spatial.backend.name, widths, schedules, maps, shapes
    if spline is None:
        result = _Pair.apply(meta, 0, *operands)
    else:
        result = _FrozenPair.apply(
            (
                widths,
                schedules,
                maps,
                shapes[0],
                spline.coefficients,
                spline.cutoff,
                spline.first_layer_tile,
            ),
            *operands,
        )

    return result.reshape(len(sender), 2, widths[0] // 2, channels).transpose(2, 3)


@lru_cache(maxsize=16)
def _schedule(spatial, moment, device):
    # Join coefficients on the spatial output component consumed by the second TP.
    by_component = defaultdict(list)
    for (weight, component, feature, angle), value in zip(
        spatial.component_indices, spatial.coef.tolist(), strict=True
    ):
        by_component[component].append((feature, angle, weight, value))
    terms = []
    for (moment_weight, output, component, angle), value in zip(
        moment.component_indices, moment.coef.tolist(), strict=True
    ):
        for feature, direction, weight, factor in by_component[component]:
            terms.append(
                (
                    (output, feature, direction, weight, angle, moment_weight),
                    value * factor,
                )
            )
    widths = (
        moment.sizes["a"],
        spatial.sizes["b"],
        spatial.sizes["c"],
        spatial.sizes["q"],
        moment.sizes["c"],
        moment.sizes["q"],
    )
    schedules = []
    for slot, width in enumerate(widths):
        ordered = sorted(terms, key=lambda term: term[0][slot])
        indices = torch.tensor(
            [row for row, _ in ordered], dtype=torch.int32, device=device
        ).reshape(-1, 6)
        coefficients = torch.tensor(
            [v for _, v in ordered], dtype=torch.float32, device=device
        )
        offsets = [0] * (width + 1)
        for row, _ in ordered:
            offsets[row[slot] + 1] += 1
        from itertools import accumulate

        start = torch.tensor(
            list(accumulate(offsets)), dtype=torch.int32, device=device
        )
        schedules.append((indices, coefficients, start))

    return widths, schedules


class _Pair(torch.autograd.Function):
    """Each adjoint contracts the same multilinear form into a different slot."""

    @staticmethod
    def forward(ctx, meta, slot, *inputs):
        backend, widths, schedules, maps, shapes = meta
        ctx.meta, ctx.slot = meta, slot
        ctx.save_for_backward(*inputs)
        output = inputs[0].new_zeros(shapes[slot])
        channels = shapes[0][-1]
        indices, coefficients, start = schedules[slot]
        if not len(maps[0]) or not len(indices):
            return output
        operands = list(inputs)
        operands.insert(slot, output)
        args = (*operands, *maps, indices, coefficients, start)
        if backend == "triton":
            from ._magnetic_pair_triton import kernel

            grid = ((len(maps[0]) + 3) // 4, (channels + 31) // 32, widths[slot])
            kernel[grid](*args, len(maps[0]), channels, widths, slot)
        else:
            from ._magnetic_pair_tilelang import kernel

            kernel(channels, widths, len(indices), slot)(*args)

        return output

    @staticmethod
    def backward(ctx, grad):
        operands = list(ctx.saved_tensors)
        operands.insert(ctx.slot, grad.contiguous())
        gradients = []
        for slot in range(6):
            if slot == ctx.slot:
                continue
            value = None
            if ctx.needs_input_grad[2 + len(gradients)]:
                value = _Pair.apply(
                    ctx.meta, slot, *operands[:slot], *operands[slot + 1 :]
                )
            gradients.append(value)

        return None, None, *gradients


class _FrozenPair(torch.autograd.Function):
    """Evaluate the spatial spline inside the tiled pair and its first adjoints."""

    @staticmethod
    def forward(ctx, meta, *inputs):
        ctx.meta = meta
        ctx.save_for_backward(*inputs)
        out = inputs[0].new_zeros(meta[3])
        _launch_frozen(meta, 0, [out, *inputs], out)

        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        grad = grad.contiguous()
        inputs = ctx.saved_tensors
        gradients = []
        for slot, x in enumerate(inputs, 1):
            result = None
            if ctx.needs_input_grad[slot]:
                result = torch.zeros_like(x)
                operands = [grad, *inputs]
                # The radial adjoint reads distances and accumulates to a separate buffer.
                if slot != 3:
                    operands[slot] = result
                _launch_frozen(ctx.meta, slot, operands, result)
            gradients.append(result)

        return None, *gradients


def _launch_frozen(meta, slot, operands, dest):
    from ._magnetic_pair_triton import kernel

    widths, schedules, maps, (_, _, channels), coeff, cutoff, (be, bf) = meta
    events = len(maps[0])
    if events:
        grid = ((events + be - 1) // be, (channels + bf - 1) // bf, widths[slot])
        kernel[grid](
            *operands,
            *maps,
            *schedules[slot],
            events,
            channels,
            widths,
            slot,
            dest,
            coeff,
            len(coeff),
            len(coeff) / cutoff,
            be,
            bf,
        )
