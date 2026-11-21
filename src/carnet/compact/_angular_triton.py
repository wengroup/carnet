"""Expand Cartesian harmonics between reciprocal physical edges."""

import torch
import triton
import triton.language as tl


@triton.jit
def _parity(component):
    # Rank l occupies compact components [l**2, (l+1)**2).
    rank = tl.sqrt(component.to(tl.float32)).to(tl.int32)
    return tl.where(rank & 1, -1.0, 1.0)


@triton.jit
def _transfer(
    source,
    target,
    representatives,
    reverse,
    rows,
    pairs,
    width: tl.constexpr,
    stride_row,
    stride_component,
    expand: tl.constexpr,
    block: tl.constexpr,
):
    k = tl.program_id(0) * block + tl.arange(0, block)
    row, component = k // width, k % width
    first = tl.load(representatives + row, row < rows, 0).to(tl.int64)
    second = tl.load(reverse + row, row < pairs, 0).to(tl.int64)
    sign = _parity(component)
    if expand:
        value = tl.load(
            source + row.to(tl.int64) * stride_row + component * stride_component,
            row < rows,
            0,
        )
        tl.store(target + first * width + component, value, row < rows)
        tl.store(target + second * width + component, sign * value, row < pairs)
    else:
        a = tl.load(
            source + first * stride_row + component * stride_component, row < rows, 0
        )
        b = tl.load(
            source + second * stride_row + component * stride_component, row < pairs, 0
        )
        tl.store(target + k, a + sign * b, row < rows)


class _Transfer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, source, representatives, reverse, expand):
        ctx.save_for_backward(representatives, reverse)
        ctx.expand = expand
        rows, pairs = len(representatives), len(reverse)
        width = source.shape[1]
        target = source.new_empty((rows + pairs if expand else rows, width))
        if rows:
            with torch.cuda.device(source.device):
                _transfer[(triton.cdiv(rows * width, 256),)](
                    source,
                    target,
                    representatives,
                    reverse,
                    rows,
                    pairs,
                    width,
                    *source.stride(),
                    expand,
                    256,
                )

        return target

    @staticmethod
    def backward(ctx, grad):
        # The gather and its transpose alternate for force-loss double backward.
        return (
            _Transfer.apply(grad, *ctx.saved_tensors, not ctx.expand),
            None,
            None,
            None,
        )


def expand_harmonics(values, mapping):
    """Restore directed rows with the parity of each harmonic rank.

    Args:
        values: Compact harmonics of the representative edges, in mapping order.
        mapping: Reciprocal edge metadata on the same CUDA device.

    Returns:
        Harmonics in the original directed edge order.
    """
    return _Transfer.apply(
        values, mapping.representative_edge, mapping.reverse_edge, True
    )
