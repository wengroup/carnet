"""Direct collinear mixing with one weight per rank, sector and carrier."""

import torch


def mix_by_rank(features, weights, backend):
    """Mix even and odd sectors with compact rank weights on a CUDA backend.

    Args:
        features: FP32 features shaped (atoms, 2, channels, components), with consecutive ranks from zero.
        weights: FP32 weights shaped (atoms, 2, 2, ranks, channels).
        backend: Explicit GPU backend, either Triton or TileLang.

    Returns:
        A tensor with the same shape as features.
    """
    if not (features.is_cuda and features.dtype == weights.dtype == torch.float32):
        raise ValueError(
            "GPU collinear mixing requires CUDA float32; use collinear_mixing='torch' otherwise"
        )

    return _Contract.apply(features, weights, 0, weights.shape[3], backend)


class _Contract(torch.autograd.Function):
    # Slots 0, 1, 2 denote output features, input features and rank weights.
    # Each adjoint contracts the other two slots in ascending slot order.
    @staticmethod
    def forward(ctx, a, b, out, ranks, backend):
        ctx.save_for_backward(a, b)
        ctx.options = (out, ranks, backend)
        n, _, channels, components = a.shape
        shape = (n, 2, 2, ranks, channels) if out == 2 else a.shape
        result = a.new_empty(shape)
        if not result.numel():
            return result.zero_()
        a, b = a.contiguous(), b.contiguous()
        with torch.cuda.device(a.device):
            if backend == "triton":
                from ._collinear_triton import contract

                block = 128
                grid = ((n * channels + block - 1) // block, ranks)
                contract[grid](
                    a,
                    b,
                    result,
                    n,
                    components,
                    channels,
                    ranks,
                    out,
                    block,
                )
            else:
                from ._collinear_tilelang import contract

                contract(channels, ranks, out)(a, b, result)

        return result

    @staticmethod
    def backward(ctx, grad):
        a, b = ctx.saved_tensors
        out, ranks, backend = ctx.options
        slots = [i for i in range(3) if i != out]
        values = {slots[0]: a, slots[1]: b, out: grad}

        def adjoint(slot):
            operands = [values[i] for i in range(3) if i != slot]
            return _Contract.apply(*operands, slot, ranks, backend)

        return (
            adjoint(slots[0]) if ctx.needs_input_grad[0] else None,
            adjoint(slots[1]) if ctx.needs_input_grad[1] else None,
            None,
            None,
            None,
        )
