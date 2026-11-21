"""Radial SiLU derivatives for compact force training."""

import torch
from torch import nn
from torch.nn import functional as F


def radial_activation(mode):
    """Choose the activation used by the compact radial network."""
    if mode == "torch":
        return nn.SiLU()
    if mode not in ("triton", "tilelang"):
        raise ValueError(f"Unknown radial SiLU backend {mode!r}")

    return _RadialSiLU(mode)


class _RadialSiLU(nn.Module):
    def __init__(self, backend):
        super().__init__()
        self.backend = backend

    def forward(self, x):
        if not (
            self.training and x.requires_grad and torch.is_grad_enabled() and x.numel()
        ):
            return F.silu(x)
        if not (x.is_cuda and x.dtype == torch.float32 and x.is_contiguous()):
            raise ValueError(
                f"radial_silu={self.backend!r} requires contiguous CUDA float32 activations for training; select radial_silu='torch' for other inputs"
            )
        if self.backend == "triton":
            from ._silu_triton import launch
        else:
            from ._silu_tilelang import launch

        return _Activation.apply(x, launch)


class _Activation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, launch):
        ctx.launch = launch
        ctx.save_for_backward(x)

        return F.silu(x)

    @staticmethod
    def backward(ctx, grad):
        return _FirstDerivative.apply(ctx.saved_tensors[0], grad, ctx.launch), None


class _FirstDerivative(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, grad, launch):
        ctx.launch = launch
        ctx.save_for_backward(x, grad)
        result = torch.empty_like(x)
        with torch.cuda.device(x.device):
            launch(x, grad.contiguous(), result)

        return result

    @staticmethod
    def backward(ctx, upstream):
        x, grad = ctx.saved_tensors
        if torch.is_grad_enabled():
            # Preserve autograd history when callers request higher derivatives.
            p = x.sigmoid()
            v = p * (1 - p)

            return (
                upstream * grad * v * (2 + x * (1 - 2 * p)),
                upstream * (p + x * v),
                None,
            )
        dx, dg = torch.empty_like(x), torch.empty_like(x)
        with torch.cuda.device(x.device):
            ctx.launch(x, grad.contiguous(), dg, upstream.contiguous(), dx)

        return dx, dg, None
