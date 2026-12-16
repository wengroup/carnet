"""Metric-correct layer normalization of compact feature tensors."""

import torch
from natto.ops import ExactBuffers, metric, rank_slice, slice_sizes
from torch import Tensor, nn

#: How the squared Frobenius norm of a weight-l block is divided:
#: ``norm`` not at all, ``component`` by 2l + 1 (mean square per independent
#: component), ``cartesian_component`` by 3^l (the mean over the full array,
#: which is what CarNet's full-array ``component`` normalization computes).
NORMALIZATIONS = ("norm", "component", "cartesian_component")


class LayerNorm(ExactBuffers):
    """Layer norm with statistics over channels, separately for each weight.

    For weight l, the invariant ``s_l = mean_F(q^T G_l q / c_l) + eps`` sets the
    scale ``x / sqrt(s_l)``, where G_l is the compact metric and c_l is fixed
    by ``normalization``. Scalars are centered over channels first, and the
    affine bias goes to the scalars of sector 0 only (CarNet's full-array layer
    norm adds it to every sector, which breaks inversion parity for Nz = 2). Using q^T G_l q, not the sum of squares of the stored values,
    is what makes the statistic rotation invariant.

    Args:
        dim: Number of channels F.
        L: Maximum weight.
        affine: Learn a per-channel, per-weight scale and a scalar bias.
        normalization: One of ``NORMALIZATIONS``.
        eps: Stabilizer.
    """

    def __init__(
        self,
        dim: int,
        L: int,
        affine: bool = True,
        normalization: str = "component",
        eps: float = 1e-5,
    ):
        super().__init__()
        if normalization not in NORMALIZATIONS:
            raise ValueError(f"normalization must be one of {NORMALIZATIONS}")
        self.dim = dim
        self.L = L
        self.eps = eps
        self.normalization = normalization

        sizes = slice_sizes(L)
        divisors = {
            "norm": [1] * (L + 1),
            "component": sizes,
            "cartesian_component": [3**l for l in range(L + 1)],
        }[normalization]
        for l in range(L + 1):
            self.register_exact(f"G_{l}", metric(l) / divisors[l])
        self.register_buffer("sizes", torch.tensor(sizes), persistent=False)

        if affine:
            self.a = nn.Parameter(torch.ones(dim, L + 1))
            self.b = nn.Parameter(torch.zeros(dim, 1))
        else:
            self.register_parameter("a", None)
            self.register_parameter("b", None)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (..., Nz, F, (L + 1)^2).

        Returns:
            The normalized tensor, same shape.
        """
        out = []
        for l in range(self.L + 1):
            data = x[..., rank_slice(l)]
            if l == 0:
                data = data - data.mean(dim=-2, keepdim=True)
            G = self.exact(f"G_{l}", data)
            sq = ((data @ G) * data).sum(dim=-1, keepdim=True)  # (..., Nz, F, 1)
            scale = torch.sqrt(sq.mean(dim=-2, keepdim=True) + self.eps)
            out.append(data / scale)
        out = torch.cat(out, dim=-1)

        if self.a is not None:
            out = out * torch.repeat_interleave(
                self.a, self.sizes, dim=1, output_size=out.shape[-1]
            )
            # the bias is an invariant, so it goes to the even sector only
            bias = torch.zeros_like(out[..., :1])
            bias[..., 0, :, :] = self.b
            out = torch.cat([out[..., :1] + bias, out[..., 1:]], dim=-1)
        return out
