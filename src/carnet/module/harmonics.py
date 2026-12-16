"""Compact Cartesian harmonics of edge directions."""

import torch
from natto.ops import ExactBuffers, harmonic
from torch import Tensor


class Harmonics(ExactBuffers):
    """Evaluate Legendre-normalized compact Cartesian harmonics through rank L.

    Each rank is a homogeneous polynomial in the supplied vector. Pass unit
    directions for bond harmonics or scaled moments to retain their magnitude.

    Args:
        L: Maximum harmonic rank.
    """

    def __init__(self, L: int):
        super().__init__()
        self.L = L
        if L == 2:
            return

        matrices, exponents = [], []
        for ell in range(L + 1):
            matrix, monomials = harmonic(ell)
            matrices.append(torch.tensor(matrix))
            exponents.extend(monomials)
        exponents = torch.tensor(exponents, dtype=torch.long)  # (M, 3)

        self.register_buffer("exponents", exponents, persistent=False)
        # (M, W_L), so that out = monomials @ H
        self.register_exact("H", torch.block_diag(*matrices).T.contiguous())

    def forward(self, n: Tensor) -> Tensor:
        """
        Args:
            n: Cartesian vectors. Shape (..., 3).

        Returns:
            Compact harmonics. Shape (..., (L + 1)^2).
        """
        if self.L == 2:
            # Natto stores xx, xy, yy, xz, yz of (3 n n^T - |n|^2 I) / 2.
            # Keep the trace term for non-unit inputs such as magnetic moments.
            x, y, z = n.unbind(-1)
            xx, yy, zz = x.square(), y.square(), z.square()

            return torch.stack(
                (
                    torch.ones_like(x),
                    x,
                    y,
                    z,
                    xx - 0.5 * yy - 0.5 * zz,
                    1.5 * (x * y),
                    yy - 0.5 * xx - 0.5 * zz,
                    1.5 * (x * z),
                    1.5 * (y * z),
                ),
                dim=-1,
            )

        ones = torch.ones_like(n)
        powers = [ones]
        for _ in range(self.L):
            powers.append(powers[-1] * n)
        powers = torch.stack(powers, dim=-2)  # (..., L + 1, 3): powers[k, i] = n_i^k

        monomials = (
            powers[..., self.exponents[:, 0], 0]
            * powers[..., self.exponents[:, 1], 1]
            * powers[..., self.exponents[:, 2], 2]
        )  # (..., M)

        return monomials @ self.exact("H", n)
