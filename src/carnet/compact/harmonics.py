"""Compact Cartesian harmonics of edge directions."""

import torch
from torch import Tensor

from carnet.compact.operators import ExactBuffers, block_diag, harmonic


class Harmonics(ExactBuffers):
    """Compact Cartesian harmonics of weights 0, ..., L of unit vectors.

    Weight l is the Legendre-normalized harmonic of natto, in compact
    coordinates. It is a polynomial in the components of the unit vector: each
    degree-l monomial x^a y^b z^c is formed once from powers of x, y and z, and
    one matrix product applies the trace projection and the multiplicity of
    every monomial. No 3^l polyadic is built.

    Args:
        L: Maximum weight.
    """

    def __init__(self, L: int):
        super().__init__()
        self.L = L

        matrices, exponents = [], []
        for l in range(L + 1):
            matrix, monomials = harmonic(l)
            matrices.append(matrix)
            exponents.extend(monomials)
        exponents = torch.tensor(exponents, dtype=torch.long)  # (M, 3)

        self.register_buffer("exponents", exponents, persistent=False)
        # (M, W_L), so that out = monomials @ H
        self.register_exact("H", block_diag(matrices).T.contiguous())

    def forward(self, n: Tensor) -> Tensor:
        """
        Args:
            n: Unit vectors. Shape (..., 3).

        Returns:
            Compact harmonics. Shape (..., (L + 1)^2).
        """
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
