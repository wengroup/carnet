"""Radial basis functions."""

from typing import Optional

import torch
from torch import Tensor, nn


class MagneticCollinearBasis(nn.Module):
    """Magnetic basis functions using Chebyshev polynomials of scalar magnetic moments.

    Unlike :class:`RadialBasis`, this is not distance-dependent and uses
    species-dependent learnable weights. Intended for collinear magnetic systems where
    magnetic moments are scalars (the component along the collinear axis).
    """

    def __init__(
        self,
        radial_basis_degree: int,
        m_min: Tensor,
        m_max: Tensor,
        num_atom_types: int,
    ):
        """
        Args:
            radial_basis_degree: Max degree of the Chebyshev polynomial. Total number
                of basis functions is ``radial_basis_degree + 1``.
            m_min: Minimum magnetic moment value for normalization. A 0-D tensor or a
                per-species 1-D tensor of shape ``(max_Z+1,)`` indexed by atomic number.
            m_max: Maximum magnetic moment value for normalization. 0-D or per-species
                ``(max_Z+1,)`` tensor, like ``m_min``.
            num_atom_types: Number of atom types.
        """
        super().__init__()
        self.num_atom_types = num_atom_types
        self.radial_basis_degree = radial_basis_degree
        self.register_buffer(
            "output_dim", torch.tensor(radial_basis_degree + 1, dtype=torch.int)
        )

        self.basis = ChebyshevBasis(
            degree=radial_basis_degree, r_max=m_max, r_min=m_min
        )

        # Species-dependent learnable weights: shape (num_atom_types, degree+1)
        self.c = nn.Parameter(torch.empty(num_atom_types, radial_basis_degree + 1))
        k = (1 / (radial_basis_degree + 1)) ** 0.5
        nn.init.uniform_(self.c, -k, k)

    def forward(
        self, magmom: Tensor, atom_type: Tensor, atomic_number: Tensor = None
    ) -> Tensor:
        """
        Args:
            magmom: Scalar magnetic moments per atom. Shape (Na,).
            atom_type: Atom types (consecutive 0..num_atom_types-1). Shape (Na,).
                Selects the learnable per-species weights ``c``.
            atomic_number: Atomic number of each atom. Shape (Na,). Selects the
                per-species normalization bounds (m_min/m_max); only required when
                these are per-species tensors (ignored for scalar bounds).

        Returns:
            Magnetic basis functions. Shape (Na, radial_basis_degree + 1).
        """
        radial = self.basis(magmom, idx=atomic_number)  # (Na, degree+1)

        # Species-dependent linear combination
        c = self.c[atom_type]  # (Na, degree+1)

        return radial * c


class RadialBasis(nn.Module):
    r"""Radial basis functions.

    Weight: not depend on chemical species.
    output_dim: radial_basis_degree + 1 if chebyshev, radial_basis_degree if bessel.
    """

    def __init__(
        self,
        radial_basis_degree: int,
        r_cut: Tensor,
        envelope: Optional[int] = 6,
        basis_type: str = "chebyshev",
    ):
        """
        Args:
            radial_basis_degree: max degree of the Chebyshev polynomial or number
                of basis functions. The total number of functions is
                `radial_basis_degree + 1` for chebyshev and `radial_basis_degree` for bessel.
            r_cut: Cutoff tensor. A 0-D tensor for the position basis; for the magmom
                magnitude basis (chebyshev) it may be a per-species ``(max_Z+1,)``
                tensor.
            envelope: power of the dimenet_envelope function.
            basis_type: Type of basis function to use. Either "chebyshev" or "bessel".
        """
        super().__init__()
        if r_cut.ndim > 1:
            raise ValueError(
                f"RadialBasis `r_cut` must be a scalar (0-D) or 1-D tensor; "
                f"got shape {tuple(r_cut.shape)}."
            )
        self.radial_basis_degree = radial_basis_degree
        self.register_buffer("r_cut", torch.as_tensor(r_cut), persistent=False)
        self.envelope = envelope
        self.basis_type = basis_type

        if basis_type == "chebyshev":
            output_dim = radial_basis_degree + 1
            self.basis = ChebyshevBasis(degree=radial_basis_degree, r_max=r_cut)
        elif basis_type == "bessel":
            output_dim = radial_basis_degree
            self.basis = BesselBasis(num_basis=radial_basis_degree, r_cut=r_cut)
        else:
            raise ValueError(f"Unknown basis type: {basis_type}")

        self.register_buffer("output_dim", torch.tensor(output_dim, dtype=torch.int))

    def forward(self, r: Tensor):
        """
        Args:
            r: 1D tensor of distances between atoms i and j.

        Returns:
            A tensor of shape (len(r), output_dim).
        """
        basis_out = self.basis(r)
        if self.envelope is None:
            return basis_out
        env = dimenet_envelope(r, self.r_cut, p=self.envelope)

        return basis_out * env.unsqueeze(-1)


class ChebyshevBasis(nn.Module):
    """
    Chebyshev polynomial basis functions.

    The normalization bounds ``r_min``/``r_max`` may each be a 0-D tensor (shared by all
    atoms) or a 1-D tensor providing a per-index bound that the caller selects per atom
    by passing an ``idx`` tensor to :meth:`forward` (indexed by atomic number throughout
    CarNet's magnetic models). Python scalars are accepted at the public model boundary,
    but this internal module expects tensors.
    """

    def __init__(self, degree: int, r_max: Tensor, r_min: Tensor = None):
        """
        Args:
            degree: Max degree of the Chebyshev polynomial. The basis has ``degree+1``
                functions T_0 … T_degree.
            r_max: Upper normalization bound. A 0-D tensor (shared by all atoms) or a
                1-D tensor selected per-atom by ``idx`` in :meth:`forward` (in CarNet's
                magnetic models this is shape ``(max_Z+1,)``, indexed by atomic number).
            r_min: Lower normalization bound. 0-D or 1-D tensor like ``r_max``.
                Defaults to zero with the same shape as ``r_max``.
        """
        super().__init__()
        self.degree = degree
        if r_min is None:
            r_min = torch.zeros_like(r_max)
        # Contract: r_min and r_max must have the same shape — either both 0-D (one
        # bound shared by all atoms) or both 1-D of identical length (per-index, gathered
        # by `idx` in forward). We do NOT broadcast a 0-D bound against a 1-D companion;
        # the caller is expected to be explicit about the per-species interpretation.
        if r_max.shape != r_min.shape:
            raise ValueError(
                f"ChebyshevBasis `r_max` and `r_min` must have the same shape; got "
                f"r_max {tuple(r_max.shape)} and r_min {tuple(r_min.shape)}."
            )
        if r_max.ndim > 1:
            raise ValueError(
                f"ChebyshevBasis bounds must be 0-D (scalar) or 1-D (per-index); "
                f"got shape {tuple(r_max.shape)}."
            )
        # Decide the dispatch once: per-species (1-D) vs shared (0-D).
        self.per_species = r_max.ndim == 1
        self.register_buffer("r_max", r_max, persistent=False)
        self.register_buffer("r_min", r_min, persistent=False)
        self.register_buffer("output_dim", torch.tensor(degree + 1, dtype=torch.int))

    def forward(self, r: Tensor, idx: Tensor = None) -> Tensor:
        """
        Args:
            r: Values to expand. Shape (N,).
            idx: Per-atom index selecting the per-species bound. Required (shape (N,))
                when the basis was constructed with per-species (1-D) bounds; ignored
                when bounds are shared (0-D).

        Returns:
            Chebyshev basis values. Shape (N, degree+1).
        """
        if self.per_species:
            if idx is None:
                raise ValueError(
                    "ChebyshevBasis was constructed with per-species (1-D) bounds; "
                    "pass `idx` (e.g. atomic_number) to forward()."
                )
            r_max = self.r_max[idx]
            r_min = self.r_min[idx]
        else:
            r_max, r_min = self.r_max, self.r_min

        # Normalize to [0, 1] range
        x = ((r - r_min) / (r_max - r_min)).clamp(0.0, 1.0)

        # Chebyshev polynomials of the first kind.
        # Note: Should not use torch.special.chebyshev_polynomial_t, because it does
        # NOT support gradient calculation (upto torch v-2.8.1).

        T = [torch.ones_like(x)]  # T0
        if self.degree >= 1:
            T.append(x)  # T1
        for i in range(2, self.degree + 1):
            T.append(2.0 * x * T[i - 1] - T[i - 2])

        return torch.stack(T, dim=-1)


class BesselBasis(nn.Module):
    """
    Bessel basis functions using the 0th spherical Bessel function j0.
    For more information, see the DimeNet paper: https://arxiv.org/abs/2003.03123
    """

    def __init__(self, num_basis: int, r_cut: Tensor):
        super().__init__()
        self.num_basis = num_basis

        self.register_buffer(
            "freqs",
            torch.arange(1, num_basis + 1) * torch.pi / r_cut,
            persistent=False,
        )
        self.register_buffer("prefactor", torch.sqrt(2.0 / r_cut), persistent=False)

    def forward(self, r: Tensor) -> Tensor:
        # Rewrite sin(freq*r)/r = freq * sinc(freq*r/π), using PyTorch's normalized
        # sinc: sinc(x) = sin(π*x)/(π*x), with sinc(0) = 1 exactly.
        # This avoids the 0/0 = NaN that the naive sin(freq*r)/r produces when r=0
        # (e.g. for non-magnetic atoms whose magmom magnitude is zero).
        r_ = r.unsqueeze(-1)
        return self.prefactor * self.freqs * torch.sinc(self.freqs * r_ / torch.pi)


@torch.jit.script
def dimenet_envelope(r: Tensor, r_cut: Tensor, p: int = 6):
    """The envelope function used in DimNet.

    1 - (p+1)(p+2)/2*x**p + p*(p+2)*x**(p+1) - p*(p+1)/2*x**(p+2)

    Args:
        r: distance tensor.
        r_cut: cutoff distance.
        p: power.
    """
    x = (r / r_cut).clamp(0.0, 1.0)

    if p == 6:
        env = 1 - 28 * x**6 + 48 * x**7 - 21 * x**8
    elif p == 3:
        env = 1 - 10 * x**3 + 15 * x**4 - 6 * x**5
    else:
        env = (
            1
            - (p + 1) * (p + 2) / 2 * x**p
            + p * (p + 2) * x ** (p + 1)
            - p * (p + 1) / 2 * x ** (p + 2)
        )

    return env
