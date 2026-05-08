r"""
Product of natural tensors.

This module provides the most optimized implementation of the tensor product
between two feature tensors. It is a faster version of `product1.py` and
`product2.py`.

The optimization is achieved by:
1. Pre-combining the transformation matrices H for all paths that lead to the
   same output rank l3 into a single "super-tensor" H_combined_l3.
2. Integrating the kernel weights directly into the `torch.einsum` call.

This allows the entire contribution to rank l3 from all paths to be computed
with a single `torch.einsum` call without materializing intermediate tensors
with an explicit path dimension, significantly reducing operational overhead
and peak memory usage.

Four classes are provided:
- `TensorProduct`: standard (hyper-moment) tensor product, no radial weights.
- `TensorProductWeighted1`: radially-weighted TP, y has Nz=1 (no even/odd split); x can
  have any Nz (1 for none-mode, 2 for time_reversal position TP).
- `TensorProductWeighted2`: radially-weighted TP, both x and y have Nz=2 (used
  for parity mode and time_reversal magmom products).
- `TensorProductWeighted3`: radially-weighted TP, x has Nz=1; y can have any Nz.
  Symmetric counterpart of TensorProductWeighted1 (used for time_reversal first-layer
  per-edge magmom product where x is time-even and y carries Nz=2).

All classes implement the Z2 sector algebra for the Z2 symmetry sector dimension
(Nz):

    z_out[d] = sum_{e XOR f == d}  z[e] TP z[f]

For Nz=1 (mode="none") this reduces to the ordinary tensor product.
For Nz=2 the even (d=0) and odd (d=1) output sectors are computed by direct
sector indexing without an intermediate combination matrix.
"""

from pathlib import Path

import torch
from torch import Tensor, nn

from carnet.core.generate_H import load_H_tensor_and_rule
from carnet.module.linear import LinearCombination
from carnet.module.utils import BufferList, check_rank, get_paths


class _TensorProductBase(nn.Module):
    r"""
    Shared initialisation for all tensor-product classes.

    A *feature tensor* is a collection of natural tensors of rank 0, 1, …, L.
    It has shape (..., Nz, F, T) where Nz is the Z2 sector dimension (1 or 2),
    F is the channel dimension, and T = (3^(L+1) - 1)/2 is the tensor dimension.
    The innermost dim T concatenates all natural-tensor elements in rank order::

        X_0 | X_1^0 X_1^1 X_1^2 | X_2^{00} ... X_2^{22} | ...

    Rank-l components occupy the slice ``[..., (3**l-1)//2 : (3**(l+1)-1)//2]``.

    Builds paths and pre-combined H tensors. Subclasses set their own kernels
    and path slices depending on Nz and whether radial weights are used.
    """

    def __init__(
        self,
        F: int,
        L1: int,
        L2: int,
        L3: int | list[int] | None,
        normalize: str = "unity",
        path_mode: str = "full",
        path_polar_only: bool = False,
        level: int = None,
    ):
        """
        Args:
            F: Number of features (channel dimension).
            L1: Maximum rank of the first input feature tensor.
            L2: Maximum rank of the second input feature tensor.
            L3: Output rank(s). If int, output contains ranks 0..L3; if list,
                exactly those ranks; if None, ranks 0..max(L1, L2).
            normalize: Normalisation for H tensors ("unity" or "none").
            path_mode: Path-selection strategy ("full", "camp", "lite", …).
            path_polar_only: Restrict paths to polar-only coupling.
            level: Maximum level when path_mode="level".
        """
        super().__init__()

        self.L1 = L1
        self.L2 = L2
        self.L3 = check_rank(L1, L2, L3)
        self.normalize = normalize
        self.path_mode = path_mode

        if path_mode == "level" and level is None:
            level = max(L1, L2)

        self.paths = get_paths(
            self.L1,
            self.L2,
            self.L3,
            path_mode,
            level=level,
            polar_only=path_polar_only,
            l2_even_parity=False,
            downward=False,
        )

        H_data = self._get_H_tensor_and_rule()
        T1 = (3 ** (L1 + 1) - 1) // 2
        T2 = (3 ** (L2 + 1) - 1) // 2

        # Pre-combine H matrices for all paths of each l3 into a single buffer.
        # H_combined[l3]: (Np, 3^l3, T1, T2) — each path's H is placed into its
        # corresponding (T1, T2) slice; zeros elsewhere.
        H_combined = []
        for l3 in self.L3:
            paths_l3 = self.paths[l3]
            num_paths = len(paths_l3)
            H_combined_l3 = torch.zeros(num_paths, 3**l3, T1, T2)
            for j, (l1, l2, _) in enumerate(paths_l3):
                H = H_data[f"{l1}-{l2}-{l3}-{normalize}"]["H"]
                start1, end1 = (3**l1 - 1) // 2, (3 ** (l1 + 1) - 1) // 2
                start2, end2 = (3**l2 - 1) // 2, (3 ** (l2 + 1) - 1) // 2
                H_combined_l3[j, :, start1:end1, start2:end2] = H
            H_combined.append(H_combined_l3)
        self.H_combined = BufferList(H_combined)

        # Z2 sector-sum indicator S_z2[d, e, f] = 1 if (e XOR f) == d else 0,
        # encoding the Z2 multiplication table (e=even=0, o=odd=1):
        #
        #     e * e -> e   (0 XOR 0 = 0)
        #     e * o -> o   (0 XOR 1 = 1)
        #     o * e -> o   (1 XOR 0 = 1)
        #     o * o -> e   (1 XOR 1 = 0)
        #
        # As 2x2 slices indexed by d (output sector):
        #     S_z2[d=0] = [[1, 0], [0, 1]]   (identity:  ee + oo -> e)
        #     S_z2[d=1] = [[0, 1], [1, 0]]   (swap:      eo + oe -> o)
        #
        # Used by Nz=2 forwards to fold the sector summation directly into the
        # einsum (out[d] = sum_{e XOR f == d} z_ef[e,f]), avoiding the
        # (..., 2, 2, F, 3^l3) intermediate `z_ef` and the explicit stack/sum.
        self.register_buffer(
            "S_z2",
            torch.tensor(
                [[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]]
            ),  # (2, 2, 2)
        )

    @classmethod
    def _get_H_tensor_and_rule(cls) -> dict:
        """Load the pre-computed H tensors."""
        filename = Path(__file__).parent.parent / "core" / "H_tensor_and_rule.json.gz"
        return load_H_tensor_and_rule(filename, mode="flatten")


class TensorProduct(_TensorProductBase):
    r"""
    Standard (hyper-moment) tensor product of two feature tensors:

        z_{l3} = \sum_{l1, l2} H_{l1 l2 l3} \, x_{l1} \otimes y_{l2}

    Both inputs have shape (..., Nz, F, T).  For Nz=2 the Z2 sector algebra
    is applied: output sector d accumulates contributions from all (e, f) pairs
    with e XOR f == d.  For Nz=1 this reduces to the ordinary tensor product.
    """

    def __init__(
        self,
        F: int,
        L1: int,
        L2: int,
        L3: int | list[int] | None,
        Nz: int = 1,
        normalize: str = "unity",
        path_mode: str = "full",
        path_polar_only: bool = False,
        level: int = None,
    ):
        super().__init__(F, L1, L2, L3, normalize, path_mode, path_polar_only, level)
        self.Nz = Nz
        self.kernels = nn.ModuleList()
        for l3 in self.L3:
            Np = len(self.paths[l3])
            if Nz == 1:
                self.kernels.append(None if Np == 1 else LinearCombination(Np, F))
            else:  # Nz == 2: (2, 2, Np, F) stored flat as (4*Np, F)
                self.kernels.append(LinearCombination(4 * Np, F))

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        r"""
        Args:
            x: Feature tensor of max rank L1. Shape (..., Nz, F, T1),
                where T1 = (3^(L1+1) - 1) / 2.
            y: Feature tensor of max rank L2. Shape (..., Nz, F, T2),
                where T2 = (3^(L2+1) - 1) / 2.

        Returns:
            z: Output tensor. Shape (..., Nz, F, T3).
        """
        z = []
        for idx, l3 in enumerate(self.L3):
            H = self.H_combined[idx]  # (Np, 3^l3, T1, T2)

            if self.Nz == 1:
                x0 = x[..., 0, :, :]  # (..., F, T1)
                y0 = y[..., 0, :, :]  # (..., F, T2)
                kernel = self.kernels[idx]
                if kernel is not None:
                    W = kernel.get_weights()  # (Np, F)
                    z_l3 = torch.einsum("pabc, pF, ...Fb, ...Fc -> ...Fa", H, W, x0, y0)
                else:
                    # Single path — H[0] has shape (3^l3, T1, T2).
                    z_l3 = torch.einsum("abc, ...Fb, ...Fc -> ...Fa", H[0], x0, y0)
                z.append(z_l3.unsqueeze(-3))  # (..., 1, F, 3^l3)
            else:
                # Nz == 2

                # W_ef[e,f,p,F] stored as (4*Np,F), zero-copy view to (2,2,Np,F).
                # The Z2 sector-sum indicator self.S_z2[d,e,f] folds the sector
                # summation (out[d] = ee+oo for d=0, eo+oe for d=1) into the einsum
                #
                # W_ef: (2, 2, Np, F)
                Np = H.shape[0]
                W_ef = self.kernels[idx].get_weights().view(2, 2, Np, -1)
                z.append(
                    torch.einsum(
                        "def, pabc, efpF, ...eFb, ...fFc -> ...dFa",
                        self.S_z2,
                        H,
                        W_ef,
                        x,
                        y,
                    )
                )  # (..., 2, F, 3^l3)

        return torch.cat(z, dim=-1)  # (..., Nz, F, T3)


class TensorProductWeighted1(_TensorProductBase):
    r"""
    Radially-weighted TP: y has Nz=1; x can have any Nz.

        z_{l3}[e] = \sum_{p} R_p \, W_p \, H_{l1 l2 l3} \, x_{l1}[e] \otimes y_{l2}

    Since y has no even/odd split (f=0 only), d = e XOR f = e, so each output sector equals
    the corresponding x-sector directly — no Z2 cross-sector summation is needed.
    The einsum handles any Nz of x naturally via the e index.

    x: (..., Nz, F, T1)  y: (..., 1, T2)  R: (..., P, F)
    """

    def __init__(
        self,
        F: int,
        L1: int,
        L2: int,
        L3: int | list[int] | None,
        normalize: str = "unity",
        path_mode: str = "full",
        path_polar_only: bool = False,
        level: int = None,
    ):
        super().__init__(F, L1, L2, L3, normalize, path_mode, path_polar_only, level)
        self.kernels = nn.ModuleList()
        self._l3_path_slices = []
        path_offset = 0
        for l3 in self.L3:
            Np = len(self.paths[l3])
            self.kernels.append(None if Np == 1 else LinearCombination(Np, F))
            self._l3_path_slices.append(slice(path_offset, path_offset + Np))
            path_offset += Np

    def forward(self, x: Tensor, y: Tensor, R: Tensor) -> Tensor:
        r"""
        Args:
            x: Shape (..., Nz, F, T1). Any Nz (1 or 2).
            y: Shape (..., 1, T2). Nz=1 (no even/odd split).
            R: Shape (..., P, F).

        Returns:
            Shape (..., Nz, F, T3).
        """
        z = []
        y0 = y[..., 0, :]  # (..., T2)
        for idx, l3 in enumerate(self.L3):
            H = self.H_combined[idx]  # (Np, 3^l3, T1, T2)
            W_l3 = R[..., self._l3_path_slices[idx], :]  # (..., Np, F)
            kernel = self.kernels[idx]
            if kernel is not None:
                W_l3 = W_l3 * kernel.get_weights()
            z.append(
                torch.einsum("pabc, ...pF, ...eFb, ...c -> ...eFa", H, W_l3, x, y0)
            )  # (..., Nz, F, 3^l3)
        return torch.cat(z, dim=-1)  # (..., Nz, F, T3)


class TensorProductWeighted2(_TensorProductBase):
    r"""
    Radially-weighted TP: both x and y have Nz=2.

    Used for:
    - z2_sym_mode="parity": x features and even/odd-split position polyadics.
    - z2_sym_mode="time_reversal" with magmom polyadics: both carry magnetic
      parity sectors.

    Full Z2 sector algebra: d = e XOR f.
    Even output (d=0) = ee + oo; odd output (d=1) = eo + oe.

    x: (..., 2, F, T1)  y: (..., 2, T2)  R: (..., P, F)
    """

    def __init__(
        self,
        F: int,
        L1: int,
        L2: int,
        L3: int | list[int] | None,
        normalize: str = "unity",
        path_mode: str = "full",
        path_polar_only: bool = False,
        level: int = None,
    ):
        super().__init__(F, L1, L2, L3, normalize, path_mode, path_polar_only, level)
        self.kernels = nn.ModuleList()
        self._l3_path_slices = []
        path_offset = 0
        for l3 in self.L3:
            Np = len(self.paths[l3])
            # (2, 2, Np, F) stored flat as (4*Np, F)
            self.kernels.append(LinearCombination(4 * Np, F))
            self._l3_path_slices.append(slice(path_offset, path_offset + Np))
            path_offset += Np

    def forward(self, x: Tensor, y: Tensor, R: Tensor) -> Tensor:
        r"""
        Args:
            x: Shape (..., 2, F, T1).
            y: Shape (..., 2, T2). Nz=2.
            R: Shape (..., P, F).

        Returns:
            Shape (..., 2, F, T3).
        """
        z = []
        for idx, l3 in enumerate(self.L3):
            H = self.H_combined[idx]  # (Np, 3^l3, T1, T2)
            Np = H.shape[0]
            W_l3 = R[..., self._l3_path_slices[idx], :]  # (..., Np, F)
            W_ef_k = self.kernels[idx].get_weights().view(2, 2, Np, -1)  # (2, 2, Np, F)

            # Pass W_l3 and W_ef_k as separate operands and fold the Z2 sector summation
            # via self.S_z2 into the einsum: avoids materializing intermediate tensors
            z.append(
                torch.einsum(
                    "def, pabc, ...pF, efpF, ...eFb, ...fc -> ...dFa",
                    self.S_z2,
                    H,
                    W_l3,
                    W_ef_k,
                    x,
                    y,
                )
            )  # (..., 2, F, 3^l3)
        return torch.cat(z, dim=-1)


class TensorProductWeighted3(_TensorProductBase):
    r"""
    Radially-weighted TP: x has Nz=1; y can have any Nz.

    Symmetric counterpart of TensorProductWeighted1 (which fixes y to Nz=1 and
    allows x to have any Nz). Used in AtomicMomentMagneticFirst for the per-edge
    magmom product, where x (position TP output) is always time-even (Nz=1) and
    y (magmom polyadics) carries Nz=2.

    Since x has no even/odd split (e=0 only), d = e XOR f = f, so each output
    sector equals the corresponding y-sector directly — no Z2 cross-sector
    summation is needed. The einsum handles any Nz of y naturally via the f index.

    x: (..., 1, F, T1)  y: (..., Nz, T2)  R: (..., P, F)
    """

    def __init__(
        self,
        F: int,
        L1: int,
        L2: int,
        L3: int | list[int] | None,
        normalize: str = "unity",
        path_mode: str = "full",
        path_polar_only: bool = False,
        level: int = None,
    ):
        super().__init__(F, L1, L2, L3, normalize, path_mode, path_polar_only, level)
        self.kernels = nn.ModuleList()
        self._l3_path_slices = []
        path_offset = 0
        for l3 in self.L3:
            Np = len(self.paths[l3])
            self.kernels.append(None if Np == 1 else LinearCombination(Np, F))
            self._l3_path_slices.append(slice(path_offset, path_offset + Np))
            path_offset += Np

    def forward(self, x: Tensor, y: Tensor, R: Tensor) -> Tensor:
        r"""
        Args:
            x: Shape (..., 1, F, T1). Nz=1 (no even/odd split).
            y: Shape (..., Nz, T2). Any Nz (1 or 2).
            R: Shape (..., P, F).

        Returns:
            Shape (..., Nz, F, T3).
        """
        z = []
        x0 = x[..., 0, :, :]  # (..., F, T1)
        for idx, l3 in enumerate(self.L3):
            H = self.H_combined[idx]  # (Np, 3^l3, T1, T2)
            W_l3 = R[..., self._l3_path_slices[idx], :]  # (..., Np, F)
            kernel = self.kernels[idx]
            if kernel is not None:
                W_l3 = W_l3 * kernel.get_weights()
            z.append(
                torch.einsum("pabc, ...pF, ...Fb, ...fc -> ...fFa", H, W_l3, x0, y)
            )  # (..., Nz, F, 3^l3)
        return torch.cat(z, dim=-1)  # (..., Nz, F, T3)
