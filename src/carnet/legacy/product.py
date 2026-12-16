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

Four classes are provided. The TPs take feature tensors `x` of shape
``(..., Nz, F, T)`` and (for the weighted variants) a *dense* polyadic
`y` of shape ``(..., T)`` with no Z2-sector axis — the rank-l components
of `y` carry their own Z2 parity implicitly via `(-1)^l`, and the TPs
that need it route per-path internally.

- `TensorProduct`: standard (hyper-moment) self-TP of two feature tensors,
  no radial weights. Both inputs have shape ``(..., Nz, F, T)``. For Nz=2
  applies the full Z2 sector algebra.
- `TensorProductWeighted1`: radially-weighted TP. `x` has any Nz; `y` is
  dense ``(..., T)``. Output sector inherits from x — no sector mixing
  (used for time_reversal position TP).
- `TensorProductWeighted2`: radially-weighted TP. `x` has Nz=2; `y` is
  dense ``(..., T)`` (a polyadic whose rank-l content has Z2 parity (-1)^l).
  Each path's contribution routes to output sector `e XOR (l2 % 2)` via
  `S_dep` (used for parity mode and time_reversal per-atom magmom TPs).
- `TensorProductWeighted3`: radially-weighted TP. `x` is Nz=1; `y` is
  dense ``(..., T)``. Each path routes to output sector `l2 % 2` via
  `S_fp` (used for time_reversal first-layer per-edge magmom TP).

All Nz=2 classes implement the Z2 sector algebra:

    z_out[d] = sum_{e XOR f == d}  z[e] TP z[f]

For Nz=1 this reduces to the ordinary tensor product.
"""

from functools import lru_cache
from pathlib import Path

import torch
from torch import Tensor, nn

from carnet.legacy.core.generate_H import load_H_tensor_and_rule
from carnet.module.linear import LinearCombination, LinearCombination2
from carnet.module.rank_defaults import check_rank
from carnet.module.utils import get_paths
from carnet.utils import BufferList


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
        l2_even: bool = False,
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
            l2_even: Parity convention of the second input under the constrained Z2
                symmetry; only consulted when path_polar_only=True. See `get_paths`.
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
            l2_even=l2_even,
            downward=False,
        )

        H_data = _coefficients(torch.get_default_dtype(), torch.get_default_device())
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
        self.H_combined = BufferList(H_combined, persistent=False)


@lru_cache(maxsize=1)
def _coefficients(dtype, device):
    # The loader constructs tensors using the active defaults. Include both in
    # the key so an FP64 comparison never reuses rounded FP32 coefficients.
    filename = Path(__file__).parent / "core" / "H_tensor_and_rule.json.gz"

    return load_H_tensor_and_rule(filename, mode="flatten")


class TensorProduct(_TensorProductBase):
    r"""
    Standard (hyper-moment) tensor product of two feature tensors:

        z_{l3} = \sum_{l1, l2} H_{l1 l2 l3} \, x_{l1} \otimes y_{l2}

    Both inputs have shape (..., Nz, F, T).  For Nz=2 the Z2 sector algebra
    is applied: output sector d accumulates contributions from all (e, f) pairs
    with e XOR f == d.  For Nz=1 this reduces to the ordinary tensor product.

    The learned per-rank path weights ``W_p`` are species-shared in
    ``path_weight_mode="species_none"`` (the default). In ``"species_full"``
    each species gets independent path weights, indexed by the ``atom_type``
    passed to :meth:`forward`. Single-path Nz=1 ranks have no learned kernel in
    either mode and use the unique path directly.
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
        l2_even: bool = False,
        level: int = None,
        num_atom_types: int | None = None,
        path_weight_mode: str = "species_none",
    ):
        super().__init__(
            F, L1, L2, L3, normalize, path_mode, path_polar_only, l2_even, level
        )
        self.Nz = Nz
        self.path_weight_mode = path_weight_mode
        self.num_atom_types = num_atom_types

        if path_weight_mode not in ("species_none", "species_full"):
            raise ValueError(
                "path_weight_mode must be 'species_none' or 'species_full'. "
                f"Got {path_weight_mode!r}."
            )
        if path_weight_mode == "species_full" and num_atom_types is None:
            raise ValueError(
                "num_atom_types is required when path_weight_mode='species_full'."
            )

        self.kernels = nn.ModuleList()
        for l3 in self.L3:
            Np = len(self.paths[l3])
            # Nz=1: combine the Np paths.
            if Nz == 1:
                # Np=1, A single-path rank needs no learned  kernel and uses its
                # unique path directly.
                if Np == 1:
                    self.kernels.append(None)
                elif path_weight_mode == "species_full":
                    self.kernels.append(LinearCombination2(Np, F, num_atom_types))
                else:
                    self.kernels.append(LinearCombination(Np, F))
            # Nz=2: combine the (2, 2, Np) sector-path block, stored flat as 4*Np.
            else:
                if path_weight_mode == "species_full":
                    self.kernels.append(LinearCombination2(4 * Np, F, num_atom_types))
                else:
                    self.kernels.append(LinearCombination(4 * Np, F))

        if Nz == 2:
            # Z2 sector-sum indicator S_z2[d, e, f] = 1 if (e XOR f) == d else 0,
            # encoding the Z2 multiplication table (e=even=0, o=odd=1):
            #     e * e -> e   (0 XOR 0 = 0)
            #     e * o -> o   (0 XOR 1 = 1)
            #     o * e -> o   (1 XOR 0 = 1)
            #     o * o -> e   (1 XOR 1 = 0)
            # As 2x2 slices indexed by d (output sector):
            #     S_z2[d=0] = [[1, 0], [0, 1]]   (identity:  ee + oo -> e)
            #     S_z2[d=1] = [[0, 1], [1, 0]]   (swap:      eo + oe -> o)
            self.register_buffer(
                "S_z2",
                torch.tensor(
                    [[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]]
                ),  # (2, 2, 2)
                persistent=False,
            )

    def forward(self, x: Tensor, y: Tensor, atom_type: Tensor | None = None) -> Tensor:
        r"""
        Args:
            x: Feature tensor of max rank L1. Shape (..., Nz, F, T1),
                where T1 = (3^(L1+1) - 1) / 2.
            y: Feature tensor of max rank L2. Shape (..., Nz, F, T2),
                where T2 = (3^(L2+1) - 1) / 2.
            atom_type: Consecutive species indices matching the leading atom
                dimension of ``x`` and ``y``. Required when ``path_weight_mode``
                is ``"species_full"``; ignored otherwise. The species gather in
                ``path_weight`` adds a leading atom axis to the kernel weight,
                which the ``...`` ellipsis in each einsum broadcasts uniformly
                across both ``species_none`` (no atom axis) and ``species_full``.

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
                    # W: (Np, F) shared, or (..., Np, F) per atom in species_full.
                    W = kernel.path_weight(atom_type)
                    z_l3 = torch.einsum(
                        "pabc, ...pF, ...Fb, ...Fc -> ...Fa", H, W, x0, y0
                    )
                else:
                    # Single path — H[0] has shape (3^l3, T1, T2).
                    z_l3 = torch.einsum("abc, ...Fb, ...Fc -> ...Fa", H[0], x0, y0)
                z.append(z_l3.unsqueeze(-3))  # (..., 1, F, 3^l3)
            else:
                # Nz == 2

                # The kernel stores its path weights with the (e, f, p) sector-
                # path block flattened into a single 4*Np dimension. Split it back
                # into (e, f, p, F); the leading -1 absorbs everything before that
                # dimension into one axis:
                #   species_none: (4*Np, F)    -> (1, 2, 2, Np, F)
                #   species_full: (N, 4*Np, F) -> (N, 2, 2, Np, F)
                # The Z2 sector-sum indicator self.S_z2[d, e, f] then folds the
                # sector summation (out[d] = ee+oo for d=0, eo+oe for d=1) into the
                # einsum, whose leading ... broadcasts that leading axis (1 or N).
                Np = H.shape[0]
                W = self.kernels[idx].path_weight(atom_type)
                W_ef = W.view(-1, 2, 2, Np, W.shape[-1])  # (..., 2, 2, Np, F)
                z.append(
                    torch.einsum(
                        "def, pabc, ...efpF, ...eFb, ...fFc -> ...dFa",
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
    Radially-weighted TP: y is a dense rank-0..L2 polyadic; x can have any Nz.

        z_{l3}[e] = \sum_{p} R_p \, W_p \, H_{l1 l2 l3} \, x_{l1}[e] \otimes y_{l2}

    Each output sector equals the corresponding x-sector directly (no Z2
    cross-sector summation), since y has no Z2 sector axis.

    x: (..., Nz, F, T1)  y: (..., T2)  R: (..., P, F)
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
        l2_even: bool = False,
        level: int = None,
    ):
        super().__init__(
            F, L1, L2, L3, normalize, path_mode, path_polar_only, l2_even, level
        )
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
            y: Shape (..., T2). Dense polyadic.
            R: Shape (..., P, F).

        Returns:
            Shape (..., Nz, F, T3).
        """
        z = []
        for idx, l3 in enumerate(self.L3):
            H = self.H_combined[idx]  # (Np, 3^l3, T1, T2)
            W_l3 = R[..., self._l3_path_slices[idx], :]  # (..., Np, F)
            kernel = self.kernels[idx]
            if kernel is not None:
                W_l3 = W_l3 * kernel.path_weight()
            z.append(
                torch.einsum("pabc, ...pF, ...eFb, ...c -> ...eFa", H, W_l3, x, y)
            )  # (..., Nz, F, 3^l3)
        return torch.cat(z, dim=-1)  # (..., Nz, F, T3)


class TensorProductWeighted2(_TensorProductBase):
    r"""
    Radially-weighted TP: x has Nz=2, y is a dense rank-0..L2 polyadic.

    Used for:
    - z2_sym_mode="parity": x features and position polyadics.
    - z2_sym_mode="time_reversal" with magmom polyadics: x feature has Nz=2,
      y is the (dense) magmom polyadic.

    The Z2 sector structure of y is implicit in its rank-l content:
    rank-l components have time/spatial parity (-1)^l. So for each path, only
    one of y's two "would-be" sectors is non-trivially involved — the one
    matching the path's l2-parity. This forward bakes that into the einsum via
    the per-path routing tensor `S_dep[d, e, p] = 1 if (e XOR pf[p]) == d else 0`,
    where `pf[p] = l2[p] % 2`.

    x: (..., 2, F, T1)  y: (..., T2)  R: (..., P, F)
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
        l2_even: bool = False,
        level: int = None,
    ):
        super().__init__(
            F, L1, L2, L3, normalize, path_mode, path_polar_only, l2_even, level
        )
        self.kernels = nn.ModuleList()
        self._l3_path_slices = []

        path_offset = 0
        S_dep_list = []
        for l3 in self.L3:
            paths_l3 = self.paths[l3]
            Np = len(paths_l3)
            self.kernels.append(LinearCombination(2 * Np, F))
            self._l3_path_slices.append(slice(path_offset, path_offset + Np))
            path_offset += Np

            # S_dep[d, e, p] = 1 if (e XOR (l2[p] % 2)) == d else 0.
            # Bakes each path's l2-parity into the einsum so we only iterate the
            # (e, p) combinations that contribute non-trivially to output sector d.
            S_dep_l3 = torch.zeros(2, 2, Np)
            for j, (_, l2, _) in enumerate(paths_l3):
                pf = l2 % 2  # even or odd
                for e in range(2):
                    # even*even and odd*odd to position 0
                    # even*odd and odd*even to position 1
                    S_dep_l3[e ^ pf, e, j] = 1.0
            S_dep_list.append(S_dep_l3)
        self.S_dep = BufferList(S_dep_list, persistent=False)

    def forward(self, x: Tensor, y: Tensor, R: Tensor) -> Tensor:
        r"""
        Args:
            x: Shape (..., 2, F, T1).
            y: Shape (..., T2). Dense polyadic.
            R: Shape (..., P, F).

        Returns:
            Shape (..., 2, F, T3).
        """
        z = []
        for idx, l3 in enumerate(self.L3):
            H = self.H_combined[idx]  # (Np, 3^l3, T1, T2)
            Np = H.shape[0]
            W_l3 = R[..., self._l3_path_slices[idx], :]  # (..., Np, F)
            W_e_k = self.kernels[idx].path_weight().view(2, Np, -1)  # (2, Np, F)

            # Single einsum per l3. The path-parity routing tensor S_dep[d, e, p]
            # selects, per path, which output sector d each (e, p) pair feeds —
            # avoiding the (e, f) cross product where f mismatches the path's
            # l2-parity (which would multiply y-zeros).
            z.append(
                torch.einsum(
                    "dep, pabc, ...pF, epF, ...eFb, ...c -> ...dFa",
                    self.S_dep[idx],
                    H,
                    W_l3,
                    W_e_k,
                    x,
                    y,
                )
            )  # (..., 2, F, 3^l3)
        return torch.cat(z, dim=-1)


class TensorProductWeighted3(_TensorProductBase):
    r"""
    Radially-weighted TP: x has Nz=1; y can have any Nz.

    Used in AtomicMomentMagneticFirst for the per-edge magmom product, where
    x (position TP output) is time-even (Nz=1) and y is the dense magmom
    polyadic. Since x has no e-axis, the output sector is determined entirely
    by the path's l2-parity:
      - l2-even paths → output sector 0 (time-even).
      - l2-odd paths  → output sector 1 (time-odd).
    Splitting paths by `l2 % 2` lets each einsum operate on a smaller T2
    (only the rank-matching slices), eliminating wasted multiplications by
    the rank-mismatched zeros in the dense polyadic.

    x: (..., 1, F, T1)  y: (..., T2)  R: (..., P, F)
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
        l2_even: bool = False,
        level: int = None,
    ):
        super().__init__(
            F, L1, L2, L3, normalize, path_mode, path_polar_only, l2_even, level
        )
        self.kernels = nn.ModuleList()
        self._l3_path_slices = []

        path_offset = 0
        S_fp_list = []
        for l3 in self.L3:
            paths_l3 = self.paths[l3]
            Np = len(paths_l3)
            self.kernels.append(None if Np == 1 else LinearCombination(Np, F))
            self._l3_path_slices.append(slice(path_offset, path_offset + Np))
            path_offset += Np

            # S_fp[f, p] = 1 if (l2[p] % 2) == f else 0.
            # Routes each path's contribution to the matching output sector f.
            S_fp_l3 = torch.zeros(2, Np)
            for j, (_, l2, _) in enumerate(paths_l3):
                # if l2%2 is even, the save the output to position 0
                # if l2%2 is odd, the save the output to position 1
                S_fp_l3[l2 % 2, j] = 1.0
            S_fp_list.append(S_fp_l3)
        self.S_fp = BufferList(S_fp_list, persistent=False)

    def forward(self, x: Tensor, y: Tensor, R: Tensor) -> Tensor:
        r"""
        Args:
            x: Shape (..., 1, F, T1). Nz=1 (no even/odd split).
            y: Shape (..., T2). Dense polyadic.
            R: Shape (..., P, F).

        Returns:
            Shape (..., 2, F, T3).
        """
        x0 = x[..., 0, :, :]  # (..., F, T1)
        z = []
        for idx, l3 in enumerate(self.L3):
            H = self.H_combined[idx]  # (Np, 3^l3, T1, T2)
            W_l3 = R[..., self._l3_path_slices[idx], :]  # (..., Np, F)
            kernel = self.kernels[idx]
            if kernel is not None:
                W_l3 = W_l3 * kernel.path_weight()

            # Single einsum per l3. The path-parity routing tensor S_fp[f, p]
            # selects, per path, which output sector f the contribution feeds:
            # f = pf[p] = l2[p] % 2. This avoids iterating the f sector
            # explicitly while keeping the contraction in one launch.
            z.append(
                torch.einsum(
                    "fp, pabc, ...pF, ...Fb, ...c -> ...fFa",
                    self.S_fp[idx],
                    H,
                    W_l3,
                    x0,
                    y,
                )
            )  # (..., 2, F, 3^l3)
        return torch.cat(z, dim=-1)  # (..., 2, F, T3)
