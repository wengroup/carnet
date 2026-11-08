r"""Tensor products of compact feature tensors.

The PyTorch reference for the edge TP (feature times edge harmonic, with radial
path weights) and the atom TP (feature times feature). Each output weight l3
gathers its paths into one zero-padded coupling block of shape
``(Np, 2 l3 + 1, W1, W2)``, built from natto's compact couplings, and applies
it in a single ``einsum``. The sector algebra is the one of CarNet: Nz = 2
features carry a Z2 label (inversion or time reversal), and products route
``e XOR f -> d``.

This is the portable mode: it is meant to be readable and exact, and to serve
as the test oracle of the fused kernels. Parameters have the same names and
shapes as in :mod:`carnet.module.product`, so the two are directly comparable.
"""

import torch
from torch import Tensor, nn

from carnet.compact.operators import ExactBufferList, coupling, rank_slice, width
from carnet.module.linear import LinearCombination, LinearCombination2
from carnet.module.rank_defaults import check_rank
from carnet.module.utils import get_paths
from carnet.utils import BufferList


class _TensorProductBase(nn.Module):
    """Paths and the combined compact coupling blocks, one per output weight.

    Args:
        F: Number of channels.
        L1: Maximum weight of the first input.
        L2: Maximum weight of the second input.
        L3: Output weights. An int means 0, ..., L3, a list exactly those, and
            None means 0, ..., max(L1, L2).
        path_mode: Path-selection strategy, see :func:`carnet.module.utils.get_paths`.
        path_polar_only: Restrict to polar paths.
        l2_even: Parity convention of the second input, for ``path_polar_only``.
        level: Maximum level for ``path_mode="level"``.
    """

    def __init__(
        self,
        F: int,
        L1: int,
        L2: int,
        L3: int | list[int] | None,
        path_mode: str = "full",
        path_polar_only: bool = False,
        l2_even: bool = False,
        level: int = None,
    ):
        super().__init__()
        self.F = F
        self.L1 = L1
        self.L2 = L2
        self.L3 = check_rank(L1, L2, L3)
        self.path_mode = path_mode
        if path_mode == "level" and level is None:
            level = max(L1, L2)

        self.paths = get_paths(
            L1,
            L2,
            self.L3,
            path_mode,
            level=level,
            polar_only=path_polar_only,
            l2_even=l2_even,
            downward=False,
        )

        W1, W2 = width(L1), width(L2)
        blocks = []
        for l3 in self.L3:
            block = torch.zeros(
                len(self.paths[l3]), 2 * l3 + 1, W1, W2, dtype=torch.float64
            )
            for p, (l1, l2, _) in enumerate(self.paths[l3]):
                K = torch.tensor(coupling(l1, l2, l3), dtype=torch.float64)
                block[p, :, rank_slice(l1), rank_slice(l2)] = K
            blocks.append(block)
        self.H_combined = ExactBufferList(blocks)


class TensorProduct(_TensorProductBase):
    r"""Atom TP of two compact feature tensors with learned path weights.

        z_{l3} = \sum_{l1, l2} W_p \, K_{l1 l2 l3}(x_{l1}, y_{l2})

    Both inputs have shape (..., Nz, F, W). For Nz = 2 output sector d sums
    the products of sectors e, f with e XOR f = d, each with its own weight.
    Single-path weights of Nz = 1 have no learned kernel.

    Args:
        Nz: Number of sectors, 1 or 2.
        num_atom_types: Number of species, for ``path_weight_mode="species_full"``.
        path_weight_mode: ``species_none`` (shared) or ``species_full``.
        For the other arguments, see :class:`_TensorProductBase`.
    """

    def __init__(
        self,
        F: int,
        L1: int,
        L2: int,
        L3: int | list[int] | None,
        Nz: int = 1,
        path_mode: str = "full",
        path_polar_only: bool = False,
        l2_even: bool = False,
        level: int = None,
        num_atom_types: int | None = None,
        path_weight_mode: str = "species_none",
    ):
        super().__init__(F, L1, L2, L3, path_mode, path_polar_only, l2_even, level)
        if path_weight_mode not in ("species_none", "species_full"):
            raise ValueError(
                "path_weight_mode must be 'species_none' or 'species_full'. "
                f"Got {path_weight_mode!r}."
            )
        if path_weight_mode == "species_full" and num_atom_types is None:
            raise ValueError("num_atom_types is required for species_full.")
        self.Nz = Nz
        self.path_weight_mode = path_weight_mode

        self.kernels = nn.ModuleList()
        for l3 in self.L3:
            n = len(self.paths[l3]) * (1 if Nz == 1 else 4)
            if Nz == 1 and n == 1:
                self.kernels.append(None)
            elif path_weight_mode == "species_full":
                self.kernels.append(LinearCombination2(n, F, num_atom_types))
            else:
                self.kernels.append(LinearCombination(n, F))

        if Nz == 2:
            # S_z2[d, e, f] = 1 if e XOR f == d
            S = torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]])
            self.register_buffer("S_z2", S, persistent=False)

    def forward(self, x: Tensor, y: Tensor, atom_type: Tensor | None = None) -> Tensor:
        """
        Args:
            x: Shape (..., Nz, F, W1).
            y: Shape (..., Nz, F, W2).
            atom_type: Species of each atom, for ``species_full``.

        Returns:
            Shape (..., Nz, F, W3), with the output weights concatenated.
        """
        z = []
        for idx in range(len(self.L3)):
            H = self.H_combined[idx]  # (Np, 2 l3 + 1, W1, W2)
            kernel = self.kernels[idx]
            if self.Nz == 1:
                x0, y0 = x[..., 0, :, :], y[..., 0, :, :]
                if kernel is None:
                    z_l3 = torch.einsum("abc, ...Fb, ...Fc -> ...Fa", H[0], x0, y0)
                else:
                    W = kernel.path_weight(atom_type)
                    z_l3 = torch.einsum(
                        "pabc, ...pF, ...Fb, ...Fc -> ...Fa", H, W, x0, y0
                    )
                z.append(z_l3.unsqueeze(-3))
            else:
                W = kernel.path_weight(atom_type)
                # (P, F) or, per atom, (..., P, F) -> (..., e, f, p, F)
                W = W.view(W.shape[:-2] + (2, 2, H.shape[0], W.shape[-1]))
                z.append(
                    torch.einsum(
                        "def, pabc, ...efpF, ...eFb, ...fFc -> ...dFa",
                        self.S_z2,
                        H,
                        W,
                        x,
                        y,
                    )
                )
        return torch.cat(z, dim=-1)


class TensorProductWeighted1(_TensorProductBase):
    r"""Edge TP with radial path weights; the output keeps the sector of x.

        z_{l3}[e] = \sum_p R_p W_p K_{l1 l2 l3}(x_{l1}[e], y_{l2})

    x: (..., Nz, F, W1), y: (..., W2) with no sector axis, R: (..., P, F).
    """

    def __init__(
        self,
        F: int,
        L1: int,
        L2: int,
        L3: int | list[int] | None,
        path_mode: str = "full",
        path_polar_only: bool = False,
        l2_even: bool = False,
        level: int = None,
    ):
        super().__init__(F, L1, L2, L3, path_mode, path_polar_only, l2_even, level)
        self.kernels = nn.ModuleList()
        self._path_slices = []
        offset = 0
        for l3 in self.L3:
            n = len(self.paths[l3])
            self.kernels.append(None if n == 1 else LinearCombination(n, F))
            self._path_slices.append(slice(offset, offset + n))
            offset += n

    def forward(self, x: Tensor, y: Tensor, R: Tensor) -> Tensor:
        z = []
        for idx in range(len(self.L3)):
            W = R[..., self._path_slices[idx], :]  # (..., Np, F)
            if self.kernels[idx] is not None:
                W = W * self.kernels[idx].path_weight()
            z.append(
                torch.einsum(
                    "pabc, ...pF, ...eFb, ...c -> ...eFa",
                    self.H_combined[idx],
                    W,
                    x,
                    y,
                )
            )
        return torch.cat(z, dim=-1)


class TensorProductWeighted2(_TensorProductBase):
    r"""Edge TP with radial weights for Nz = 2 features and a sectorless y.

    Weight l2 of y has Z2 parity (-1)^l2, so path p routes input sector e to
    output sector e XOR (l2 mod 2), each (e, p) with its own learned weight.

    x: (..., 2, F, W1), y: (..., W2), R: (..., P, F).
    """

    def __init__(
        self,
        F: int,
        L1: int,
        L2: int,
        L3: int | list[int] | None,
        path_mode: str = "full",
        path_polar_only: bool = False,
        l2_even: bool = False,
        level: int = None,
    ):
        super().__init__(F, L1, L2, L3, path_mode, path_polar_only, l2_even, level)
        self.kernels = nn.ModuleList()
        self._path_slices = []
        routes = []
        offset = 0
        for l3 in self.L3:
            paths = self.paths[l3]
            n = len(paths)
            self.kernels.append(LinearCombination(2 * n, F))
            self._path_slices.append(slice(offset, offset + n))
            offset += n
            S = torch.zeros(2, 2, n)  # S[d, e, p] = 1 if e XOR (l2 mod 2) == d
            for p, (_, l2, _) in enumerate(paths):
                for e in range(2):
                    S[e ^ (l2 % 2), e, p] = 1.0
            routes.append(S)
        self.S_dep = BufferList(routes, persistent=False)

    def forward(self, x: Tensor, y: Tensor, R: Tensor) -> Tensor:
        z = []
        for idx in range(len(self.L3)):
            H = self.H_combined[idx]
            W = R[..., self._path_slices[idx], :]
            W_e = self.kernels[idx].path_weight().view(2, H.shape[0], -1)
            z.append(
                torch.einsum(
                    "dep, pabc, ...pF, epF, ...eFb, ...c -> ...dFa",
                    self.S_dep[idx],
                    H,
                    W,
                    W_e,
                    x,
                    y,
                )
            )
        return torch.cat(z, dim=-1)


class TensorProductWeighted3(_TensorProductBase):
    r"""Edge TP from Nz = 1 features to Nz = 2: path p feeds sector l2 mod 2.

    x: (..., 1, F, W1), y: (..., W2), R: (..., P, F). Output (..., 2, F, W3).
    """

    def __init__(
        self,
        F: int,
        L1: int,
        L2: int,
        L3: int | list[int] | None,
        path_mode: str = "full",
        path_polar_only: bool = False,
        l2_even: bool = False,
        level: int = None,
    ):
        super().__init__(F, L1, L2, L3, path_mode, path_polar_only, l2_even, level)
        self.kernels = nn.ModuleList()
        self._path_slices = []
        routes = []
        offset = 0
        for l3 in self.L3:
            paths = self.paths[l3]
            n = len(paths)
            self.kernels.append(None if n == 1 else LinearCombination(n, F))
            self._path_slices.append(slice(offset, offset + n))
            offset += n
            S = torch.zeros(2, n)  # S[f, p] = 1 if l2 mod 2 == f
            for p, (_, l2, _) in enumerate(paths):
                S[l2 % 2, p] = 1.0
            routes.append(S)
        self.S_fp = BufferList(routes, persistent=False)

    def forward(self, x: Tensor, y: Tensor, R: Tensor) -> Tensor:
        x0 = x[..., 0, :, :]
        z = []
        for idx in range(len(self.L3)):
            W = R[..., self._path_slices[idx], :]
            if self.kernels[idx] is not None:
                W = W * self.kernels[idx].path_weight()
            z.append(
                torch.einsum(
                    "fp, pabc, ...pF, ...Fb, ...c -> ...fFa",
                    self.S_fp[idx],
                    self.H_combined[idx],
                    W,
                    x0,
                    y,
                )
            )
        return torch.cat(z, dim=-1)
