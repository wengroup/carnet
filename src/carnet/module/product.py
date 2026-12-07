r"""Tensor products of compact feature tensors with learned path weights.

The edge TP (feature times edge harmonic, with radial path weights) and the atom TP
(feature times feature). The modules here own the paths and the learned weights,
shared or per species; each assembles the weight of every path and channel and
hands it, with the features, to a parameter-free tensor product of
:mod:`natto.ops`, which evaluates it by a selectable strategy (``dense`` by
default; all give the same outputs). The sector algebra is the one of CarNet:
Nz = 2 features carry a Z2 label (inversion or time reversal), and products route
``e XOR f -> d``.

Parameters have the same names and shapes as in :mod:`carnet.legacy.product`, so
the two are directly comparable.
"""

import torch
from natto.ops import AtomTP
from torch import Tensor, nn

from carnet.module.linear import LinearCombination, LinearCombination2
from carnet.module.message import SpatialMessage
from carnet.module.rank_defaults import check_rank
from carnet.module.utils import get_paths


class _TensorProductBase(nn.Module):
    """The paths of a TP.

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

    def _flat_paths(self) -> list[tuple[int, int, int]]:
        """The paths in the order of the weights: by output weight, then as listed."""
        return [p for l3 in self.L3 for p in self.paths[l3]]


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
        strategy: How the TP is evaluated, one of :data:`natto.ops.ATOM_STRATEGIES`.
            ``self`` and ``self_folded`` require y to be x.
        backend: Where the ``fused`` strategies run, ``torch``, ``triton`` or
            ``tilelang``; see
            :class:`natto.ops.EdgeTP`.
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
        strategy: str = "dense",
        backend: str = "torch",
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
        self.num_atom_types = num_atom_types

        self.kernels = nn.ModuleList()
        for l3 in self.L3:
            n = len(self.paths[l3]) * (1 if Nz == 1 else 4)
            if Nz == 1 and n == 1:
                self.kernels.append(None)
            elif path_weight_mode == "species_full":
                self.kernels.append(LinearCombination2(n, F, num_atom_types))
            else:
                self.kernels.append(LinearCombination(n, F))
        self.op = AtomTP(self._flat_paths(), L1, L2, self.L3, strategy, Nz, backend)

    def prepare_even_output(self):
        """Prepare the energy-only contraction alongside the full backbone plan."""
        self.even_op = AtomTP(
            self._flat_paths(),
            self.L1,
            self.L2,
            self.L3,
            self.strategy,
            self.Nz,
            self.op.backend.name,
            even_only=True,
        )

    @property
    def strategy(self) -> str:
        return self.op.strategy

    def forward(
        self,
        x: Tensor,
        y: Tensor,
        atom_type: Tensor | None = None,
        *,
        even_only: bool = False,
    ) -> Tensor:
        """
        Args:
            x: Shape (..., Nz, F, W1).
            y: Shape (..., Nz, F, W2).
            atom_type: Species of each atom, for ``species_full``.

        Returns:
            Shape (..., S, F, W3), with the output weights concatenated.
            S is one with ``even_only=True`` and Nz otherwise.
        """
        # per-species weights stay a table (T, P, F), which a strategy may fold
        # before indexing it per atom; shared weights are (P, F)
        species = None
        if self.path_weight_mode == "species_full":
            species = torch.arange(self.num_atom_types, device=x.device)
        W = []
        for idx, l3 in enumerate(self.L3):
            kernel = self.kernels[idx]
            n = len(self.paths[l3])
            if kernel is None:  # Nz = 1, a single path of weight one
                w = x.new_ones(n, self.F)
                if species is not None:
                    w = w.expand(len(species), n, self.F)
            else:
                w = kernel.path_weight(species)
            if self.Nz == 2:
                w = w.view(w.shape[:-2] + (2, 2, n, w.shape[-1]))
            W.append(w)
        W = torch.cat(W, dim=-2)  # (T?, P, F) or (T?, e, f, P, F)
        index = atom_type if species is not None else None

        op = self.even_op if even_only else self.op

        return op(x, y, W, index)


class _EdgeTensorProduct(_TensorProductBase):
    """Paths, radial-weight slices and the learned weights of an edge TP.

    Args:
        strategy: How the TP is evaluated, one of
            :data:`natto.ops.MESSAGE_STRATEGIES`, the edge strategies; ``fused``
            sums the messages onto atoms without forming them.
        backend: Where the ``fused`` strategies run, ``torch``, ``triton`` or
            ``tilelang``; see
            :class:`natto.ops.EdgeTP`.
        For the other arguments, see :class:`_TensorProductBase`.
    """

    #: Learned weights per path: one, or one per input sector
    sector_weights = 1
    #: Route sectors by the parity of l2, see :class:`natto.ops.EdgeTP`
    parity = False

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
        strategy: str = "dense",
        backend: str = "torch",
    ):
        super().__init__(F, L1, L2, L3, path_mode, path_polar_only, l2_even, level)
        self.kernels = nn.ModuleList()
        self._path_slices = []
        offset = 0
        for l3 in self.L3:
            n = self.sector_weights * len(self.paths[l3])
            single = self.sector_weights == 1 and n == 1
            self.kernels.append(None if single else LinearCombination(n, F))
            self._path_slices.append(slice(offset, offset + len(self.paths[l3])))
            offset += len(self.paths[l3])
        self.op = SpatialMessage(
            self._flat_paths(),
            L1,
            L2,
            self.L3,
            strategy,
            parity=self.parity,
            backend=backend,
        )

    @property
    def strategy(self) -> str:
        return self.op.strategy

    def forward(self, x: Tensor, y: Tensor, R: Tensor) -> Tensor:
        """The TP of each edge.

        Args:
            x: Shape (..., Nz, F, W1).
            y: Shape (..., W2), with no sector or channel axis.
            R: Radial weights, shape (..., P, F).

        Returns:
            Shape (..., Nz', F, W3), with the output weights concatenated.
        """
        return self.op.edge(x, y, self.prepare_weights(R))

    def prepare_weights(self, R: Tensor) -> Tensor:
        """Radial weights (..., P, F) times the learned ones: (..., e, P, F)."""
        W = []
        for idx, l3 in enumerate(self.L3):
            w = R[..., None, self._path_slices[idx], :]  # (..., 1, Np, F)
            kernel = self.kernels[idx]
            if kernel is not None:
                n = len(self.paths[l3])
                w = w * kernel.path_weight().view(self.sector_weights, n, -1)
            W.append(w)

        return torch.cat(W, dim=-2)


class TensorProductWeighted1(_EdgeTensorProduct):
    r"""Edge TP with radial path weights; the output keeps the sector of x.

        z_{l3}[e] = \sum_p R_p W_p K_{l1 l2 l3}(x_{l1}[e], y_{l2})

    x: (..., Nz, F, W1), y: (..., W2) with no sector axis, R: (..., P, F).
    """

    def spatial_weights(self, radial_mlp, basis: Tensor, mode: str) -> Tensor:
        """Prepare single-sector spatial weights from a bias-free radial MLP.

        Args:
            radial_mlp: Spatial network with a linear final layer.
            basis: One radial basis row per directed edge or reciprocal bond.
            mode: Original rank-wise weighting, packed multiplication or folded projection.

        Returns:
            Weights with shape (rows, 1, paths, channels).
        """
        projection = radial_mlp.layers[-1]
        paths = projection.out_features // self.F
        if mode == "original":
            return self.prepare_weights(
                radial_mlp(basis).reshape(basis.shape[0], paths, self.F)
            )
        factors = self.packed_path_weights(projection.weight).flatten()
        if mode == "packed":
            weights = radial_mlp(basis) * factors
        elif mode == "folded":
            hidden = basis
            for i in range(len(radial_mlp.layers) - 1):
                hidden = radial_mlp.layers[i](hidden)
            weights = nn.functional.linear(hidden, projection.weight * factors[:, None])
        else:
            raise ValueError(f"Unknown path weight mode {mode!r}")

        return weights.reshape(basis.shape[0], 1, paths, self.F)

    def packed_path_weights(self, like: Tensor) -> Tensor:
        """Collect single-sector weights in radial path order.

        Args:
            like: Supplies dtype and device for paths with a fixed unit weight.

        Returns:
            Path factors of shape (paths, channels), including fixed unit rows.
        """
        return torch.cat(
            [
                like.new_ones((1, self.F)) if kernel is None else kernel.path_weight()
                for kernel in self.kernels
            ]
        )


class TensorProductWeighted2(_EdgeTensorProduct):
    r"""Edge TP with radial weights for Nz = 2 features and a sectorless y.

    Weight l2 of y has Z2 parity (-1)^l2, so path p routes input sector e to
    output sector e XOR (l2 mod 2), each (e, p) with its own learned weight.

    x: (..., 2, F, W1), y: (..., W2), R: (..., P, F).
    """

    sector_weights = 2
    parity = True


class TensorProductWeighted3(_EdgeTensorProduct):
    r"""Edge TP from Nz = 1 features to Nz = 2: path p feeds sector l2 mod 2.

    x: (..., 1, F, W1), y: (..., W2), R: (..., P, F). Output (..., 2, F, W3).
    """

    parity = True
