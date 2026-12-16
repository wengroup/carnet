"""Compact interaction layers for spatial and magnetic atom features."""

from functools import cache

import torch
from natto.ops import GENERAL_STRATEGY, ExactBuffers, slice_sizes, width
from torch import Tensor, nn

from carnet.backends.kernels._silu import radial_activation
from carnet.module.linear import (
    SlicedLinearCombination,
    SlicedLinearCombination2,
    SlicedLinearMap,
    SlicedLinearMap2,
    SlicedLinearMap3,
    SlicedLinearMap4,
)
from carnet.module.magnetic import (
    AtomicMomentCollinear,
    AtomicMomentMagnetic,
    AtomicMomentMagneticFirst,
)
from carnet.module.mlp import MLP
from carnet.module.product import (
    TensorProduct,
    TensorProductWeighted1,
    TensorProductWeighted2,
)
from carnet.module.rank_defaults import (
    get_hyper_moment_iteration_ranks,
    resolve_atomic_moment_rank_default,
    resolve_hyper_moment_rank_default,
)
from carnet.module.reciprocal import ReciprocalEdges


def default_path_weight_mode(backend: str, device: torch.device) -> str:
    """Select weight preparation for a single-sector nonmagnetic compact model."""
    if backend in ("triton", "tilelang") and device.type == "cuda":
        index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )

        return _cuda_path_weight_mode(index)

    return "original"


@cache
def _cuda_path_weight_mode(index: int) -> str:
    return (
        "folded"
        if torch.cuda.get_device_name(index) == "NVIDIA GeForce RTX 5090"
        else "original"
    )


class AtomicMoment(ExactBuffers):
    """Edge TP of neighbor features with edge harmonics, summed onto atoms.

    Each path has its own radial weight, all produced by one MLP.

    Args:
        F: Channels.
        L1: Max weight of the atom features.
        L2: Max weight of the edge harmonics.
        L3: Output weights, as for :class:`carnet.module.product.TensorProduct`.
        num_average_neigh: Average neighbor count; the sum is divided by its root.
        radial_output_dim: Width of the radial basis.
        path_weight_mode: Use rank-wise multiplication (original), a single packed
            multiplication, or fold the path factors into the final radial projection.
        radial_mlp_hidden_layers: Hidden layers of the radial MLP; an int means
            that many of width F.
        tp_path_mode, tp_path_polar_only, level: Path selection.
        Nz: Number of sectors, 1 or 2.
        edge_strategy: How the edge TP is evaluated, one of
            :data:`natto.ops.MESSAGE_STRATEGIES`; all give the same
            outputs and derivatives.
        backend: Where the ``fused`` strategies run, ``torch``, ``triton`` or
            ``tilelang``; see
            :class:`natto.ops.EdgeTP`.
    """

    def __init__(
        self,
        F: int,
        L1: int,
        L2: int,
        L3: int | list[int] | None,
        num_average_neigh: float,
        radial_output_dim: int,
        radial_mlp_hidden_layers: list[int] | int = 2,
        tp_path_mode: str = "lite",
        tp_path_polar_only: bool = False,
        level: int = None,
        Nz: int = 1,
        edge_strategy: str = "dense",
        backend: str = "torch",
        path_weight_mode: str | None = None,
        radial_silu: str = "torch",
    ):
        super().__init__()
        self.F = F
        self.L1 = L1
        if path_weight_mode not in (None, "original", "packed", "folded"):
            raise ValueError(f"Unknown path weight mode {path_weight_mode!r}")
        if Nz != 1 and path_weight_mode not in (None, "original"):
            raise ValueError("Packed and folded path weights require one sector")
        self.path_weight_mode = path_weight_mode if Nz == 1 else "original"
        self.backend = backend
        TP = TensorProductWeighted1 if Nz == 1 else TensorProductWeighted2
        self.tp = TP(
            F,
            L1,
            L2,
            L3,
            path_mode=tp_path_mode,
            path_polar_only=tp_path_polar_only,
            level=level,
            strategy=edge_strategy,
            backend=backend,
        )
        if isinstance(radial_mlp_hidden_layers, int):
            radial_mlp_hidden_layers = [F] * radial_mlp_hidden_layers
        self.num_paths = sum(len(p) for p in self.tp.paths.values())
        self.radial_mlp = MLP(
            in_features=radial_output_dim,
            out_features=F * self.num_paths,
            hidden_features=radial_mlp_hidden_layers,
            activation=radial_activation(radial_silu),
            out_activation=False,
            bias=False,
        )
        self.register_exact("inv_sqrt_num_average_neigh", 1.0 / num_average_neigh**0.5)

    def forward(
        self,
        edge_idx: Tensor,
        atom_feats: Tensor,
        radial_basis: Tensor,
        harmonics: Tensor,
        reciprocal: ReciprocalEdges | None = None,
    ) -> Tensor:
        """
        Args:
            edge_idx: (2, E); row 0 the receiving atom, row 1 the sender.
            atom_feats: (Na, Nz, F, W1).
            radial_basis: (E, radial_output_dim).
            harmonics: (E, W2).

        Returns:
            (Na, Nz, F, W3).
        """
        n = atom_feats.shape[0]
        mode = self.path_weight_mode or default_path_weight_mode(
            self.backend, radial_basis.device
        )
        if mode == "original":
            radial = self.radial_mlp(radial_basis).reshape(
                radial_basis.shape[0], self.num_paths, self.F
            )
            W = self.tp.prepare_weights(radial)
        else:
            W = self.tp.spatial_weights(self.radial_mlp, radial_basis, mode)

        if reciprocal is not None and self.backend == "tilelang":
            M = reciprocal.two_pass_message(
                self.tp.op, atom_feats, harmonics, W, edge_idx
            )
        elif reciprocal is not None:
            M = self.tp.op(
                atom_feats,
                harmonics,
                W,
                edge_idx[1],
                edge_idx[0],
                n,
                weight_rows=reciprocal.weight_rows,
            )
        else:
            M = self.tp.op(atom_feats, harmonics, W, edge_idx[1], edge_idx[0], n)

        return M * self.inv_sqrt_num_average_neigh


class HyperMoment(nn.Module):
    """Atom TP: H = sum_d w_d H^d with H^1 = M and H^d = H^(d-1) (x) M.

    Args:
        F: Channels.
        atomic_moment_max_L: Max weight of M.
        hyper_moment_max_L: Max weight of the intermediate H^d.
        out_max_L: Max weight of the output.
        max_degree: Max correlation degree.
        tp_path_mode, tp_path_polar_only, level: Path selection.
        Nz: Number of sectors.
        num_atom_types: Number of species, for ``species_full``.
        weight_mode: ``species_none`` or ``species_full``, for both the path and
            the degree weights.
        atom_strategy: How the atom TPs are evaluated, one of
            :data:`natto.ops.ATOM_STRATEGIES`. Defaults to ``fused``. The self-product
            strategies apply to the first product, M (x) M; the later products use
            their general counterparts.
        backend: Where the ``fused`` strategies run, ``torch``, ``triton`` or
            ``tilelang``; see
            :class:`natto.ops.EdgeTP`.
    """

    def __init__(
        self,
        F: int,
        atomic_moment_max_L: int,
        hyper_moment_max_L: int | None = None,
        out_max_L: int | None = None,
        max_degree: int = 3,
        tp_path_mode: str = "lite",
        tp_path_polar_only: bool = False,
        level: int = None,
        Nz: int = 1,
        num_atom_types: int | None = None,
        weight_mode: str = "species_none",
        atom_strategy: str = "fused",
        backend: str = "torch",
    ):
        super().__init__()
        hyper_moment_max_L, out_max_L = resolve_hyper_moment_rank_default(
            atomic_moment_max_L, hyper_moment_max_L, out_max_L
        )
        self.atomic_moment_max_L = atomic_moment_max_L
        self.out_max_L = out_max_L
        self.max_degree = max_degree
        self.weight_mode = weight_mode

        self.tp = nn.ModuleList()
        ranks = get_hyper_moment_iteration_ranks(
            atomic_moment_max_L, hyper_moment_max_L, out_max_L, max_degree
        )
        for d, (L1, L2, L3) in enumerate(ranks, start=2):
            # only the first product, M (x) M, is a self-product
            strategy = atom_strategy if d == 2 else GENERAL_STRATEGY[atom_strategy]
            self.tp.append(
                TensorProduct(
                    F,
                    L1,
                    L2,
                    L3,
                    Nz=Nz,
                    path_mode=tp_path_mode,
                    path_polar_only=tp_path_polar_only,
                    level=level,
                    num_atom_types=num_atom_types,
                    path_weight_mode=weight_mode,
                    strategy=strategy,
                    backend=backend,
                )
            )

        sizes = slice_sizes(out_max_L)
        if max_degree <= 1:
            self.register_buffer("linear_degree", None)
        elif weight_mode == "species_full":
            self.linear_degree = SlicedLinearCombination2(
                max_degree, F, sizes, num_atom_types
            )
        else:
            self.linear_degree = SlicedLinearCombination(max_degree, F, sizes)
        self.size = width(out_max_L)

    def forward(
        self, x: Tensor, atom_type: Tensor, *, even_only: bool = False
    ) -> Tensor:
        sectors = slice(1) if even_only else slice(None)
        linear = x[:, sectors, :, : self.size]
        if self.max_degree <= 1:
            return linear

        out = self._degree_weight(1, atom_type) * linear
        h = x
        for d in range(2, self.max_degree + 1):
            h = self.tp[d - 2](
                h, x, atom_type, even_only=even_only and d == self.max_degree
            )
            out = (
                out + self._degree_weight(d, atom_type) * h[:, sectors, :, : self.size]
            )
        return out

    def _degree_weight(self, d: int, atom_type: Tensor) -> Tensor:
        w = self.linear_degree.weights_for_index(d - 1, atom_type).transpose(-1, -2)
        if self.weight_mode == "species_full":
            w = w.unsqueeze(-3)  # broadcast over sectors
        return w


def _weight_module(mode: str, F: int, sizes: list[int], num_atom_types: int):
    """Channel map of a species-conditioning mode, as in carnet.legacy.layer."""
    if mode == "species_none":
        return SlicedLinearMap(F, F, sizes, bias=True)
    if mode == "species_full":
        return SlicedLinearMap2(F, F, sizes, num_atom_types=num_atom_types, bias=True)
    if mode == "species_scale":
        return SlicedLinearMap3(F, F, sizes, num_atom_types=num_atom_types, bias=True)
    if (
        mode.startswith("species_lowrank_")
        and mode.removeprefix("species_lowrank_").isdigit()
    ):
        rank = int(mode.removeprefix("species_lowrank_"))
        return SlicedLinearMap4(
            F, F, sizes, num_atom_types=num_atom_types, rank=rank, bias=True
        )
    raise ValueError(f"Unknown weight mode {mode!r}.")


#: Number of sectors of each mode
NZ = {"none": 1, "parity": 2, "time_reversal": 2, "collinear": 2}


class LayerBase(nn.Module):
    """Shared channel mixing, atomic correlations and residual update."""

    def __init__(
        self,
        F: int,
        feature_max_L: int,
        polyadics_max_L: int,
        atomic_moment_max_L: int | None,
        num_atom_types: int,
        num_average_neigh: float,
        radial_output_dim: int,
        radial_mlp_hidden_layers: int | list[int] = 2,
        out_max_L: int | None = None,
        hyper_moment_max_L: int | None = None,
        max_degree: int = 3,
        tp_path_mode: str = "lite",
        tp_path_polar_only: bool = False,
        level: int = None,
        use_linear_channel_input: bool = False,
        use_linear_channel_hyper: bool = False,
        use_linear_channel_residual: bool = True,
        atomic_moment_weight_mode: str = "species_none",
        residual_weight_mode: str = "species_scale",
        hyper_moment_weight_mode: str = "species_none",
        residual: bool = True,
        z2_sym_mode: str | None = None,
        edge_strategy: str = "dense",
        atom_strategy: str = "fused",
        backend: str = "torch",
        path_weight_mode: str | None = None,
        **moment_options,
    ):
        super().__init__()
        if z2_sym_mode is None:
            z2_sym_mode = self.modes[0]
        if z2_sym_mode not in self.modes:
            raise ValueError(
                f"z2_sym_mode must be one of {list(NZ)}; got {z2_sym_mode!r}"
            )
        if z2_sym_mode == "parity" and path_weight_mode not in (None, "original"):
            raise ValueError("Parity mode supports only 'original' path weights")
        Nz = NZ[z2_sym_mode]
        self.z2_sym_mode = z2_sym_mode
        self.feature_max_L = feature_max_L
        self.atomic_moment_max_L = resolve_atomic_moment_rank_default(
            feature_max_L, polyadics_max_L, atomic_moment_max_L
        )
        self.out_max_L = self.atomic_moment_max_L if out_max_L is None else out_max_L
        self.residual = residual

        if use_linear_channel_input:
            self.linear_channel_input = SlicedLinearMap(
                F, F, slice_sizes(feature_max_L), bias=True
            )
        else:
            self.register_buffer("linear_channel_input", None)

        am = dict(
            F=F,
            L1=feature_max_L,
            L2=polyadics_max_L,
            L3=self.atomic_moment_max_L,
            num_average_neigh=num_average_neigh,
            radial_output_dim=radial_output_dim,
            radial_mlp_hidden_layers=radial_mlp_hidden_layers,
            tp_path_mode=tp_path_mode,
            tp_path_polar_only=tp_path_polar_only,
            level=level,
            edge_strategy=edge_strategy,
            backend=backend,
        )
        self.atomic_moment = self._build_atomic_moment(
            am, path_weight_mode=path_weight_mode, **moment_options
        )
        self.linear_channel_atomic = _weight_module(
            atomic_moment_weight_mode,
            F,
            slice_sizes(self.atomic_moment_max_L),
            num_atom_types,
        )
        self.hyper_moment = HyperMoment(
            F=F,
            atomic_moment_max_L=self.atomic_moment_max_L,
            out_max_L=self.out_max_L,
            hyper_moment_max_L=hyper_moment_max_L,
            max_degree=max_degree,
            tp_path_mode=tp_path_mode,
            tp_path_polar_only=tp_path_polar_only,
            level=level,
            Nz=Nz,
            num_atom_types=num_atom_types,
            weight_mode=hyper_moment_weight_mode,
            atom_strategy=atom_strategy,
            backend=backend,
        )
        if use_linear_channel_hyper:
            self.linear_channel_hyper = SlicedLinearMap(
                F, F, slice_sizes(self.out_max_L), bias=True
            )
        else:
            self.register_buffer("linear_channel_hyper", None)

        self.residual_size = 0
        self.register_buffer("linear_channel_residual", None)
        if residual:
            min_L = min(self.out_max_L, feature_max_L)
            self.residual_size = width(min_L)
            if use_linear_channel_residual:
                self.linear_channel_residual = _weight_module(
                    residual_weight_mode, F, slice_sizes(min_L), num_atom_types
                )

    def forward(
        self,
        edge_idx: Tensor,
        atom_type: Tensor,
        atom_feats: Tensor,
        radial_basis: Tensor,
        harmonics: Tensor,
        reciprocal: ReciprocalEdges | None = None,
        *,
        even_only: bool = False,
        groups=None,
        **moment_inputs,
    ) -> Tensor:
        """
        Args:
            edge_idx: (2, E).
            atom_type: (Na,).
            atom_feats: (Na, Nz, F, W_in).
            radial_basis: (E, radial_output_dim).
            harmonics: (E, W_h).
            groups: Optional GPU species groups shared across this graph.
            **moment_inputs: Additional per-atom inputs used by the selected interaction.

        Returns:
            (Na, Nz, F, W_out).
        """
        x = atom_feats
        if self.linear_channel_input is not None:
            x = self.linear_channel_input(x)
        am = self.atomic_moment(
            edge_idx, x, radial_basis, harmonics, reciprocal=reciprocal, **moment_inputs
        )
        am = (
            self.linear_channel_atomic(am, atom_type)
            if groups is None
            else groups.apply(self.linear_channel_atomic, am)
        )
        hm = self.hyper_moment(am, atom_type, even_only=even_only)
        if self.linear_channel_hyper is not None:
            hm = self.linear_channel_hyper(hm)

        if self.residual:
            skip = atom_feats[..., : self.residual_size]
            if even_only:
                skip = skip[:, :1]
            if self.linear_channel_residual is not None:
                skip = (
                    self.linear_channel_residual(skip, atom_type)
                    if groups is None
                    else groups.apply(self.linear_channel_residual, skip)
                )
            if self.residual_size == hm.shape[-1]:
                return hm + skip

            hm = torch.cat(
                [hm[..., : self.residual_size] + skip, hm[..., self.residual_size :]],
                dim=-1,
            )

        return hm


class Layer(LayerBase):
    """Nonmagnetic interaction with one sector or spatial parity sectors."""

    modes = ("none", "parity")

    def __init__(
        self,
        F: int,
        feature_max_L: int,
        polyadics_max_L: int,
        atomic_moment_max_L: int | None,
        num_atom_types: int,
        num_average_neigh: float,
        radial_output_dim: int,
        radial_mlp_hidden_layers: int | list[int] = 2,
        out_max_L: int | None = None,
        hyper_moment_max_L: int | None = None,
        max_degree: int = 3,
        tp_path_mode: str = "lite",
        tp_path_polar_only: bool = False,
        level: int = None,
        use_linear_channel_input: bool = False,
        use_linear_channel_hyper: bool = False,
        use_linear_channel_residual: bool = True,
        atomic_moment_weight_mode: str = "species_none",
        residual_weight_mode: str = "species_scale",
        hyper_moment_weight_mode: str = "species_none",
        residual: bool = True,
        z2_sym_mode: str | None = None,
        edge_strategy: str = "dense",
        atom_strategy: str = "fused",
        backend: str = "torch",
        path_weight_mode: str | None = None,
        radial_silu: str = "torch",
    ):
        super().__init__(
            F=F,
            feature_max_L=feature_max_L,
            polyadics_max_L=polyadics_max_L,
            atomic_moment_max_L=atomic_moment_max_L,
            num_atom_types=num_atom_types,
            num_average_neigh=num_average_neigh,
            radial_output_dim=radial_output_dim,
            radial_mlp_hidden_layers=radial_mlp_hidden_layers,
            out_max_L=out_max_L,
            hyper_moment_max_L=hyper_moment_max_L,
            max_degree=max_degree,
            tp_path_mode=tp_path_mode,
            tp_path_polar_only=tp_path_polar_only,
            level=level,
            use_linear_channel_input=use_linear_channel_input,
            use_linear_channel_hyper=use_linear_channel_hyper,
            use_linear_channel_residual=use_linear_channel_residual,
            atomic_moment_weight_mode=atomic_moment_weight_mode,
            residual_weight_mode=residual_weight_mode,
            hyper_moment_weight_mode=hyper_moment_weight_mode,
            residual=residual,
            z2_sym_mode=z2_sym_mode,
            edge_strategy=edge_strategy,
            atom_strategy=atom_strategy,
            backend=backend,
            path_weight_mode=path_weight_mode,
            radial_silu=radial_silu,
        )

    def _build_atomic_moment(self, common, *, path_weight_mode, radial_silu):
        return AtomicMoment(
            Nz=NZ[self.z2_sym_mode],
            path_weight_mode=path_weight_mode,
            radial_silu=radial_silu,
            **common,
        )

    def forward(
        self,
        edge_idx: Tensor,
        atom_type: Tensor,
        atom_feats: Tensor,
        radial_basis: Tensor,
        harmonics: Tensor,
        reciprocal: ReciprocalEdges | None = None,
        *,
        even_only: bool = False,
        groups=None,
    ) -> Tensor:
        """Update spatial features using edge geometry and neighboring atom features."""
        return super().forward(
            edge_idx,
            atom_type,
            atom_feats,
            radial_basis,
            harmonics,
            reciprocal,
            even_only=even_only,
            groups=groups,
        )


class LayerCollinear(LayerBase):
    """Interaction conditioned on a signed scalar moment per atom."""

    modes = ("collinear",)

    def _build_atomic_moment(self, common, layer_index=0, **options):
        return AtomicMomentCollinear(**common, **options)


class LayerMagnetic(LayerBase):
    """Interaction conditioned on vector moments and their harmonics."""

    modes = ("time_reversal",)

    def _build_atomic_moment(
        self,
        common,
        layer_index=0,
        tiled_first_layer=False,
        indexed_sender_moment=False,
        **options,
    ):
        if layer_index == 0:
            return AtomicMomentMagneticFirst(
                **common,
                **options,
                tiled_first_layer=tiled_first_layer,
                indexed_sender_moment=indexed_sender_moment,
            )

        return AtomicMomentMagnetic(**common, **options)
