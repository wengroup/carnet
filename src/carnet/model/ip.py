"""The compact CarNet interatomic potential: the portable PyTorch reference.

Same architecture as :mod:`carnet.legacy.ip` for ``z2_sym_mode`` ``"none"`` and
``"parity"``, with every feature stored in compact coordinates: (L + 1)^2
values per channel and sector instead of (3^(L+1) - 1) / 2. Only the spatial
operations change (edge harmonics, edge TP, atom TP, rank slicing); channel
mixing, radial networks and readout are CarNet's own modules, applied with
compact slice sizes.

Parameter names and shapes equal those of the full-array model, so a state dict
of :class:`carnet.legacy.ip.InteratomicPotential` loads into
:class:`InteratomicPotential` here unchanged. That is what the full-array
comparison tests use.

All four ``z2_sym_mode`` values are covered at backbone level: ``none``,
``parity``, ``time_reversal`` and ``collinear``; the interatomic potential
wraps all four modes. The nonmagnetic ML-IAP interface exchanges compact atom features.
"""

from functools import cache

import torch
from natto.ops import GENERAL_STRATEGY, ExactBuffers, slice_sizes, width
from torch import Tensor, nn

from carnet.data.species import SpeciesMap
from carnet.ext.lammps.utils import handle_lammps
from carnet.kernels._silu import radial_activation
from carnet.model._cutoff import as_cutoff_tensor
from carnet.model.prediction_head import PredictionHeadsMixin
from carnet.model.readout import StructureScalar
from carnet.model.zbl import ZBLEnergy
from carnet.module.harmonics import Harmonics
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
from carnet.module.radial import ChebyshevBasis, RadialBasis
from carnet.module.rank_defaults import (
    get_hyper_moment_iteration_ranks,
    resolve_atomic_moment_rank_default,
    resolve_backbone_rank_default,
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
                len(radial_basis), self.num_paths, self.F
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


def _per_layer(strategy: str | list[str], num_layers: int) -> list[str]:
    """One strategy for every layer, or a list with one per layer."""
    if isinstance(strategy, str):
        return [strategy] * num_layers
    if len(strategy) != num_layers:
        raise ValueError(f"need {num_layers} strategies, one per layer; got {strategy}")

    return list(strategy)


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


class Layer(nn.Module):
    """One interaction layer: channel mix, edge TP, channel mix, atom TP, residual.

    One class for every ``z2_sym_mode``; only the edge TP differs. Arguments are
    those of :class:`carnet.legacy.layer.Layer` (and its magnetic variants), and
    ``edge_strategy`` and ``atom_strategy``, how the edge and atom TPs are
    evaluated (see :mod:`natto.ops`), and ``backend``, where the ``fused``
    strategies run. The strategies give the same outputs and derivatives and
    leave the parameters unchanged.
    """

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
        z2_sym_mode: str = "none",
        layer_index: int = 0,
        m_radial_output_dim: int | None = None,
        m_radial_mlp_hidden_layers: int | list[int] = 2,
        edge_strategy: str = "dense",
        atom_strategy: str = "fused",
        backend: str = "torch",
        path_weight_mode: str | None = None,
        radial_silu: str = "torch",
        indexed_sender_moment: bool = False,
        tiled_first_layer: bool = False,
        moment_tp_strategy: str = "dense",
        collinear_mixing: str | None = None,
    ):
        super().__init__()
        if z2_sym_mode not in NZ:
            raise ValueError(
                f"z2_sym_mode must be one of {list(NZ)}; got {z2_sym_mode!r}"
            )
        if z2_sym_mode == "parity" and path_weight_mode not in (None, "original"):
            raise ValueError("Parity mode supports only 'original' path weights")
        if z2_sym_mode != "none" and radial_silu != "torch":
            raise ValueError(
                "GPU radial SiLU requires nonmagnetic single-sector features"
            )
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
        magnetic = dict(
            path_weight_mode=path_weight_mode,
            m_radial_output_dim=m_radial_output_dim,
            m_radial_mlp_hidden_layers=m_radial_mlp_hidden_layers,
        )
        if z2_sym_mode in ("none", "parity"):
            self.atomic_moment = AtomicMoment(
                Nz=Nz, path_weight_mode=path_weight_mode, radial_silu=radial_silu, **am
            )
        elif z2_sym_mode == "collinear":
            self.atomic_moment = AtomicMomentCollinear(
                **am, **magnetic, collinear_mixing=collinear_mixing
            )
        elif layer_index == 0:
            self.atomic_moment = AtomicMomentMagneticFirst(
                **am,
                **magnetic,
                moment_tp_strategy=moment_tp_strategy,
                tiled_first_layer=tiled_first_layer,
                indexed_sender_moment=indexed_sender_moment,
            )
        else:
            self.atomic_moment = AtomicMomentMagnetic(
                **am, **magnetic, moment_tp_strategy=moment_tp_strategy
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
        magnetic: dict[str, Tensor] | None = None,
        reciprocal: ReciprocalEdges | None = None,
        *,
        even_only: bool = False,
    ) -> Tensor:
        """
        Args:
            edge_idx: (2, E).
            atom_type: (Na,).
            atom_feats: (Na, Nz, F, W_in).
            radial_basis: (E, radial_output_dim).
            harmonics: (E, W_h).
            magnetic: Per-atom magnetic inputs of the magnetic modes:
                ``magmom_harmonics`` (Na, W_h) and ``magmom_radial`` for
                ``time_reversal``; ``magmom_radial`` and ``magmom_scaled``
                (Na,) for ``collinear``.

        Returns:
            (Na, Nz, F, W_out).
        """
        x = atom_feats
        if self.linear_channel_input is not None:
            x = self.linear_channel_input(x)
        options = dict(magnetic or {})
        if reciprocal is not None:
            options["reciprocal"] = reciprocal
        am = self.atomic_moment(edge_idx, x, radial_basis, harmonics, **options)
        am = self.linear_channel_atomic(am, atom_type)
        hm = self.hyper_moment(am, atom_type, even_only=even_only)
        if self.linear_channel_hyper is not None:
            hm = self.linear_channel_hyper(hm)

        if self.residual:
            skip = atom_feats[..., : self.residual_size]
            if even_only:
                skip = skip[:, :1]
            if self.linear_channel_residual is not None:
                skip = self.linear_channel_residual(skip, atom_type)
            hm = torch.cat(
                [hm[..., : self.residual_size] + skip, hm[..., self.residual_size :]],
                dim=-1,
            )

        return hm


class Backbone(nn.Module):
    """Embedding, shared edge geometry, and a stack of layers.

    Arguments are those of :class:`carnet.legacy.backbone.Backbone`, except that the
    ``time_reversal`` radial basis expands |m|^2 on [0, m_cut^2], as ``collinear`` does,
    which keeps it smooth at m = 0, and that the ``separate`` direction mode (m / |m|,
    singular at m = 0) is removed: the moment direction is m / m0 with a required
    ``magmom_scale`` m0, one for the data set (``by_dataset``, the default) or one per
    atom type (``by_species``). With ``by_species``, a species whose moments are
    zero or small (C in Fe-C) gets the floored scale 0.1 x the global RMS from
    ``carnet.data.dataset.get_magmom_rms_per_species``, so small moments on those atoms
    are amplified about 10x. Full-array ``time_reversal`` checkpoints do not transfer.

    ``edge_strategy`` and ``atom_strategy`` choose how the TPs of every layer are
    evaluated, or of each layer when given as a list (see :class:`Layer`);
    ``backend`` selects where fused TPs run. On CUDA, ``backend="triton"``
    also shares angular geometry in the ``none`` and ``parity`` modes when
    reciprocal radial sharing is active, the edge map contains a reverse pair,
    and ``polyadics_max_L`` is 2 or 3. The backbone evaluates harmonics once per
    representative and reconstructs reverse directions by rank parity. This applies to
    dense TP strategies as well, since geometry is prepared before the layers.

    For the nonmagnetic model, ``radial_silu`` selects the radial MLP's SiLU
    derivatives. Choose ``"torch"`` for PyTorch, or explicitly choose
    ``"triton"`` or ``"tilelang"`` for contiguous CUDA float32 training.
    The default is ``"torch"`` for every TP backend. GPU derivatives require
    contiguous CUDA FP32 activations during training. Evaluation uses PyTorch.

    Attributes:
        layer_max_L: Maximum weight of the features of each layer, for
            :class:`carnet.model.heads.AtomicTensor`.
    """

    def __init__(
        self,
        F: int,
        feature_max_L: int,
        polyadics_max_L: int,
        num_atom_types: int,
        r_cut: Tensor,
        num_layers: int,
        num_average_neigh: float,
        final_output_max_L: int = None,
        atomic_moment_max_L: int = None,
        hyper_moment_max_L: int = None,
        max_degree: int = 3,
        radial_basis_degree: int = 8,
        radial_basis_type: str = "chebyshev",
        radial_mlp_hidden_layers: list[int] | int = 2,
        tp_path_mode: str = "lite",
        tp_path_polar_only: bool = False,
        level: int = None,
        z2_sym_mode: str = "none",
        use_linear_channel_input: bool = False,
        use_linear_channel_hyper: bool = False,
        use_linear_channel_residual: bool = True,
        atomic_moment_weight_mode: str = "species_none",
        residual_weight_mode: str = "species_scale",
        hyper_moment_weight_mode: str = "species_none",
        residual: bool = True,
        m_cut: Tensor | None = None,
        m_radial_basis_degree: int | None = None,
        m_radial_mlp_hidden_layers: list[int] | int = 2,
        magmom_polyadics_mode: str = "by_dataset",
        magmom_scale: Tensor | None = None,
        magnetic_basis_weight_mode: str = "species_none",
        edge_strategy: str | list[str] = "dense",
        atom_strategy: str | list[str] = "fused",
        backend: str = "torch",
        path_weight_mode: str | None = None,
        radial_sharing: str = "reciprocal",
        radial_silu: str = "torch",
        indexed_sender_moment: bool = False,
        tiled_first_layer: bool = False,
        moment_tp_strategy: str = "dense",
        collinear_mixing: str | None = None,
        prune_final_sector: bool = False,
    ):
        super().__init__()
        if collinear_mixing is not None and z2_sym_mode != "collinear":
            raise ValueError("collinear_mixing requires collinear mode")
        if moment_tp_strategy not in ("dense", "sparse"):
            raise ValueError("moment_tp_strategy must be dense or sparse")
        if moment_tp_strategy == "sparse" and z2_sym_mode != "time_reversal":
            raise ValueError(
                "Sparse atom-local moment products require time_reversal mode"
            )
        if tiled_first_layer and z2_sym_mode != "time_reversal":
            raise ValueError("tiled_first_layer requires time_reversal mode")
        if indexed_sender_moment and z2_sym_mode != "time_reversal":
            raise ValueError("indexed_sender_moment requires time_reversal mode")
        if radial_sharing not in ("directed", "reciprocal"):
            raise ValueError("radial_sharing must be directed or reciprocal")
        self.radial_sharing = radial_sharing
        self.backend = backend
        self.num_layers = num_layers
        self.z2_sym_mode = z2_sym_mode
        self.Nz = NZ[z2_sym_mode]
        self.magmom_polyadics_mode = magmom_polyadics_mode
        self.final_output_max_L = resolve_backbone_rank_default(
            feature_max_L, final_output_max_L
        )
        # forward truncates every layer to final_output_max_L
        inner_L = min(feature_max_L, self.final_output_max_L)
        self.layer_max_L = [inner_L] * (num_layers - 1) + [self.final_output_max_L]
        self.radial_module = RadialBasis(
            radial_basis_degree, r_cut, envelope=6, basis_type=radial_basis_type
        )
        self.atom_embedding = nn.Embedding(num_atom_types, F)
        self.harmonics = Harmonics(polyadics_max_L)

        m_radial_output_dim = None
        if z2_sym_mode == "time_reversal":
            if magmom_polyadics_mode not in ("by_dataset", "by_species"):
                raise ValueError(
                    "magmom_polyadics_mode must be 'by_dataset' or 'by_species' (the "
                    "'separate' mode, singular at m = 0, is removed); got "
                    f"{magmom_polyadics_mode!r}"
                )
            if magmom_scale is None:
                raise ValueError(
                    "time_reversal needs magmom_scale: the moment scale m0, one value "
                    "for 'by_dataset' or one per atom type for 'by_species'"
                )
            self.register_buffer("magmom_scale", magmom_scale, persistent=False)
            # basis of m^2 on [0, m_cut^2], as in collinear: smooth at m = 0
            self.magmom_radial_module = ChebyshevBasis(
                degree=8 if m_radial_basis_degree is None else m_radial_basis_degree,
                r_max=m_cut**2,
            )
            m_radial_output_dim = self.magmom_radial_module.output_dim
        elif z2_sym_mode == "collinear":
            # time-even basis of m^2 on [0, m_cut^2], time-odd carrier m / m0
            degree = 2 if m_radial_basis_degree is None else m_radial_basis_degree
            self.magmom_radial_module = ChebyshevBasis(degree=degree, r_max=m_cut**2)
            if magnetic_basis_weight_mode == "species_scale":
                self.magmom_radial_species_scale = nn.Parameter(
                    torch.ones(num_atom_types, degree + 1)
                )
            elif magnetic_basis_weight_mode == "species_none":
                self.register_parameter("magmom_radial_species_scale", None)
            else:
                raise ValueError(
                    "magnetic_basis_weight_mode must be 'species_none' or "
                    f"'species_scale'; got {magnetic_basis_weight_mode!r}"
                )
            scale = torch.as_tensor(1.0 if magmom_scale is None else magmom_scale)
            self.register_buffer("magmom_scale", scale, persistent=False)
            m_radial_output_dim = self.magmom_radial_module.output_dim

        edge_strategies = _per_layer(edge_strategy, num_layers)
        atom_strategies = _per_layer(atom_strategy, num_layers)
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            last = i == num_layers - 1
            self.layers.append(
                Layer(
                    F=F,
                    feature_max_L=0 if i == 0 else feature_max_L,
                    polyadics_max_L=polyadics_max_L,
                    atomic_moment_max_L=atomic_moment_max_L,
                    num_atom_types=num_atom_types,
                    num_average_neigh=num_average_neigh,
                    radial_output_dim=self.radial_module.output_dim,
                    radial_mlp_hidden_layers=radial_mlp_hidden_layers,
                    out_max_L=self.final_output_max_L if last else feature_max_L,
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
                    layer_index=i,
                    m_radial_output_dim=m_radial_output_dim,
                    m_radial_mlp_hidden_layers=m_radial_mlp_hidden_layers,
                    path_weight_mode=path_weight_mode,
                    radial_silu=radial_silu,
                    moment_tp_strategy=moment_tp_strategy,
                    collinear_mixing=collinear_mixing,
                    tiled_first_layer=tiled_first_layer,
                    indexed_sender_moment=indexed_sender_moment,
                    edge_strategy=edge_strategies[i],
                    atom_strategy=atom_strategies[i],
                    backend=backend,
                )
            )

        self.prune_final_sector = prune_final_sector
        if prune_final_sector:
            if self.Nz != 2:
                raise ValueError("prune_final_sector requires two sectors")
            products = self.layers[-1].hyper_moment.tp
            if products:
                products[-1].prepare_even_output()

    def forward(
        self,
        edge_vector: Tensor,
        edge_idx: Tensor,
        atom_type: Tensor,
        return_all: bool = False,
        scalar_only: bool = False,
        magmom: Tensor | None = None,
        reciprocal: ReciprocalEdges | None = None,
        *,
        lammps_data=None,
    ) -> list[Tensor]:
        """
        Args:
            lammps_data: ML-IAP atom domain used for inter-layer feature exchange.
            magmom: Magnetic moments, (Na, 3) for ``time_reversal`` and (Na,)
                for ``collinear``.

        Returns:
            Features of every layer (``return_all``) or the last, with shape
            (Na, S, F, W). S is Nz except in the final layer when
            ``prune_final_sector=True``, where it is one. W is
            (final_output_max_L + 1)^2, or one with ``scalar_only=True``.
        """
        x = self.atom_embedding(atom_type)[:, None, :, None]  # (Na, 1, F, 1)
        if self.Nz == 2:
            x = torch.cat([x, torch.zeros_like(x)], dim=1)

        if self.radial_sharing == "directed":
            reciprocal = None
        radial_vectors = edge_vector
        if reciprocal is not None:
            if len(reciprocal.weight_rows) != edge_idx.shape[1]:
                raise ValueError(
                    "reciprocal metadata and graph have different edge counts"
                )
            radial_vectors = edge_vector.index_select(0, reciprocal.representative_edge)
        share_angles = (
            reciprocal is not None
            and self.z2_sym_mode in ("none", "parity")
            and self.backend == "triton"
            and edge_vector.is_cuda
            and len(reciprocal.reverse_edge) > 0
            and self.harmonics.L in (2, 3)
        )
        directions = nn.functional.normalize(
            radial_vectors if share_angles else edge_vector, dim=-1
        )
        harmonics = self.harmonics(directions)
        if share_angles:
            from carnet.kernels._angular_triton import expand_harmonics

            harmonics = expand_harmonics(harmonics, reciprocal)
        radial = self.radial_module(torch.linalg.vector_norm(radial_vectors, dim=-1))
        magnetic = self._magnetic(magmom, atom_type)

        out = []
        size = 1 if scalar_only else width(self.final_output_max_L)
        for i, layer in enumerate(self.layers):
            if lammps_data is not None and i:
                nlocal = lammps_data.nlocal
                domain = (nlocal, len(atom_type) - nlocal)
                x = handle_lammps(x, lammps_data, domain, first_layer=False)
            x = layer(
                edge_idx,
                atom_type,
                x,
                radial,
                harmonics,
                magnetic,
                reciprocal,
                even_only=self.prune_final_sector and i == self.num_layers - 1,
            )
            if lammps_data is not None:
                x = x[: lammps_data.nlocal]
            if return_all or i == self.num_layers - 1:
                out.append(x[..., :size])
        return out

    def _magnetic(self, magmom, atom_type) -> dict[str, Tensor] | None:
        if self.z2_sym_mode == "collinear":
            radial = self.magmom_radial_module(magmom**2, idx=atom_type)
            if self.magmom_radial_species_scale is not None:
                radial = radial * self.magmom_radial_species_scale[atom_type]
            scale = self.magmom_scale
            if scale.ndim > 0:
                scale = scale[atom_type]
            return dict(magmom_radial=radial, magmom_scaled=magmom / scale)
        if self.z2_sym_mode != "time_reversal":
            return None
        # m / m0 is polynomial in m, so the harmonics are smooth at m = 0
        if self.magmom_polyadics_mode == "by_dataset":
            direction = magmom / self.magmom_scale
        else:
            direction = magmom / self.magmom_scale[atom_type].unsqueeze(-1)
        return dict(
            magmom_harmonics=self.harmonics(direction),
            magmom_radial=self.magmom_radial_module(
                (magmom * magmom).sum(dim=-1), idx=atom_type
            ),
        )


class InteratomicPotential(PredictionHeadsMixin, nn.Module):
    """Energy model on the compact backbone.

    For collinear energies set `z2_sym_mode="collinear"` and pass signed scalar
    moments via the `magmom` keyword. Magnetic cutoff, moment scale, and the
    squared-moment one-body shift follow the full-storage collinear potential.

    Collinear sector mixing uses the configured backend. Set collinear_mixing
    to "torch", "triton" or "tilelang" to override it. Inherited GPU mixing uses
    CUDA FP32 and falls back to PyTorch for other devices or dtypes.
    Set moment_tp_strategy="sparse" to execute atom-local vector moment products
    with the selected backend. The default is dense PyTorch.

    Select tiled_first_layer=True with fused edges and Triton or TileLang to
    combine the first two noncollinear contractions on FP32 CUDA tensors.

    For vector moments use ``z2_sym_mode="time_reversal"`` with ``magmom_scale``.
    The backbone expands squared moment lengths; the fitted one-body energy
    uses moment lengths as in the full-storage vector potential.

    Arguments are those of :class:`carnet.legacy.ip.InteratomicPotential`, and
    ``edge_strategy``, ``atom_strategy`` and ``backend`` of :class:`Backbone`.
    With ``radial_sharing="reciprocal"`` (default), pass a graph's
    :class:`ReciprocalEdges` to share distance-dependent weights. Use
    ``radial_sharing="directed"`` to evaluate one radial row per edge.
    With prune_final_sector=True, a two-sector energy model evaluates only
    the terminal even sector. This requires a fused final atom product when
    the maximum degree exceeds one. A pruned backbone returns one sector in its final layer.

    ``num_prediction_heads`` independent energy readouts share the backbone;
    ``prediction_head`` selects one readout per structure, defaulting to head 0.
    """

    def __init__(
        self,
        F: int,
        feature_max_L: int,
        polyadics_max_L: int,
        atomic_numbers: list[int],
        r_cut: float,
        num_layers: int,
        num_average_neigh: float,
        atomic_moment_max_L: int | None = None,
        hyper_moment_max_L: int | None = None,
        max_degree: int = 3,
        radial_basis_degree: int = 8,
        radial_basis_type: str = "chebyshev",
        radial_mlp_hidden_layers: list[int] | int = 2,
        tp_path_mode: str = "full",
        tp_path_polar_only: bool | None = None,
        level: int = None,
        use_linear_channel_input: bool = False,
        use_linear_channel_hyper: bool = False,
        use_linear_channel_residual: bool = True,
        atomic_moment_weight_mode: str = "species_none",
        residual_weight_mode: str = "species_scale",
        hyper_moment_weight_mode: str = "species_none",
        residual: bool = True,
        output_mlp_hidden_layers: list[int] | int = 2,
        atomic_energy_shift: dict[int, float | list[float]] | Tensor | None = None,
        atomic_energy_scale: Tensor = None,
        element_bias: bool = True,
        use_zbl: bool = False,
        zbl_trainable: bool = True,
        z2_sym_mode: str = "none",
        edge_strategy: str | list[str] = "dense",
        atom_strategy: str | list[str] = "fused",
        backend: str = "torch",
        path_weight_mode: str | None = None,
        radial_sharing: str = "reciprocal",
        radial_silu: str = "torch",
        num_prediction_heads: int = 1,
        *,
        m_cut: Tensor | None = None,
        magmom_scale: Tensor | None = None,
        m_radial_basis_degree: int | None = None,
        m_radial_mlp_hidden_layers: list[int] | int = 2,
        magmom_polyadics_mode: str = "by_dataset",
        indexed_sender_moment: bool = False,
        tiled_first_layer: bool = False,
        moment_tp_strategy: str = "dense",
        collinear_mixing: str | None = None,
        magnetic_basis_weight_mode: str = "species_none",
        atomic_energy_shift_basis_degree: int = 0,
        prune_final_sector: bool = False,
    ):
        super().__init__()
        self.species_map = SpeciesMap(atomic_numbers)
        num_atom_types = len(atomic_numbers)
        atomic_energy_scale = self.species_map.compact_table(atomic_energy_scale)
        atomic_energy_shift = self.species_map.compact_table(atomic_energy_shift)
        if z2_sym_mode not in NZ:
            raise ValueError(f"Unsupported compact energy model mode: {z2_sym_mode!r}")
        collinear = z2_sym_mode == "collinear"
        magnetic = collinear or z2_sym_mode == "time_reversal"
        if magnetic:
            m_cut = self.species_map.compact_table(
                as_cutoff_tensor(4.0 if m_cut is None else m_cut, "m_cut")
            )
            magmom_scale = self.species_map.compact_table(magmom_scale)
            if magmom_scale is not None:
                magmom_scale = magmom_scale.to(dtype=torch.get_default_dtype())
        self.backbone = Backbone(
            prune_final_sector=prune_final_sector,
            F=F,
            feature_max_L=feature_max_L,
            polyadics_max_L=polyadics_max_L,
            num_atom_types=num_atom_types,
            r_cut=as_cutoff_tensor(r_cut, "r_cut"),
            num_layers=num_layers,
            num_average_neigh=num_average_neigh,
            final_output_max_L=0,
            atomic_moment_max_L=atomic_moment_max_L,
            hyper_moment_max_L=hyper_moment_max_L,
            max_degree=max_degree,
            radial_basis_degree=radial_basis_degree,
            radial_basis_type=radial_basis_type,
            radial_mlp_hidden_layers=radial_mlp_hidden_layers,
            tp_path_mode=tp_path_mode,
            tp_path_polar_only=magnetic
            if tp_path_polar_only is None
            else tp_path_polar_only,
            level=level,
            z2_sym_mode=z2_sym_mode,
            m_cut=m_cut,
            magmom_scale=magmom_scale,
            m_radial_basis_degree=m_radial_basis_degree,
            m_radial_mlp_hidden_layers=m_radial_mlp_hidden_layers,
            magmom_polyadics_mode=magmom_polyadics_mode,
            tiled_first_layer=tiled_first_layer,
            indexed_sender_moment=indexed_sender_moment,
            moment_tp_strategy=moment_tp_strategy,
            collinear_mixing=collinear_mixing,
            magnetic_basis_weight_mode=magnetic_basis_weight_mode,
            use_linear_channel_input=use_linear_channel_input,
            use_linear_channel_hyper=use_linear_channel_hyper,
            use_linear_channel_residual=use_linear_channel_residual,
            atomic_moment_weight_mode=atomic_moment_weight_mode,
            residual_weight_mode=residual_weight_mode,
            hyper_moment_weight_mode=hyper_moment_weight_mode,
            residual=residual,
            edge_strategy=edge_strategy,
            atom_strategy=atom_strategy,
            path_weight_mode=path_weight_mode,
            radial_silu=radial_silu,
            radial_sharing=radial_sharing,
            backend=backend,
        )
        self.readout = StructureScalar(
            num_layers=num_layers,
            in_features=F,
            hidden_features=output_mlp_hidden_layers,
            num_atom_types=num_atom_types,
            atomic_shift=atomic_energy_shift,
            atomic_scale=atomic_energy_scale,
            element_bias=element_bias,
            atomic_energy_shift_mode="magnetic" if magnetic else None,
            m_cut=m_cut,
            m_one_body_degree=atomic_energy_shift_basis_degree,
            m_one_body_squared=collinear,
        )
        self._initialize_prediction_heads(num_prediction_heads)
        if use_zbl:
            self.zbl = ZBLEnergy(trainable=zbl_trainable)
        else:
            self.register_buffer("zbl", None)

    def forward(
        self,
        edge_vector: Tensor,
        edge_idx: Tensor,
        atom_type: Tensor,
        num_atoms: Tensor,
        batch: Tensor = None,
        reciprocal: ReciprocalEdges | None = None,
        prediction_head: Tensor | int | None = None,
        *,
        magmom: Tensor | None = None,
        lammps_data=None,
    ) -> tuple[Tensor, Tensor]:
        """Compute energies using the selected readout for each structure.

        Args:
            edge_vector: Edge displacements, shape (n_edges, 3).
            edge_idx: Receiver and sender indices, shape (2, n_edges).
            atom_type: Consecutive species indices, shape (n_atoms,).
            num_atoms: Atom counts, shape (n_configs,).
            batch: Structure index per atom, inferred from counts if omitted.
            reciprocal: Optional reverse-edge map for shared radial evaluation.
            lammps_data: Optional ML-IAP domain. Counts and batch cover owned atoms.
            magmom: Signed scalars (n_atoms,) for collinear mode or vectors
                (n_atoms, 3) for time reversal.
            prediction_head: One head index per structure, or a scalar selecting
                the same head for all structures. ``None`` selects head 0.

        Returns:
            Energy per configuration (n_configs,) and per atom (n_atoms,).
        """
        if self.backbone.z2_sym_mode == "collinear":
            if magmom is None or magmom.shape != atom_type.shape:
                raise ValueError(
                    "Collinear energy requires one signed scalar moment per atom"
                )
        elif self.backbone.z2_sym_mode == "time_reversal":
            if magmom is None or magmom.shape != (atom_type.numel(), 3):
                raise ValueError(
                    "Vector magnetic energy requires one 3-vector per atom"
                )
        elif magmom is not None:
            raise ValueError("magmom requires a magnetic energy model")
        feats = self.backbone(
            edge_vector,
            edge_idx,
            atom_type,
            return_all=True,
            scalar_only=True,
            reciprocal=reciprocal,
            magmom=magmom,
            lammps_data=lammps_data,
        )
        all_types = atom_type
        domain = (0, 0)
        if lammps_data is not None:
            nlocal = lammps_data.nlocal
            domain = (nlocal, len(atom_type) - nlocal)
            atom_type = atom_type[:nlocal]
            if magmom is not None:
                magmom = magmom[:nlocal]
        energy, e_atom = self._apply_prediction_head(
            feats,
            atom_type,
            num_atoms,
            batch,
            prediction_head,
            magmom_magnitude=magmom.norm(dim=-1)
            if self.backbone.z2_sym_mode == "time_reversal"
            else magmom,
        )
        if self.zbl is not None:
            zbl_conf, zbl_atom = self.zbl.get_energy(
                edge_vector,
                edge_idx,
                self.species_map.to_atomic_number(all_types),
                domain,
                lammps_data,
                batch,
                num_atoms,
            )
            energy = energy + zbl_conf
            e_atom = e_atom + zbl_atom

        return energy, e_atom
