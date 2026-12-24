"""Read out atomic and structure tensors from compact features.

AtomicTensor predicts natural tensors per atom. StructureTensor pools
the same independent components over atoms.

Each rank selects one sector for all its copies. For a single Cartesian
tensor with definite inversion parity, all ranks have the same sign. For
example, the antisymmetric part of a polar matrix is an even vector.
"""

import re

import torch
from natto.ops import rank_slice, width
from torch import Tensor, nn

from carnet import warnings
from carnet.module.linear import LinearMap
from carnet.module.mlp import MLP
from carnet.module.scatter import scatter
from carnet.module.tensor_norm import LayerNorm
from carnet.utils import BufferDict

#: Character of a target under a Z2 operation, in the order of its sector bit
CHARACTERS = ("even", "odd")


def parse_output_signature(signature, mode):
    """Read the rank counts and inversion bit of each labelled rank.

    Args:
        signature: Multiplicities keyed by integer rank or rank with an e/o suffix.
        mode: Spatial model mode or internal backbone symmetry mode.

    Returns:
        Integer rank counts and inversion bits keyed by rank.

    Raises:
        ValueError: Missing or invalid ranks, counts or inversion labels.
    """
    if not isinstance(signature, dict) or not signature:
        raise ValueError("Provide model.output_signature with a count for each rank.")

    ranks = {}
    inversion = {}
    for key, count in signature.items():
        if type(key) is int and key >= 0:
            rank = key
            if mode == "parity":
                raise ValueError(f"Specify {rank}e or {rank}o in parity mode.")
        elif isinstance(key, str) and re.fullmatch(r"(0|[1-9][0-9]*)[eo]", key):
            rank = int(key[:-1])
            inversion[rank] = int(key[-1] == "o")
        else:
            raise ValueError(
                f"Invalid output rank {key!r}. Use an integer or a key like 1o."
            )
        if rank in ranks:
            raise ValueError(f"Specify output rank {rank} only once.")
        if type(count) is not int or count < 1:
            raise ValueError(f"Expected a positive multiplicity for {key!r}.")
        ranks[rank] = count

    if mode in ("none", "no_parity") and inversion:
        warnings.warn("Ignoring e/o suffixes in model.output_signature for no_parity.")
        inversion = {}

    return ranks, inversion


class AtomicTensor(nn.Module):
    """Per-atom irreducible outputs from compact features of every layer.

    Sum linear channel maps across layers, with optional metric-correct
    normalization on the last layer. Each rank selects its output sector. Even scalars go through an MLP and may carry a bias per species.
    Odd scalars use a linear map without a bias to preserve their sign change.

    Use integer ranks for `no_parity`. In parity mode each rank has one
    inversion suffix, `e` or `o`, for all its copies.

    A target the backbone cannot represent raises ``ValueError`` when the head is
    built. In no_parity mode, suffixes are ignored with a warning.

    A backbone whose layers do not all reach the same weight (``final_output_max_L``
    above ``feature_max_L``) passes its ``layer_max_L``: each output then sums over the
    layers holding its weight.

    Args:
        layer_max_L: Maximum available rank of each supplied feature tensor.
        in_features: Channels F.
        output_signature: Counts by rank, e.g. ``{1: 1}`` or ``{"1o": 1}``.
        z2_sym_mode: The mode of the backbone, as in :class:`carnet.model.backbone.BackboneBase`.
        time_reversal: Character of the target under time reversal, ``even`` or
            ``odd``.
        polar_only: The backbone was built with ``tp_path_polar_only``, so a feature
            of weight l has inversion character (-1)^l, or (-1)^(l + t) in sector t
            of the ``time_reversal`` mode, whose moment harmonics are labeled polar.
        target_shift: Per-species or global offset for even scalars.
        target_scale: Per-species or global scale for each rank.
        hidden_features: Hidden layer widths or number of layers for the even-scalar MLP.
        element_bias: Add a learned bias per species to even scalars. Then
            ``num_atom_types`` is required, and ``atom_type`` in :meth:`forward`.
        num_atom_types: Number of species.
        use_layer_norm: Normalize the last layer's features.
        normalization: Passed to :class:`carnet.module.tensor_norm.LayerNorm`.

    Raises:
        ValueError: If the target cannot be represented by the backbone.
    """

    def __init__(
        self,
        layer_max_L: list[int],
        in_features: int,
        output_signature: dict[int | str, int],
        *,
        z2_sym_mode: str = "none",
        time_reversal: str = "even",
        polar_only: bool = False,
        target_shift: dict | None = None,
        target_scale: dict | None = None,
        hidden_features: list[int] | int = 1,
        element_bias: bool = False,
        num_atom_types: int | None = None,
        use_layer_norm: bool = True,
        normalization: str = "cartesian_component",
    ):
        super().__init__()
        output_signature, inversion = parse_output_signature(
            output_signature, z2_sym_mode
        )
        _check_character("time_reversal", time_reversal)
        time_bit = CHARACTERS.index(time_reversal)
        if z2_sym_mode in ("none", "parity") and time_bit:
            raise ValueError("A time-odd target needs a magnetic backbone.")
        if z2_sym_mode not in ("none", "parity", "time_reversal", "collinear"):
            raise ValueError(f"Unknown z2_sym_mode {z2_sym_mode!r}.")

        if polar_only:
            # Vector moment harmonics contribute an extra inversion sign in the
            # time-odd sector. Collinear carriers have rank zero.
            offset = time_bit if z2_sym_mode == "time_reversal" else 0
            for rank, bit in inversion.items():
                if (rank + offset) % 2 != bit:
                    raise ValueError(
                        f"Polar-only paths cannot produce {rank}{'eo'[bit]}."
                    )

        self.sectors = (
            inversion
            if z2_sym_mode == "parity"
            else dict.fromkeys(output_signature, time_bit)
        )
        if element_bias and num_atom_types is None:
            raise ValueError("element_bias needs num_atom_types.")
        L = max(output_signature)
        missing = sorted(l for l in output_signature if l > max(layer_max_L))
        if missing:
            raise ValueError(
                f"No layer holds the output weights {missing}: "
                f"layer_max_L is {layer_max_L}."
            )
        self.max_rank = L
        self.layer_max_L = list(layer_max_L)
        self.mlp_scalar = self.sectors.get(0) == 0
        self.layer_norm = (
            LayerNorm(in_features, min(L, layer_max_L[-1]), normalization=normalization)
            if use_layer_norm
            else None
        )
        shifts = {str(k): v for k, v in (target_shift or {}).items()}
        scales = {str(k): v for k, v in (target_scale or {}).items()}
        self.kernel = nn.ModuleDict()
        for l, n in output_signature.items():
            if l == 0 and self.mlp_scalar:
                self.kernel[str(l)] = _AtomicScalar(
                    len(layer_max_L),
                    in_features,
                    hidden_features,
                    n,
                    num_atom_types,
                    element_bias=element_bias,
                    atomic_shift=shifts.get("0"),
                    atomic_scale=scales.pop("0", None),
                )
            else:
                # keyed by layer, and only for the layers holding this weight
                self.kernel[str(l)] = nn.ModuleDict(
                    {
                        str(i): LinearMap(in_features, n)
                        for i, max_l in enumerate(layer_max_L)
                        if l <= max_l
                    }
                )

        self.scales = BufferDict(scales)

    def forward(
        self, atom_feats: list[Tensor], atom_type: Tensor | None = None
    ) -> dict[int, Tensor]:
        """
        Args:
            atom_feats: One (Na, Nz, F, W) tensor per layer.
            atom_type: Species of each atom, for ``element_bias``. Shape (Na,).

        Returns:
            ``{l: (Na, n_l, 2l + 1)}`` from the requested sector of each rank.
        """
        feats = list(atom_feats)
        for i, (x, max_l) in enumerate(zip(feats, self.layer_max_L, strict=True)):
            needed = min(max_l, self.max_rank)
            if x.shape[-1] < width(needed):
                raise ValueError(
                    f"Layer {i} has features of width {x.shape[-1]} but the head "
                    f"reads weight {needed} from it: set layer_max_L to the weights "
                    "the backbone produces."
                )
        if self.layer_norm is not None:
            feats[-1] = self.layer_norm(feats[-1][..., : width(self.max_rank)])

        out = {}
        for l, sector in self.sectors.items():
            block = rank_slice(l)
            data = [x[:, sector, :, block] for x in feats]
            kernel = self.kernel[str(l)]
            if l == 0 and self.mlp_scalar:
                out[l] = kernel(data, atom_type)
            else:
                out[l] = sum(fn(data[int(i)]) for i, fn in kernel.items())

                if str(l) in self.scales:
                    scale = self.scales[str(l)]
                    out[l] = out[l] * (scale[atom_type] if scale.ndim else scale)

        return out


class StructureTensor(nn.Module):
    """Pool compact atomic contributions and normalize at structure level.

    Args:
        reduce: Sum or mean over the atoms of each structure.
        target_shift: Structure offsets for even scalars.
        target_scale: Structure scales by rank.
        **atomic_options: Feature and symmetry settings for AtomicTensor.
    """

    def __init__(
        self, *, reduce="mean", target_shift=None, target_scale=None, **atomic_options
    ):
        super().__init__()
        self.atomic = AtomicTensor(**atomic_options)
        self.reduce = reduce
        # An additive offset would break the sign change of an odd scalar.
        shifts = {str(k): v for k, v in (target_shift or {}).items()}
        shift = shifts.get("0") if self.atomic.mlp_scalar else None
        self.register_buffer("scalar_shift", shift)
        self.scales = BufferDict({str(k): v for k, v in (target_scale or {}).items()})

    def forward(
        self,
        features: list[Tensor],
        atom_type: Tensor,
        num_atoms: Tensor,
        batch: Tensor | None = None,
    ) -> dict[int, Tensor]:
        """Predict one tensor per structure.

        Args:
            features: Layer features of shape (atoms, sectors, channels, width).
            atom_type: Species index for each atom.
            num_atoms: Atom counts per structure.
            batch: Structure index per atom. Inferred from counts when omitted.

        Returns:
            Blocks of shape (structures, multiplicity, 2 * rank + 1) keyed by rank.
        """
        values = self.atomic(features, atom_type)
        if batch is None:
            batch = torch.repeat_interleave(num_atoms, output_size=atom_type.shape[0])

        for rank, q in values.items():
            q = scatter(q, batch, reduce=self.reduce, dim=0, dim_size=len(num_atoms))
            if str(rank) in self.scales:
                q = q * self.scales[str(rank)]
            if rank == 0 and self.scalar_shift is not None:
                q = q + self.scalar_shift
            values[rank] = q

        return values


class _AtomicScalar(nn.Module):
    def __init__(
        self,
        num_layers: int,
        in_features: int,
        hidden_features: list[int] | int,
        out_features: int,
        num_atom_types: int,
        atomic_shift: Tensor = None,
        atomic_scale: Tensor = None,
        element_bias: bool = True,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Linear(in_features, out_features) for _ in range(num_layers - 1)
        )
        if isinstance(hidden_features, int):
            hidden_features = [in_features] * hidden_features
        self.layers.append(
            MLP(in_features, out_features, hidden_features, out_activation=False)
        )

        self.register_buffer("atomic_shift", atomic_shift)
        self.register_buffer("atomic_scale", atomic_scale)

        # Register a separate bias for each atomic type
        if element_bias:
            self.element_bias = nn.Parameter(torch.zeros(num_atom_types))
        else:
            self.register_parameter("element_bias", None)

    def forward(self, atom_feats: list[Tensor], atom_type: Tensor) -> Tensor:
        """
        Args:
            atom_feats: list of atomic features, each of shape (n_atoms, F, 1).
                The Nz axis has already been stripped by the caller (AtomicTensor).
            atom_type: The atomic type of each atom. Shape (n_atoms,).

        Returns:
            Shape (n_atoms, out_features, 1).
        """
        V = sum(
            layer(x.squeeze(-1))
            for layer, x in zip(self.layers, atom_feats, strict=True)
        ).unsqueeze(-1)

        if self.atomic_scale is not None:
            if self.atomic_scale.ndim == 0:
                V *= self.atomic_scale
            else:
                V *= self.atomic_scale[atom_type]

        if self.atomic_shift is not None:
            if self.atomic_shift.ndim == 0:
                V += self.atomic_shift
            else:
                V += self.atomic_shift[atom_type]

        # Bias for each atomic type
        if self.element_bias is not None:
            V += self.element_bias[atom_type].view(-1, 1, 1)  # (Na,) → (Na, 1, 1)

        return V


def _check_character(name: str, character: str) -> None:
    if character not in CHARACTERS:
        raise ValueError(f"{name} must be one of {CHARACTERS}; got {character!r}")
