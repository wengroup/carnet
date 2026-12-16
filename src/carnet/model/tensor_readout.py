"""Read compact features into the natural-tensor labels used by property datasets."""

import torch
from natto.ops import ExactBuffers, lift, width
from torch import Tensor

from carnet.model.heads import AtomicTensor
from carnet.module.scatter import scatter
from carnet.utils import BufferDict


class NaturalTensorReadout(ExactBuffers):
    """Predict per-atom or pooled natural tensors from compact layer features.

    Args:
        layer_max_L: Maximum available rank of each supplied feature tensor.
        in_features: Number of feature channels.
        hidden_features: Hidden layers of the scalar readout.
        output_signature: Natural tensor multiplicity for each output rank.
        num_atom_types: Number of species.
        target_shift: Target offsets. Atomic offsets apply to scalars only.
        target_scale: Scale for each output rank.
        element_bias: Learn an atomic scalar bias for each species.
        use_layer_norm: Normalize the final layer before reading its channels.
        reduce: Structure reduction, or None for per-atom output.
    """

    def __init__(
        self,
        layer_max_L,
        in_features,
        hidden_features,
        output_signature,
        num_atom_types,
        target_shift=None,
        target_scale=None,
        element_bias=True,
        use_layer_norm=True,
        reduce=None,
    ):
        super().__init__()
        self.reduce = reduce
        self.max_rank = max(output_signature)
        self.head = AtomicTensor(
            len(layer_max_L),
            in_features,
            output_signature,
            z2_sym_mode="none",
            inversion="even",
            time_reversal="even",
            layer_max_L=layer_max_L,
            hidden_features=hidden_features,
            element_bias=element_bias,
            num_atom_types=num_atom_types,
            use_layer_norm=use_layer_norm,
            normalization="cartesian_component",
        )
        shifts = {str(k): v for k, v in (target_shift or {}).items()}
        scales = {str(k): v for k, v in (target_scale or {}).items()}
        if reduce is None and "0" in self.head.kernel:
            scalar = self.head.kernel["0"]
            scalar.atomic_shift = shifts.pop("0", None)
            scalar.atomic_scale = scales.pop("0", None)
        self.shifts = BufferDict(shifts)
        self.scales = BufferDict(scales)
        for rank in output_signature:
            if rank >= 2:
                self.register_exact(f"lift_{rank}", lift(rank))

    def forward(
        self,
        features: list[Tensor],
        atom_type: Tensor,
        num_atoms: Tensor | None = None,
        batch: Tensor | None = None,
    ) -> dict[int, Tensor]:
        """Predict natural tensors in the dataset's Cartesian component order.

        Args:
            features: Compact features per layer, each shaped (atoms, sectors, channels, width).
            atom_type: Species index for each atom.
            num_atoms: Atoms per structure, required for structure reductions.
            batch: Structure index per atom. Inferred from counts when omitted.

        Returns:
            For each rank l, a tensor of shape (atoms or structures, multiplicity, 3**l).
        """
        features = [x[..., : width(self.max_rank)] for x in features]
        values = self.head(features, atom_type)
        if self.reduce is not None and batch is None:
            batch = torch.repeat_interleave(num_atoms, output_size=atom_type.shape[0])
        for rank, q in values.items():
            if self.reduce is not None:
                q = scatter(
                    q, batch, reduce=self.reduce, dim=0, dim_size=len(num_atoms)
                )
            if rank >= 2:
                q = q @ self.exact(f"lift_{rank}", q).T
            key = str(rank)
            if key in self.scales:
                scale = self.scales[key]
                if self.reduce is None and scale.ndim:
                    scale = scale[atom_type]
                q = q * scale
            if self.reduce is not None and key in self.shifts:
                q = q + self.shifts[key]
            values[rank] = q

        return values
