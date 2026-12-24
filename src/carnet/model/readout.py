"""Energy readouts for interatomic potentials."""

import torch
from torch import Tensor, nn

from carnet.module.mlp import MLP
from carnet.module.radial import ChebyshevBasis
from carnet.module.scatter import scatter


# TODO, this is for extensive structure properties, where shift and scale done at the
#  atomic level. For intensive properties, shift and scale should be done at the
#  structure level.
class StructureScalarBase(nn.Module):
    """Map the scalar features of each interaction layer to an atomic energy.

    Args:
        num_layers: Number of interaction layers providing features.
        in_features: Channel count of each layer.
        hidden_features: Hidden widths, or number of hidden layers of width
            `in_features`, in the final layer's readout.
        num_atom_types: Number of compact species indices.
        atomic_shift: Scalar or per-species energy offset.
        atomic_scale: Scalar or per-species energy scale.
        element_bias: Learn an additional energy offset per species.
    """

    def __init__(
        self,
        num_layers: int,
        in_features: int,
        hidden_features: list[int] | int,
        num_atom_types: int,
        atomic_shift: Tensor = None,
        atomic_scale: Tensor = None,
        element_bias: bool = True,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.num_atom_types = num_atom_types

        # Linear mapping for atom features in early layers
        self.out_layers = nn.ModuleList(
            [nn.Linear(in_features, 1) for _ in range(num_layers - 1)]
        )

        # MLP for atom features in the last layer
        if isinstance(hidden_features, int):
            hidden_features = [in_features for _ in range(hidden_features)]

        self.out_layers.append(
            MLP(in_features, 1, hidden_features, out_activation=False)
        )

        # Dataset-derived shifts and scales may be recomputed for finetuning. Keep them
        # out of the state dict so constructor overrides survive checkpoint loading.
        self.register_buffer("atomic_scale", atomic_scale, persistent=False)

        self.register_buffer("atomic_shift", atomic_shift, persistent=False)

        # Register a separate bias for each atomic type
        if element_bias:
            self.element_bias = nn.Parameter(torch.zeros(num_atom_types))
        else:
            self.register_parameter("element_bias", None)

    def _atomic_energies(self, atom_feats, atom_type):
        assert len(atom_feats) == self.num_layers, "Incorrect number of atom feats."

        v_atom = 0
        for i, fn in enumerate(self.out_layers):
            # Select sector 0 (even / time-even) from the Nz axis, then squeeze the
            # scalar T dim. atom_feats[i]: (Na, Nz, F, 1) → af: (Na, F)
            af = atom_feats[i][:, 0, :, :]  # (Na, F, 1)
            v_atom += fn(af.squeeze(-1)).view(-1)  # shape (n_atoms,)

        # Shift and scale the output at the atomic level
        if self.atomic_scale is not None:
            if self.atomic_scale.ndim == 0:
                v_atom *= self.atomic_scale
            else:
                v_atom *= self.atomic_scale[atom_type]

        return v_atom

    def _sum_energies(self, v_atom, atom_type, num_atoms, batch):
        # Bias for each atomic type
        if self.element_bias is not None:
            v_atom += self.element_bias[atom_type]

        # Output of each configuration; (num_config,)
        if batch is None:
            batch = torch.repeat_interleave(num_atoms, output_size=v_atom.shape[0])
        v = scatter(v_atom, batch, reduce="sum", dim=0, dim_size=num_atoms.shape[0])

        return v, v_atom


class StructureScalar(StructureScalarBase):
    """Sum learned atomic energies with optional species shifts and scales."""

    def forward(self, atom_feats, atom_type, num_atoms, batch=None):
        """Return per-structure and per-atom energies for the spatial features."""
        v_atom = self._atomic_energies(atom_feats, atom_type)
        if self.atomic_shift is not None:
            shift = self.atomic_shift
            v_atom += shift if shift.ndim == 0 else shift[atom_type]

        return self._sum_energies(v_atom, atom_type, num_atoms, batch)


class StructureScalarMagnetic(StructureScalarBase):
    """Sum atomic energies with an optional moment-dependent one-body shift.

    Here `atomic_shift` holds one row of Chebyshev coefficients per species.
    Both magnetic modes use the squared moment magnitude normalized by the
    squared species cutoff, with the basis argument capped at one.
    """

    def __init__(
        self,
        num_layers: int,
        in_features: int,
        hidden_features: list[int] | int,
        num_atom_types: int,
        atomic_shift: Tensor | None = None,
        atomic_scale: Tensor | None = None,
        element_bias: bool = True,
        *,
        m_cut: Tensor | None = None,
        m_one_body_degree: int = 0,
    ):
        super().__init__(
            num_layers,
            in_features,
            hidden_features,
            num_atom_types,
            atomic_scale=atomic_scale,
            element_bias=element_bias,
        )
        self.one_body_magnetic = (
            OneBodyMagneticEnergy(
                degree=m_one_body_degree,
                m_cut=m_cut,
                W=atomic_shift,
            )
            if atomic_shift is not None
            else None
        )

    def forward(self, atom_feats, atom_type, num_atoms, batch=None, *, magmom_squared):
        """Return per-structure and per-atom energies including the one-body shift."""
        v_atom = self._atomic_energies(atom_feats, atom_type)
        if self.one_body_magnetic is not None:
            v_atom += self.one_body_magnetic(magmom_squared, atom_type)

        return self._sum_energies(v_atom, atom_type, num_atoms, batch)


class OneBodyMagneticEnergy(nn.Module):
    """One-body magnetic energy as a function of magnetic moment magnitude.

    Computes E_{0,z_i}(|m_i|) = Σ_n W[z_i, n] · T_n(x_i), where T_n are Chebyshev
    polynomials and x_i = min((|m_i| / m_cut)^2, 1).

    W holds the species coefficients fitted before training.

    Args:
        degree: Maximum Chebyshev polynomial degree. The basis has ``degree+1``
            functions T_0 … T_degree. Controls the :class:`ChebyshevBasis`.
        m_cut: Magnitude cutoff for Chebyshev normalization (r_min=0, r_max=m_cut^2).
            A 0-D tensor (shared by all species) or a per-species ``(num_atom_types,)`` tensor
            indexed by atom type (aligned with ``W``).
        W: Fitted coefficient tensor of shape ``(num_atom_types, degree+1)``.
           W[z, n] is the weight for species z and basis function T_n.
    """

    def __init__(self, degree: int, m_cut: Tensor, W: Tensor):
        super().__init__()
        if W.ndim != 2 or W.shape[1] != degree + 1:
            raise ValueError(
                f"`W` must be a 2D tensor with shape[1] == degree+1 == {degree + 1}; "
                f"got shape {W.shape}"
            )
        # This dataset-derived baseline may be recomputed for finetuning. Keeping it
        # out of the state dict lets the value used to construct a restored model take
        # effect instead of being overwritten by the checkpoint.
        self.register_buffer("W", W, persistent=False)
        # Expanding |m|^2 over [0, m_cut^2] is the same as expanding (|m|/m_cut)^2
        # over [0, 1].
        self.basis = ChebyshevBasis(degree=degree, r_max=m_cut**2)

    def forward(self, magmom_squared: Tensor, atom_type: Tensor) -> Tensor:
        """
        Args:
            magmom_squared: Squared moment magnitude for each atom.
                Shape (n_atoms,).
            atom_type: Compact type of each atom. Shape (n_atoms,). Also selects
                the per-species cutoff when ``m_cut`` is a per-species tensor.

        Returns:
            Per-atom one-body energy. Shape (n_atoms,).
        """
        T = self.basis(magmom_squared, idx=atom_type)  # (n_atoms, degree+1)

        return (self.W[atom_type] * T).sum(-1)
