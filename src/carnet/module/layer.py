"""CarNet layer module."""

from typing import Any, Optional, Tuple

from torch import Tensor, nn

from carnet.ext.lammps.utils import handle_lammps, truncate_ghosts

from .atomic_moment import (
    AtomicMoment,
    AtomicMomentCollinear,
    AtomicMomentMagnetic,
    AtomicMomentMagneticFirst,
)
from .hyper_moment import HyperMoment
from .linear import SlicedLinearMap, SlicedLinearMap2, SlicedLinearMap3


class LayerBase(nn.Module):
    """
    Base class for CarNet interaction layers.

    Contains shared submodules (linear channels, hyper moment) and two helper
    methods used by all subclasses:

    - :meth:`_pre_am`: LAMMPS exchange + optional input channel mix, called
      before the atomic-moment computation.
    - :meth:`_post_am`: channel mix, hyper moment, residual, called after.

    Subclasses own their ``forward`` method and instantiate their specific
    ``self.atomic_moment`` in ``__init__``.
    """

    def __init__(
        self,
        F: int,
        L1: int,
        L2: int,
        L3: int,
        num_atom_types: int,
        num_average_neigh: float,
        radial_output_dim: int,
        radial_mlp_hidden_layers: int | list[int] = 2,
        max_out_L: int = None,
        max_degree: int = 3,
        tp_path_mode: str = "lite",
        tp_path_polar_only: bool = False,
        level: int = None,
        use_linear_channel_input: bool = False,
        use_linear_channel_hyper: bool = False,
        use_linear_channel_residual: bool = True,
        atomic_moment_weight_mode: str = "full",
        residual_weight_mode: str = "full",
        residual: bool = True,
        layer_index: int = None,
        Nz: int = 1,
    ):
        """
        Args:
            F: Channel dimension.
            L1: Max rank of the input feature tensor.
            L2: Max rank for the polyadics.
            L3: Max rank for the atomic moment tensor product.
            num_atom_types: Number of distinct atom types.
            num_average_neigh: Average number of neighbours (for normalisation).
            radial_output_dim: Output dimension of the precomputed radial basis.
            radial_mlp_hidden_layers: Hidden-layer sizes for the radial MLP.
                If int, that many hidden layers of size F are used.
            max_out_L: Max rank for the output feature tensor. Defaults to L3.
            max_degree: Max correlation degree for the hyper moment.
            tp_path_mode: Path-selection strategy for tensor products.
            tp_path_polar_only: Restrict tensor-product paths to polar-only coupling.
            level: Max level when tp_path_mode="level".
            use_linear_channel_input: Mix input features across channels before AM.
            use_linear_channel_hyper: Mix hyper-moment features across channels.
            use_linear_channel_residual: Mix residual features across channels.
            atomic_moment_weight_mode: "independent", "full", or "factorized".
            residual_weight_mode: "independent", "full", or "factorized".
            residual: Whether to add a residual (skip) connection.
            layer_index: Index of this layer (used by subclasses to select first-layer AM class).
            Nz: Z2 sector count. 1 for z2_sym_mode="none", 2 for "parity"/"time_reversal".
        """
        super().__init__()

        self.F = F
        self.L1 = L1
        self.L2 = L2
        self.L3 = L3
        self.num_atom_types = num_atom_types
        self.num_average_neigh = num_average_neigh
        self.radial_output_dim = radial_output_dim
        self.radial_mlp_hidden_layers = radial_mlp_hidden_layers
        self.max_out_L = L3 if max_out_L is None else max_out_L
        self.max_degree = max_degree
        self.residual = residual
        self.atomic_moment_weight_mode = atomic_moment_weight_mode
        self.residual_weight_mode = residual_weight_mode
        self.layer_index = layer_index
        self.tp_path_mode = tp_path_mode
        self.tp_path_polar_only = tp_path_polar_only
        self.level = level
        self.Nz = Nz

        if use_linear_channel_input:
            self.linear_channel_input = SlicedLinearMap(
                F, F, [3**l for l in range(L1 + 1)], bias=True
            )
        else:
            self.register_buffer("linear_channel_input", None)

        if atomic_moment_weight_mode == "full":
            self.linear_channel_atomic = SlicedLinearMap2(
                F,
                F,
                [3**l for l in range(L3 + 1)],
                num_atom_types=num_atom_types,
                bias=True,
            )
        elif atomic_moment_weight_mode == "factorized":
            self.linear_channel_atomic = SlicedLinearMap3(
                F,
                F,
                [3**l for l in range(L3 + 1)],
                num_atom_types=num_atom_types,
                bias=True,
            )
        elif atomic_moment_weight_mode == "independent":
            self.linear_channel_atomic = SlicedLinearMap(
                F, F, [3**l for l in range(L3 + 1)], bias=True
            )
        else:
            raise ValueError(
                f"atomic_moment_weight_mode must be 'independent', 'full', or 'factorized'. "
                f"Got {atomic_moment_weight_mode!r}."
            )

        self.hyper_moment = HyperMoment(
            F=F,
            L=L3,
            max_out_L=self.max_out_L,
            max_degree=max_degree,
            tp_path_mode=tp_path_mode,
            tp_path_polar_only=tp_path_polar_only,
            level=level,
            Nz=Nz,
        )

        if use_linear_channel_hyper:
            self.linear_channel_hyper = SlicedLinearMap(
                F, F, [3**l for l in range(self.max_out_L + 1)], bias=True
            )
        else:
            self.register_buffer("linear_channel_hyper", None)

        if self.residual:
            min_L = min(self.max_out_L, self.L1)
            self.residual_size = (3 ** (min_L + 1) - 1) // 2
            if use_linear_channel_residual:
                if residual_weight_mode == "full":
                    self.linear_channel_residual = SlicedLinearMap2(
                        F,
                        F,
                        [3**l for l in range(min_L + 1)],
                        num_atom_types=num_atom_types,
                        bias=True,
                    )
                elif residual_weight_mode == "factorized":
                    self.linear_channel_residual = SlicedLinearMap3(
                        F,
                        F,
                        [3**l for l in range(min_L + 1)],
                        num_atom_types=num_atom_types,
                        bias=True,
                    )
                elif residual_weight_mode == "independent":
                    self.linear_channel_residual = SlicedLinearMap(
                        F, F, [3**l for l in range(min_L + 1)], bias=True
                    )
                else:
                    raise ValueError(
                        f"residual_weight_mode must be 'independent', 'full', or 'factorized'. "
                        f"Got {residual_weight_mode!r}."
                    )
            else:
                self.register_buffer("linear_channel_residual", None)
        else:
            self.register_buffer("linear_channel_residual", None)

    def _pre_am(
        self,
        atom_feats: Tensor,
        lammps_class: Optional[Any],
        lammps_natoms: Tuple[int, int],
        first_layer: bool,
    ) -> Tensor:
        """LAMMPS exchange + optional input channel mix, run before the atomic moment."""
        am = handle_lammps(
            atom_feats,
            lammps_class=lammps_class,
            lammps_natoms=lammps_natoms,
            first_layer=first_layer,
        )
        if self.linear_channel_input is not None:
            am = self.linear_channel_input(am)
        return am

    def _post_am(
        self,
        am: Tensor,
        atom_feats_orig: Tensor,
        atom_type: Tensor,
        lammps_class: Optional[Any],
        lammps_natoms: Tuple[int, int],
    ) -> Tensor:
        """Channel mix, hyper moment, and residual, run after the atomic moment."""
        n_real = lammps_natoms[0] if lammps_class is not None else None
        am = truncate_ghosts(am, n_real)
        atom_type = truncate_ghosts(atom_type, n_real)

        if self.atomic_moment_weight_mode == "independent":
            am = self.linear_channel_atomic(am)
        else:
            am = self.linear_channel_atomic(am, atom_type)

        hm = self.hyper_moment(am)

        if self.linear_channel_hyper is not None:
            hm = self.linear_channel_hyper(hm)

        if self.residual:
            feats_skip = atom_feats_orig[..., : self.residual_size]
            feats_skip = truncate_ghosts(feats_skip, n_real)
            if self.linear_channel_residual is not None:
                if self.residual_weight_mode == "independent":
                    feats_skip = self.linear_channel_residual(feats_skip)
                else:
                    feats_skip = self.linear_channel_residual(feats_skip, atom_type)
            hm[..., : self.residual_size] += feats_skip

        return hm


class Layer(LayerBase):
    """
    Interaction layer for z2_sym_mode="none" or "parity".

    For z2_sym_mode="none" the feature tensor has Nz=1 (no Z2 sector).
    For z2_sym_mode="parity" the feature tensor has Nz=2 (even/odd parity sectors).
    """

    def __init__(
        self,
        F: int,
        L1: int,
        L2: int,
        L3: int,
        num_atom_types: int,
        num_average_neigh: float,
        radial_output_dim: int,
        radial_mlp_hidden_layers: int | list[int] = 2,
        max_out_L: int = None,
        max_degree: int = 3,
        tp_path_mode: str = "lite",
        tp_path_polar_only: bool = False,
        level: int = None,
        use_linear_channel_input: bool = False,
        use_linear_channel_hyper: bool = False,
        use_linear_channel_residual: bool = True,
        atomic_moment_weight_mode: str = "full",
        residual_weight_mode: str = "full",
        residual: bool = True,
        layer_index: int = None,
        z2_sym_mode: str = "none",
    ):
        Nz = 1 if z2_sym_mode == "none" else 2
        super().__init__(
            F=F,
            L1=L1,
            L2=L2,
            L3=L3,
            num_atom_types=num_atom_types,
            num_average_neigh=num_average_neigh,
            radial_output_dim=radial_output_dim,
            radial_mlp_hidden_layers=radial_mlp_hidden_layers,
            max_out_L=max_out_L,
            max_degree=max_degree,
            tp_path_mode=tp_path_mode,
            tp_path_polar_only=tp_path_polar_only,
            level=level,
            use_linear_channel_input=use_linear_channel_input,
            use_linear_channel_hyper=use_linear_channel_hyper,
            use_linear_channel_residual=use_linear_channel_residual,
            atomic_moment_weight_mode=atomic_moment_weight_mode,
            residual_weight_mode=residual_weight_mode,
            residual=residual,
            layer_index=layer_index,
            Nz=Nz,
        )
        self.z2_sym_mode = z2_sym_mode
        self.atomic_moment = AtomicMoment(
            F=self.F,
            L1=self.L1,
            L2=self.L2,
            L3=self.L3,
            num_atom_types=self.num_atom_types,
            num_average_neigh=self.num_average_neigh,
            radial_output_dim=self.radial_output_dim,
            radial_mlp_hidden_layers=self.radial_mlp_hidden_layers,
            tp_path_mode=self.tp_path_mode,
            tp_path_polar_only=self.tp_path_polar_only,
            level=self.level,
            Nz=self.Nz,
        )

    def forward(
        self,
        edge_vector: Tensor,
        edge_idx: Tensor,
        atom_type: Tensor,
        atom_feats: Tensor,
        radial_basis: Tensor,
        polyadics: Optional[Tensor] = None,
        lammps_natoms: Tuple[int, int] = (0, 0),
        lammps_class: Optional[Any] = None,
        first_layer: bool = False,
    ) -> Tensor:
        """
        Args:
            edge_vector: Edge vectors. Shape (n_edges, 3).
            edge_idx: Center/neighbour atom index pairs. Shape (2, n_edges).
            atom_type: Atom types. Shape (Na,).
            atom_feats: Shape (Na, Nz, F, T1).
            radial_basis: Precomputed radial basis. Shape (n_edges, radial_output_dim).
            polyadics: Precomputed position polyadics. Shape (n_edges, Nz, T2).
            lammps_natoms: (n_local, n_ghost) for LAMMPS MLIAP.
            lammps_class: The LAMMPS MLIAP Python object.
            first_layer: Whether this is the first interaction layer.

        Returns:
            Updated atom feats. Shape (Na, Nz, F, T').
        """
        am = self._pre_am(atom_feats, lammps_class, lammps_natoms, first_layer)
        am = self.atomic_moment(
            edge_vector, edge_idx, atom_type, am, radial_basis, polyadics
        )
        return self._post_am(am, atom_feats, atom_type, lammps_class, lammps_natoms)


class LayerMagnetic(LayerBase):
    """
    Interaction layer for z2_sym_mode="time_reversal".

    Uses :class:`AtomicMomentMagneticFirst` (first layer, layer_index=0) or
    :class:`AtomicMomentMagnetic` (later layers) to implement:

    - First layer: ``[(scalar_j ⊗ Pos_poly) ⊗ Mag_j_poly] ⊗ Mag_i_poly``
    - Later layers: ``[(x_j ⊗ Mag_j_poly) ⊗ Pos_poly] ⊗ Mag_i_poly``

    Feature tensors always have Nz=2 (time-even sector 0, time-odd sector 1).
    """

    def __init__(
        self,
        F: int,
        L1: int,
        L2: int,
        L3: int,
        num_atom_types: int,
        num_average_neigh: float,
        radial_output_dim: int,
        m_radial_output_dim: int,
        radial_mlp_hidden_layers: int | list[int] = 2,
        m_radial_mlp_hidden_layers: int | list[int] = 2,
        max_out_L: int = None,
        max_degree: int = 3,
        tp_path_mode: str = "lite",
        tp_path_polar_only: bool = False,
        level: int = None,
        use_linear_channel_input: bool = False,
        use_linear_channel_hyper: bool = False,
        use_linear_channel_residual: bool = True,
        atomic_moment_weight_mode: str = "full",
        residual_weight_mode: str = "full",
        residual: bool = True,
        layer_index: int = None,
    ):
        """
        Args:
            m_radial_output_dim: Output dimension of the magmom radial basis.
            For all other args, see :class:`LayerBase`.
        """
        super().__init__(
            F=F,
            L1=L1,
            L2=L2,
            L3=L3,
            num_atom_types=num_atom_types,
            num_average_neigh=num_average_neigh,
            radial_output_dim=radial_output_dim,
            radial_mlp_hidden_layers=radial_mlp_hidden_layers,
            max_out_L=max_out_L,
            max_degree=max_degree,
            tp_path_mode=tp_path_mode,
            tp_path_polar_only=tp_path_polar_only,
            level=level,
            use_linear_channel_input=use_linear_channel_input,
            use_linear_channel_hyper=use_linear_channel_hyper,
            use_linear_channel_residual=use_linear_channel_residual,
            atomic_moment_weight_mode=atomic_moment_weight_mode,
            residual_weight_mode=residual_weight_mode,
            residual=residual,
            layer_index=layer_index,
            Nz=2,
        )
        AMClass = (
            AtomicMomentMagneticFirst if self.layer_index == 0 else AtomicMomentMagnetic
        )
        self.atomic_moment = AMClass(
            F=self.F,
            L1=self.L1,
            L2=self.L2,
            L3=self.L3,
            num_atom_types=self.num_atom_types,
            num_average_neigh=self.num_average_neigh,
            radial_output_dim=self.radial_output_dim,
            m_radial_output_dim=m_radial_output_dim,
            radial_mlp_hidden_layers=self.radial_mlp_hidden_layers,
            m_radial_mlp_hidden_layers=m_radial_mlp_hidden_layers,
            tp_path_mode=self.tp_path_mode,
            tp_path_polar_only=self.tp_path_polar_only,
            level=self.level,
        )

    def forward(
        self,
        edge_vector: Tensor,
        edge_idx: Tensor,
        atom_type: Tensor,
        atom_feats: Tensor,
        radial_basis: Tensor,
        polyadics: Optional[Tensor] = None,
        magmom_poly: Optional[Tensor] = None,
        magmom_radial: Optional[Tensor] = None,
        lammps_natoms: Tuple[int, int] = (0, 0),
        lammps_class: Optional[Any] = None,
        first_layer: bool = False,
    ) -> Tensor:
        """
        Args:
            edge_vector: Edge vectors. Shape (n_edges, 3).
            edge_idx: Center/neighbour atom index pairs. Shape (2, n_edges).
            atom_type: Atom types. Shape (Na,).
            atom_feats: Shape (Na, 2, F, T1).
            radial_basis: Precomputed radial basis. Shape (n_edges, radial_output_dim).
            polyadics: Precomputed position polyadics. Shape (n_edges, 1, T2).
            magmom_poly: Even/odd-split magmom polyadics. Shape (Na, 2, T_mag).
            magmom_radial: Magmom radial basis. Shape (Na, m_radial_output_dim).
            lammps_natoms: (n_local, n_ghost) for LAMMPS MLIAP.
            lammps_class: The LAMMPS MLIAP Python object.
            first_layer: Whether this is the first interaction layer.

        Returns:
            Updated atom feats. Shape (Na, 2, F, T').
        """
        am = self._pre_am(atom_feats, lammps_class, lammps_natoms, first_layer)
        am = self.atomic_moment(
            edge_vector,
            edge_idx,
            atom_type,
            am,
            radial_basis,
            polyadics,
            magmom_radial,
            magmom_poly,
        )
        return self._post_am(am, atom_feats, atom_type, lammps_class, lammps_natoms)


class LayerCollinear(LayerBase):
    """
    Interaction layer for z2_sym_mode="collinear".

    Uses :class:`AtomicMomentCollinear` with scalar magnetic moment gating.
    Feature tensors have Nz=1 (no Z2 sectors).
    """

    def __init__(
        self,
        F: int,
        L1: int,
        L2: int,
        L3: int,
        num_atom_types: int,
        num_average_neigh: float,
        radial_output_dim: int,
        m_radial_output_dim: int,
        radial_mlp_hidden_layers: int | list[int] = 2,
        m_radial_mlp_hidden_layers: int | list[int] = 2,
        max_out_L: int = None,
        max_degree: int = 3,
        tp_path_mode: str = "lite",
        tp_path_polar_only: bool = False,
        level: int = None,
        use_linear_channel_input: bool = False,
        use_linear_channel_hyper: bool = False,
        use_linear_channel_residual: bool = True,
        atomic_moment_weight_mode: str = "full",
        residual_weight_mode: str = "full",
        residual: bool = True,
        layer_index: int = None,
    ):
        """
        Args:
            m_radial_output_dim: Output dimension of the magnetic basis (from MagneticCollinearBasis).
            m_radial_mlp_hidden_layers: Hidden-layer sizes for the magnetic MLP.
            For all other args, see :class:`LayerBase`.
        """
        super().__init__(
            F=F,
            L1=L1,
            L2=L2,
            L3=L3,
            num_atom_types=num_atom_types,
            num_average_neigh=num_average_neigh,
            radial_output_dim=radial_output_dim,
            radial_mlp_hidden_layers=radial_mlp_hidden_layers,
            max_out_L=max_out_L,
            max_degree=max_degree,
            tp_path_mode=tp_path_mode,
            tp_path_polar_only=tp_path_polar_only,
            level=level,
            use_linear_channel_input=use_linear_channel_input,
            use_linear_channel_hyper=use_linear_channel_hyper,
            use_linear_channel_residual=use_linear_channel_residual,
            atomic_moment_weight_mode=atomic_moment_weight_mode,
            residual_weight_mode=residual_weight_mode,
            residual=residual,
            layer_index=layer_index,
            Nz=1,
        )
        self.atomic_moment = AtomicMomentCollinear(
            F=self.F,
            L1=self.L1,
            L2=self.L2,
            L3=self.L3,
            num_atom_types=self.num_atom_types,
            num_average_neigh=self.num_average_neigh,
            radial_output_dim=self.radial_output_dim,
            m_radial_output_dim=m_radial_output_dim,
            radial_mlp_hidden_layers=self.radial_mlp_hidden_layers,
            m_radial_mlp_hidden_layers=m_radial_mlp_hidden_layers,
            tp_path_mode=self.tp_path_mode,
            tp_path_polar_only=self.tp_path_polar_only,
            level=self.level,
        )

    def forward(
        self,
        edge_vector: Tensor,
        edge_idx: Tensor,
        atom_type: Tensor,
        atom_feats: Tensor,
        radial_basis: Tensor,
        magnetic_basis: Tensor,
        polyadics: Optional[Tensor] = None,
        lammps_natoms: Tuple[int, int] = (0, 0),
        lammps_class: Optional[Any] = None,
        first_layer: bool = False,
    ) -> Tensor:
        """
        Args:
            edge_vector: Edge vectors. Shape (n_edges, 3).
            edge_idx: Center/neighbour atom index pairs. Shape (2, n_edges).
            atom_type: Atom types. Shape (Na,).
            atom_feats: Shape (Na, 1, F, T1).
            radial_basis: Precomputed radial basis. Shape (n_edges, radial_output_dim).
            magnetic_basis: Precomputed scalar magnetic basis. Shape (Na, m_radial_output_dim).
            polyadics: Precomputed position polyadics. Shape (n_edges, 1, T2).
            lammps_natoms: (n_local, n_ghost) for LAMMPS MLIAP.
            lammps_class: The LAMMPS MLIAP Python object.
            first_layer: Whether this is the first interaction layer.

        Returns:
            Updated atom feats. Shape (Na, 1, F, T').
        """
        am = self._pre_am(atom_feats, lammps_class, lammps_natoms, first_layer)
        am = self.atomic_moment(
            edge_vector,
            edge_idx,
            atom_type,
            am,
            radial_basis,
            magnetic_basis,
            polyadics,
        )
        return self._post_am(am, atom_feats, atom_type, lammps_class, lammps_natoms)
