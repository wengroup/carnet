"""Atomic moment module."""

from typing import Optional

import torch
from torch import Tensor, nn

from carnet.legacy.core.unit_vector import Polyadics
from carnet.module.mlp import MLP
from carnet.module.scatter import scatter
from carnet.utils import smooth_normalize

from .product import (
    TensorProductWeighted1,
    TensorProductWeighted2,
    TensorProductWeighted3,
)


class AtomicMoment(nn.Module):
    """
    Atomic Moments.

    For each coupling path (l1, l2, l3) in the tensor product of atomic features
    and polyadics of unit vectors, an independent radial weight is used to scale
    the result. For efficiency, all path weights are produced by a single batched MLP.

    Args:
        F: Channel dimension.
        L1: Max rank for the atomic features.
        L2: Max rank for the polyadics from the unit vectors.
        L3: Max rank for the output tensor product. If int, output ranks 0..L3;
            if list, exactly those ranks; if None, ranks 0..max(L1, L2).
        num_atom_types: Number of atom types.
        num_average_neigh: Average number of neighbours (used for normalisation).
        radial_output_dim: Output dimension of the precomputed radial basis.
        radial_mlp_hidden_layers: Hidden layer sizes for the radial MLP. If int,
            that many hidden layers of size F are used.
        tp_path_mode: Path-selection strategy for the tensor product.
        tp_path_polar_only: Restrict coupling paths to polar-only.
        level: Maximum level when tp_path_mode="level".
        Nz: Z2 sector count. 1 for z2_sym_mode="none", 2 for parity/time_reversal.
    """

    def __init__(
        self,
        F: int,
        L1: int,
        L2: int,
        L3: int | list[int] | None,
        num_atom_types: int,
        num_average_neigh: float,
        radial_output_dim: int,
        radial_mlp_hidden_layers: list[int] | int = 2,
        tp_path_mode: str = "lite",
        tp_path_polar_only: bool = False,
        level: int = None,
        Nz: int = 1,
    ):
        super().__init__()
        self.F = F
        self.L1 = L1
        self.L2 = L2
        self.num_atom_types = num_atom_types
        self.num_average_neigh = num_average_neigh
        self.tp_path_mode = tp_path_mode
        self.level = level

        self.polyadics_module = Polyadics(L2, normalize="unity")

        # Tensor product: Nz=1 → Weighted1 (none mode), Nz=2 → Weighted2 (parity mode).
        # In both, y is the dense polyadic (..., T) — TP handles any Z2 routing internally.
        TPWeighted = TensorProductWeighted1 if Nz == 1 else TensorProductWeighted2
        self.tp = TPWeighted(
            F,
            L1,
            L2,
            L3,
            normalize="unity",
            path_mode=tp_path_mode,
            path_polar_only=tp_path_polar_only,
            level=level,
        )

        # MLP on radial part.
        # Although each path (l1, l2, l3) has its own independent weights, we
        # combine them into a single MLP for efficiency.
        if isinstance(radial_mlp_hidden_layers, int):
            radial_mlp_hidden_layers = [F] * radial_mlp_hidden_layers
        self.all_paths = [str(p) for paths in self.tp.paths.values() for p in paths]
        self.radial_mlp = MLP(
            in_features=radial_output_dim,
            out_features=F * len(self.all_paths),
            hidden_features=radial_mlp_hidden_layers,
            out_activation=False,
            bias=False,
        )

        self.register_buffer(
            "inv_sqrt_num_average_neigh",
            torch.as_tensor(1.0 / num_average_neigh**0.5),
            persistent=False,
        )

    def forward(
        self,
        edge_vector: Tensor,
        edge_idx: Tensor,
        atom_type: Tensor,
        atom_feats: Tensor,
        radial_basis: Tensor,
        polyadics: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
            edge_vector: Edge vectors. Shape (n_edges, 3).
            edge_idx: Indices of center and neighbor atoms, that form the edges.
                Shape (2, n_edges). The first row is the center atom indices, and the
                second row is the neighbor atom indices.
            atom_type: Atom types. Shape (Na,), where Na is the number of atoms.
            atom_feats: shape (Na, Nz, F, T1), where Na is the number of atoms, Nz is
                the Z2 symmetry sector dim (1 for mode="none"), F is the number
                of features, and T1 = (3**(L1+1)-1)//2 is the tensor dim.
            radial_basis: Precomputed shared radial basis. Shape (n_edges, radial_output_dim).
            polyadics: Optional precomputed polyadics of unit vectors.
                Shape (n_edges, T2). If None, they are computed in this module.

        Returns:
            Updated atom feats. Shape (Na, Nz, F, T3), where T3 is the number of tensor
            components determined by L3.
        """
        assert atom_feats.shape[-1] == (3 ** (self.L1 + 1) - 1) // 2, (
            "Invalid atom feats shape."
        )

        # Indices of center atoms (i) and neighbor atoms (j); (n_edges,)
        i_idx = edge_idx[0]
        j_idx = edge_idx[1]

        # Polyadics of unit vectors: (n_edges, Nz, T2)
        if polyadics is None:
            polyadics = self.polyadics_module(
                nn.functional.normalize(edge_vector, p=2.0, dim=-1)
            )

        # Radial params for all paths; (n_edges, F * n_paths)
        R_all = self.radial_mlp(radial_basis)

        # Reshape to (n_edges, n_paths, F) to match TensorProduct interface.
        R_all = R_all.view(-1, len(self.all_paths), self.F)

        # Tensor product of the features of center atoms and neighbor atoms.
        # atom_feats[j_idx]: (n_edges, Nz, F, T1)
        # polyadics:         (n_edges, T2)        — dense, no Nz axis
        # R_all:             (n_edges, n_paths, F)
        # product:           (n_edges, Nz, F, T3)
        product = self.tp(atom_feats[j_idx], polyadics, R_all)

        # aggregate atoms j (src) to atom i (dst); (n_atoms, Nz, F, T3)
        M = (
            scatter(product, i_idx, reduce="sum", dim=0, dim_size=atom_feats.shape[0])
            * self.inv_sqrt_num_average_neigh
        )

        return M


class AtomicMomentMagneticFirst(nn.Module):
    """Atomic moment for the first layer (L1=0) of time_reversal mode.

    The first layer has no pre-existing features to multiply against magmom,
    so the order is::

        [(scalar_j ⊗ Pos_poly) ⊗ Mag_j_poly] ⊗ Mag_i_poly

    The position product runs per-edge using only the time-even sector (sector 0)
    of the scalar features (Nz=1), and the per-edge magmom product uses
    TensorProductWeighted3 to avoid wasted zero-sector computation.

    Args:
        F: Channel dimension.
        L1: Must be 0 (first layer); asserted in __init__.
        L2: Max rank for position and magmom polyadics.
        L3: Max rank for output.
        num_atom_types: Number of atom types (unused; kept for API consistency).
        num_average_neigh: Average number of neighbours (for normalisation).
        radial_output_dim: Output dimension of the position radial basis.
        m_radial_output_dim: Output dimension of the magmom radial basis.
        radial_mlp_hidden_layers: Hidden-layer sizes for radial MLPs.
        tp_path_mode: Path-selection strategy for tensor products.
        tp_path_polar_only: Restrict paths to polar-only coupling.
        level: Max level when tp_path_mode="level".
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
        radial_mlp_hidden_layers: list[int] | int = 2,
        m_radial_mlp_hidden_layers: list[int] | int = 2,
        tp_path_mode: str = "lite",
        tp_path_polar_only: bool = False,
        level: int = None,
    ):
        assert L1 == 0, (
            f"AtomicMomentMagneticFirst is only for the first layer (L1=0), got L1={L1}"
        )
        super().__init__()
        self.F = F
        L_mag = L2

        # Position polyadics are time-even (no even/odd split)
        self.polyadics_module = Polyadics(L2, normalize="unity")
        # Magmom polyadics have even/odd split
        self.magmom_polyadics_module = Polyadics(L2, normalize="unity")

        if isinstance(radial_mlp_hidden_layers, int):
            _hidden = [F] * radial_mlp_hidden_layers
        else:
            _hidden = radial_mlp_hidden_layers

        # tp_pos: scalar (L1=0, Nz=1) x time-even polyadics → (n_edges, 1, F, T_pos_out)
        self.tp_pos = TensorProductWeighted1(
            F,
            0,
            L2,
            L3,
            normalize="unity",
            path_mode=tp_path_mode,
            path_polar_only=tp_path_polar_only,
            level=level,
        )
        self._n_paths_pos = sum(len(v) for v in self.tp_pos.paths.values())
        self.pos_radial_mlp = MLP(
            in_features=radial_output_dim,
            out_features=F * self._n_paths_pos,
            hidden_features=_hidden,
            out_activation=False,
            bias=False,
        )

        # tp_mag_edge: applied per-edge after position product, before scatter.
        # Uses _TPMagmomEdge (TensorProductWeighted3) since the position TP output
        # has Nz=1 (time-even only); this avoids zero-sector computation and halves
        # einsum cost compared to TensorProductWeighted2.
        L_pos_out = max(self.tp_pos.L3) if self.tp_pos.L3 else 0
        self.tp_mag_edge = _TPMagmomEdge(
            F=F,
            L_in=L_pos_out,
            L_mag=L_mag,
            L_out=L3,
            radial_output_dim=m_radial_output_dim,
            radial_mlp_hidden_layers=m_radial_mlp_hidden_layers,
            tp_path_mode=tp_path_mode,
            tp_path_polar_only=tp_path_polar_only,
            level=level,
        )

        # tp_mag_post: applied per-atom after scatter (always).
        self.tp_mag_post = _TPMagmom(
            F=F,
            L_in=L3,
            L_mag=L_mag,
            L_out=L3,
            radial_output_dim=m_radial_output_dim,
            radial_mlp_hidden_layers=m_radial_mlp_hidden_layers,
            tp_path_mode=tp_path_mode,
            tp_path_polar_only=tp_path_polar_only,
            level=level,
        )

        self.register_buffer(
            "inv_sqrt_num_average_neigh",
            torch.as_tensor(1.0 / num_average_neigh**0.5),
            persistent=False,
        )

    def forward(
        self,
        edge_vector: Tensor,
        edge_idx: Tensor,
        atom_type: Tensor,
        atom_feats: Tensor,
        radial_basis: Tensor,
        polyadics: Optional[Tensor] = None,
        magmom_radial: Optional[Tensor] = None,
        magmom_poly: Optional[Tensor] = None,
        magmom: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
            edge_vector: Edge vectors. Shape (n_edges, 3).
            edge_idx: Center/neighbour index pairs. Shape (2, n_edges).
            atom_type: Atom types. Shape (Na,). Unused; kept for API consistency.
            atom_feats: Shape (Na, 2, F, T1), where T1 = (3^(L1+1)-1)//2.
            radial_basis: Precomputed position radial basis. Shape (n_edges, radial_output_dim).
            polyadics: Position polyadics. Shape (n_edges, T2), or None.
            magmom_radial: Radial basis from magmom magnitude. Shape (Na, m_radial_output_dim).
            magmom_poly: Magmom polyadics. Shape (Na, T_mag), or None.
            magmom: Raw 3D magmom vectors. Shape (Na, 3). Required if magmom_poly is None.

        Returns:
            Updated atom feats. Shape (Na, 2, F, T3).
        """
        i_idx = edge_idx[0]
        j_idx = edge_idx[1]

        if magmom_poly is None:
            magmom_poly = self.magmom_polyadics_module(smooth_normalize(magmom, dim=-1))
        if polyadics is None:
            polyadics = self.polyadics_module(
                nn.functional.normalize(edge_vector, p=2.0, dim=-1)
            )
        R_pos = self.pos_radial_mlp(radial_basis).view(-1, self._n_paths_pos, self.F)

        # [(scalar_j ⊗ Pos_poly) ⊗ Mag_j_poly] ⊗ Mag_i_poly

        # Step 1: position product per-edge using only the time-even sector.
        # atom_feats has Nz=2 but tp_pos expects Nz=1; extract sector 0.
        x_pos = atom_feats[:, 0:1, :, :]  # (Na, 1, F, T1)
        edge_feats = self.tp_pos(
            x_pos[j_idx], polyadics, R_pos
        )  # (n_edges, 1, F, T_pos_out)

        # Step 2: per-edge magmom product; edge_feats (Nz=1) × magmom_poly (dense)
        # → Nz=2. _TPMagmomEdge handles per-path l2-parity routing internally.
        # edge_feats_2: (n_edges, 2, F, T3)
        edge_feats_2 = self.tp_mag_edge(edge_feats, magmom_poly, magmom_radial, j_idx)

        # Step 3: scatter
        M = (
            scatter(
                edge_feats_2, i_idx, reduce="sum", dim=0, dim_size=atom_feats.shape[0]
            )
            * self.inv_sqrt_num_average_neigh
        )

        # Step 4: per-atom magmom post-product.
        return self.tp_mag_post(M, magmom_poly, magmom_radial)


class AtomicMomentMagnetic(nn.Module):
    """Atomic moment for later layers (L1>0) of time_reversal mode.

    The magmom pre-product enriches atom features with magnetic information
    before positional aggregation::

        [(x_j ⊗ Mag_j_poly) ⊗ Pos_poly] ⊗ Mag_i_poly

    Args:
        F: Channel dimension.
        L1: Max rank of input features (must be > 0).
        L2: Max rank for position and magmom polyadics.
        L3: Max rank for output.
        num_atom_types: Number of atom types (unused; kept for API consistency).
        num_average_neigh: Average number of neighbours (for normalisation).
        radial_output_dim: Output dimension of the position radial basis.
        m_radial_output_dim: Output dimension of the magmom radial basis.
        radial_mlp_hidden_layers: Hidden-layer sizes for radial MLPs.
        tp_path_mode: Path-selection strategy for tensor products.
        tp_path_polar_only: Restrict paths to polar-only coupling.
        level: Max level when tp_path_mode="level".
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
        radial_mlp_hidden_layers: list[int] | int = 2,
        m_radial_mlp_hidden_layers: list[int] | int = 2,
        tp_path_mode: str = "lite",
        tp_path_polar_only: bool = False,
        level: int = None,
    ):
        super().__init__()
        self.F = F
        L_mag = L2

        # Position polyadics are time-even (no even/odd split)
        self.polyadics_module = Polyadics(L2, normalize="unity")
        # Magmom polyadics have even/odd split
        self.magmom_polyadics_module = Polyadics(L2, normalize="unity")

        if isinstance(radial_mlp_hidden_layers, int):
            _hidden = [F] * radial_mlp_hidden_layers
        else:
            _hidden = radial_mlp_hidden_layers

        # tp_pos: after magmom_pre (rank L3, Nz=2) x time-even polyadics.
        # Position polyadics are time-even (Nz_y=1); Weighted1 handles any Nz of x.
        self.tp_pos = TensorProductWeighted1(
            F,
            L3,
            L2,
            L3,
            normalize="unity",
            path_mode=tp_path_mode,
            path_polar_only=tp_path_polar_only,
            level=level,
        )
        self._n_paths_pos = sum(len(v) for v in self.tp_pos.paths.values())
        self.pos_radial_mlp = MLP(
            in_features=radial_output_dim,
            out_features=F * self._n_paths_pos,
            hidden_features=_hidden,
            out_activation=False,
            bias=False,
        )

        # tp_mag_pre: applied per-atom before position product.
        self.tp_mag_pre = _TPMagmom(
            F=F,
            L_in=L1,
            L_mag=L_mag,
            L_out=L3,
            radial_output_dim=m_radial_output_dim,
            radial_mlp_hidden_layers=m_radial_mlp_hidden_layers,
            tp_path_mode=tp_path_mode,
            tp_path_polar_only=tp_path_polar_only,
            level=level,
        )

        # tp_mag_post: applied per-atom after scatter (always).
        self.tp_mag_post = _TPMagmom(
            F=F,
            L_in=L3,
            L_mag=L_mag,
            L_out=L3,
            radial_output_dim=m_radial_output_dim,
            radial_mlp_hidden_layers=m_radial_mlp_hidden_layers,
            tp_path_mode=tp_path_mode,
            tp_path_polar_only=tp_path_polar_only,
            level=level,
        )

        self.register_buffer(
            "inv_sqrt_num_average_neigh",
            torch.as_tensor(1.0 / num_average_neigh**0.5),
            persistent=False,
        )

    def forward(
        self,
        edge_vector: Tensor,
        edge_idx: Tensor,
        atom_type: Tensor,
        atom_feats: Tensor,
        radial_basis: Tensor,
        polyadics: Optional[Tensor] = None,
        magmom_radial: Optional[Tensor] = None,
        magmom_poly: Optional[Tensor] = None,
        magmom: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
            edge_vector: Edge vectors. Shape (n_edges, 3).
            edge_idx: Center/neighbour index pairs. Shape (2, n_edges).
            atom_type: Atom types. Shape (Na,). Unused; kept for API consistency.
            atom_feats: Shape (Na, 2, F, T1), where T1 = (3^(L1+1)-1)//2.
            radial_basis: Precomputed position radial basis. Shape (n_edges, radial_output_dim).
            polyadics: Position polyadics. Shape (n_edges, T2), or None.
            magmom_radial: Radial basis from magmom magnitude. Shape (Na, m_radial_output_dim).
            magmom_poly: Magmom polyadics. Shape (Na, T_mag), or None.
            magmom: Raw 3D magmom vectors. Shape (Na, 3). Required if magmom_poly is None.

        Returns:
            Updated atom feats. Shape (Na, 2, F, T3).
        """
        i_idx = edge_idx[0]
        j_idx = edge_idx[1]

        if magmom_poly is None:
            magmom_poly = self.magmom_polyadics_module(smooth_normalize(magmom, dim=-1))
        if polyadics is None:
            polyadics = self.polyadics_module(
                nn.functional.normalize(edge_vector, p=2.0, dim=-1)
            )
        R_pos = self.pos_radial_mlp(radial_basis).view(-1, self._n_paths_pos, self.F)

        # [(x_j ⊗ Mag_j_poly) ⊗ Pos_poly] ⊗ Mag_i_poly

        # Step 1: per-atom magmom pre-product.
        am_pre = self.tp_mag_pre(atom_feats, magmom_poly, magmom_radial)
        # am_pre: (Na, 2, F, T3)

        # Step 2: position product per-edge + scatter.
        product = self.tp_pos(am_pre[j_idx], polyadics, R_pos)
        # product: (n_edges, 2, F, T3)
        M = (
            scatter(product, i_idx, reduce="sum", dim=0, dim_size=atom_feats.shape[0])
            * self.inv_sqrt_num_average_neigh
        )

        # Step 3: per-atom magmom post-product.
        return self.tp_mag_post(M, magmom_poly, magmom_radial)


class AtomicMomentCollinear(nn.Module):
    """Atomic moment for collinear magnetic mode (z2_sym_mode="collinear").

    The collinear counterpart of :class:`AtomicMomentMagnetic`, with the magnetic
    natural tensors replaced by two rank-0 carriers: ``1`` (time-even) and the scaled
    signed moment ``m / m0`` (time-odd). Features carry Nz=2 time-reversal sectors
    (sector 0 even, sector 1 odd). As with ``tp_mag_pre`` / ``tp_mag_post`` in
    :class:`AtomicMomentMagnetic`, the moment enters before the position tensor
    product (neighbour, ``mag_pre``) and after aggregation (central atom,
    ``mag_post``)::

        [(x_j ⊗ Mag_j) ⊗ Pos_poly] ⊗ Mag_i

    With rank-0 carriers each magnetic product reduces to a channel-wise
    multiplication: the even factor keeps the sector and the odd factor swaps it. The
    time-reversal sector is therefore routed explicitly rather than inferred from the
    rank, and no tensor product between the moment and the position polyadics occurs.
    The energy read out from sector 0 is exactly invariant under reversal of all
    moments.

    Args:
        F: Channel dimension.
        L1: Max rank for the atomic features.
        L2: Max rank for the polyadics from the unit vectors.
        L3: Max rank for the output tensor product.
        num_atom_types: Number of atom types.
        num_average_neigh: Average number of neighbours (for normalisation).
        radial_output_dim: Output dimension of the precomputed radial basis.
        m_radial_output_dim: Output dimension of the precomputed magnetic basis.
        radial_mlp_hidden_layers: Hidden layer sizes for the radial MLP.
        m_radial_mlp_hidden_layers: Hidden layer sizes for the magnetic MLPs of
            ``mag_pre`` and ``mag_post``.
        tp_path_mode: Path-selection strategy for the tensor product.
        tp_path_polar_only: Restrict coupling paths to polar-only.
        level: Maximum level when tp_path_mode="level".
    """

    def __init__(
        self,
        F: int,
        L1: int,
        L2: int,
        L3: int | list[int] | None,
        num_atom_types: int,
        num_average_neigh: float,
        radial_output_dim: int,
        m_radial_output_dim: int,
        radial_mlp_hidden_layers: list[int] | int = 2,
        m_radial_mlp_hidden_layers: list[int] | int = 2,
        tp_path_mode: str = "lite",
        tp_path_polar_only: bool = False,
        level: int = None,
    ):
        super().__init__()
        self.F = F
        self.L1 = L1
        self.L2 = L2
        self.num_atom_types = num_atom_types
        self.num_average_neigh = num_average_neigh
        self.tp_path_mode = tp_path_mode
        self.level = level

        # Position polyadics are time-even; the TP keeps each sector of x separate.
        self.polyadics_module = Polyadics(L2, normalize="unity")

        self.tp_pos = TensorProductWeighted1(
            F,
            L1,
            L2,
            L3,
            normalize="unity",
            path_mode=tp_path_mode,
            path_polar_only=tp_path_polar_only,
            level=level,
        )

        if isinstance(radial_mlp_hidden_layers, int):
            radial_mlp_hidden_layers = [F] * radial_mlp_hidden_layers
        self._n_paths_pos = sum(len(v) for v in self.tp_pos.paths.values())
        self.pos_radial_mlp = MLP(
            in_features=radial_output_dim,
            out_features=F * self._n_paths_pos,
            hidden_features=radial_mlp_hidden_layers,
            out_activation=False,
            bias=False,
        )

        # Separate neighbour (pre) and central (post) magnetic products, as in
        # AtomicMomentMagnetic.
        self.mag_pre = _MagmomProductCollinear(
            F=F,
            ranks=list(range(L1 + 1)),
            radial_output_dim=m_radial_output_dim,
            radial_mlp_hidden_layers=m_radial_mlp_hidden_layers,
        )
        self.mag_post = _MagmomProductCollinear(
            F=F,
            ranks=list(self.tp_pos.L3),
            radial_output_dim=m_radial_output_dim,
            radial_mlp_hidden_layers=m_radial_mlp_hidden_layers,
        )

        self.register_buffer(
            "inv_sqrt_num_average_neigh",
            torch.as_tensor(1.0 / num_average_neigh**0.5),
            persistent=False,
        )

    def forward(
        self,
        edge_vector: Tensor,
        edge_idx: Tensor,
        atom_type: Tensor,
        atom_feats: Tensor,
        radial_basis: Tensor,
        magmom_radial: Tensor,
        magmom_scaled: Tensor,
        polyadics: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
            edge_vector: Edge vectors. Shape (n_edges, 3).
            edge_idx: Indices of center and neighbor atoms. Shape (2, n_edges).
            atom_type: Atom types. Shape (Na,).
            atom_feats: Shape (Na, 2, F, T1).
            radial_basis: Precomputed radial basis. Shape (n_edges, radial_output_dim).
            magmom_radial: Precomputed time-even magnetic basis.
                Shape (Na, m_radial_output_dim).
            magmom_scaled: Scaled signed moment ``m / m0``, the time-odd carrier.
                Shape (Na,).
            polyadics: Optional precomputed polyadics. Shape (n_edges, T2).

        Returns:
            Updated atom feats. Shape (Na, 2, F, T3).
        """
        assert atom_feats.shape[-1] == (3 ** (self.L1 + 1) - 1) // 2, (
            "Invalid atom feats shape."
        )

        i_idx = edge_idx[0]
        j_idx = edge_idx[1]

        if polyadics is None:
            polyadics = self.polyadics_module(
                nn.functional.normalize(edge_vector, p=2.0, dim=-1)
            )

        # Neighbour magnetic product, evaluated per atom and gathered to the edges;
        # (Na, 2, F, T1)
        am_pre = self.mag_pre(atom_feats, magmom_radial, magmom_scaled)

        # Radial params; (n_edges, n_paths, F)
        R_pos = self.pos_radial_mlp(radial_basis).view(-1, self._n_paths_pos, self.F)

        # (n_edges, 2, F, T3)
        product = self.tp_pos(am_pre[j_idx], polyadics, R_pos)

        # Aggregate; (Na, 2, F, T3)
        msg = (
            scatter(product, i_idx, reduce="sum", dim=0, dim_size=atom_feats.shape[0])
            * self.inv_sqrt_num_average_neigh
        )

        return self.mag_post(msg, magmom_radial, magmom_scaled)


class _MagmomProductCollinear(nn.Module):
    """Per-atom product of Nz=2 features with the rank-0 collinear magnetic carriers.

    The collinear counterpart of :class:`_TPMagmom`. For a feature ``x`` of rank ``l`` and sector ``s``, the output is::

        out[s] = K[s, +] * S[+, l] * x[s] + K[1-s, -] * S[-, l] * (m/m0) * x[1-s]

    ``S`` is a magnetic MLP of the time-even basis, one output per carrier, rank, and
    channel; ``K`` is a learnable constant per input sector, carrier, rank, and
    channel. Together they play the role of the radial weight times path kernel of
    :class:`~carnet.legacy.product.TensorProductWeighted2` in the vector model.

    Args:
        F: Channel dimension.
        ranks: Ranks present in the feature tensor, in storage order.
        radial_output_dim: Size of the precomputed magnetic basis.
        radial_mlp_hidden_layers: Hidden layers of the magnetic MLP. If int, that many
            hidden layers of size F are used.
    """

    def __init__(
        self,
        F: int,
        ranks: list[int],
        radial_output_dim: int,
        radial_mlp_hidden_layers: list[int] | int = 2,
    ):
        super().__init__()
        self.F = F
        self.num_ranks = len(ranks)

        if isinstance(radial_mlp_hidden_layers, int):
            radial_mlp_hidden_layers = [F] * radial_mlp_hidden_layers
        self.radial_mlp = MLP(
            in_features=radial_output_dim,
            out_features=2 * self.num_ranks * F,
            hidden_features=radial_mlp_hidden_layers,
            out_activation=False,
        )

        # kernel[input sector, carrier, rank, channel]; each output collects two
        # terms (even and odd carrier), hence the 1/sqrt(2) init bound.
        self.kernel = nn.Parameter(torch.empty(2, 2, self.num_ranks, F))
        k = 1 / 2**0.5
        nn.init.uniform_(self.kernel, -k, k)

        # Rank slot of each packed tensor component, e.g. [0, 1, 1, 1, 2, ...].
        rank_index = torch.cat(
            [torch.full((3**l,), i, dtype=torch.long) for i, l in enumerate(ranks)]
        )
        self.register_buffer("rank_index", rank_index, persistent=False)

    def forward(self, x: Tensor, magmom_radial: Tensor, magmom_scaled: Tensor):
        """
        Args:
            x: Feature tensor. Shape (N, 2, F, T).
            magmom_radial: Time-even magnetic basis. Shape (N, radial_output_dim).
            magmom_scaled: Scaled signed moment ``m / m0``. Shape (N,).

        Returns:
            Gated feature tensor. Shape (N, 2, F, T).
        """
        # (N, carrier, rank, F)
        S = self.radial_mlp(magmom_radial).view(-1, 2, self.num_ranks, self.F)

        # Attach the carriers: 1 for the even factor, m/m0 for the odd factor.
        carrier = torch.stack([torch.ones_like(magmom_scaled), magmom_scaled], dim=-1)
        phi = S * carrier[:, :, None, None]

        # (N, input sector, carrier, rank, F) -> (N, input sector, carrier, F, T)
        W = self.kernel * phi[:, None]
        W = W.transpose(-1, -2)[..., self.rank_index]

        # The even carrier keeps the sector; the odd carrier swaps it.
        same = W[:, :, 0] * x
        cross = W[:, :, 1] * x

        return same + cross.flip(1)


class _TPMagmom(nn.Module):
    """Per-atom tensor product of features with magmom-direction polyadics,
    weighted by a radial basis from the magmom magnitude.

    No aggregation/scatter — purely local per-atom operation.

    Args:
        F: Channel dimension.
        L_in: Max rank of input features.
        L_mag: Max rank of magmom polyadics.
        L_out: Max rank of output features.
        radial_output_dim: Size of the precomputed magmom radial basis vector.
        radial_mlp_hidden_layers: Hidden layers of the radial MLP. If int, that
            many hidden layers of size F are used.
        tp_path_mode: Path selection mode for TensorProduct.
        level: Level for tp_path_mode="level".
    """

    def __init__(
        self,
        F: int,
        L_in: int,
        L_mag: int,
        L_out: int,
        radial_output_dim: int,
        radial_mlp_hidden_layers: list[int] | int = 2,
        tp_path_mode: str = "lite",
        tp_path_polar_only: bool = False,
        level: int = None,
    ):
        super().__init__()
        self.F = F

        # x is the Nz=2 atom feature; y is the dense magmom polyadic (the l2 input).
        # Weighted2 routes the Nz=2 time-reversal sector per path via S_dep based on
        # each path's l2-parity.
        #
        # SPATIAL PARITY NOTE (easy to get lost here -- but this is CORRECT, and there is
        # NO polar/axial mixing): Weighted2 builds its paths with get_paths(l2_even=False),
        # i.e. the magmom polyadic is labeled POLAR under spatial inversion (p2 = (-1)^l2),
        # even though a magnetic moment is physically AXIAL (p2 = +1 at every rank). This
        # is deliberate and correct, not an oversight:
        #   * NO polar/axial mixing. With polar_only, the kept paths satisfy
        #     l1 + l2 + l3 = even, which preserves the invariant  p = (-1)^(l+s)  for every
        #     feature (s = time-reversal sector). So each (rank l, sector s) slot carries a
        #     single, well-defined parity: s=0 -> polar, s=1 -> axial. Polar and axial
        #     contributions never land in the same slot -- the time-reversal sector keeps
        #     them apart. (Equivalently, the model welds T-even<=>polar, T-odd<=>axial onto
        #     one Z2; the off-diagonal sectors are unreachable.)
        #   * Correct energy. It lives at (l=0, s=0) -> a true polar scalar, hence exactly
        #     inversion- AND time-symmetric. Equivalently, for the even-moment terms the
        #     energy is built from, time reversal absorbs the polar-vs-axial sign
        #     (improper-invariance-with-m-polar + time reversal => the physical axial law).
        #   * Keeping l2_even=False retains the linear exchange term m_i·m_j. Setting
        #     l2_even=True together with polar_only would forbid axial rank-1 features and
        #     drop m_i·m_j (leaving only |m| and (m_i·m_j)^2) -- worse for fitting.
        # See the get_paths `l2_even` docstring for the parity bookkeeping.
        self.tp = TensorProductWeighted2(
            F,
            L_in,
            L_mag,
            L_out,
            normalize="unity",
            path_mode=tp_path_mode,
            path_polar_only=tp_path_polar_only,
            l2_even=False,  # magmom polyadic labeled polar on purpose -- see note above
            level=level,
        )

        n_paths = sum(len(v) for v in self.tp.paths.values())
        if isinstance(radial_mlp_hidden_layers, int):
            radial_mlp_hidden_layers = [F] * radial_mlp_hidden_layers
        self.radial_mlp = MLP(
            in_features=radial_output_dim,
            out_features=F * n_paths,
            hidden_features=radial_mlp_hidden_layers,
            out_activation=False,
        )
        self.n_paths = n_paths

    def forward(
        self,
        feats: Tensor,
        magmom_poly: Tensor,
        magmom_radial: Tensor,
    ) -> Tensor:
        """
        Args:
            feats: Feature tensor. Shape (N, 2, F, T_in).
            magmom_poly: Even/odd-split polyadics of the magmom direction.
                Shape (N, 2, T_mag).
            magmom_radial: Radial basis from magmom magnitude. Shape (N, radial_output_dim).

        Returns:
            Shape (N, 2, F, T_out).
        """
        R = self.radial_mlp(magmom_radial).view(-1, self.n_paths, self.F)
        return self.tp(feats, magmom_poly, R)


class _TPMagmomEdge(nn.Module):
    """Per-edge magmom TP for the first magnetic layer (AtomicMomentMagneticFirst).

    Like _TPMagmom but uses TensorProductWeighted3, which expects x with Nz=1
    (time-even sector only). This avoids zero-sector computation and halves
    einsum cost compared to TensorProductWeighted2. Accepts j_idx to index
    neighbour magmom tensors internally.

    Args:
        F: Channel dimension.
        L_in: Max rank of input features (x, Nz=1).
        L_mag: Max rank of magmom polyadics (y, Nz=2).
        L_out: Max rank of output features.
        radial_output_dim: Size of the precomputed magmom radial basis.
        radial_mlp_hidden_layers: Hidden layers of the radial MLP.
        tp_path_mode: Path selection mode.
        tp_path_polar_only: Restrict paths to polar-only coupling.
        level: Level for tp_path_mode="level".
    """

    def __init__(
        self,
        F: int,
        L_in: int,
        L_mag: int,
        L_out: int,
        radial_output_dim: int,
        radial_mlp_hidden_layers: list[int] | int = 2,
        tp_path_mode: str = "lite",
        tp_path_polar_only: bool = False,
        level: int = None,
    ):
        super().__init__()
        self.F = F
        # y is the magmom polyadic (l2 input). Weighted3 uses get_paths(l2_even=False),
        # treating it as POLAR under spatial inversion though a magnetic moment is
        # physically AXIAL -- intentional; see the spatial-parity note in _TPMagmom and
        # the get_paths `l2_even` docstring.
        self.tp = TensorProductWeighted3(
            F,
            L_in,
            L_mag,
            L_out,
            normalize="unity",
            path_mode=tp_path_mode,
            path_polar_only=tp_path_polar_only,
            l2_even=False,  # magmom polyadic labeled polar on purpose -- see note above
            level=level,
        )
        n_paths = sum(len(v) for v in self.tp.paths.values())
        if isinstance(radial_mlp_hidden_layers, int):
            radial_mlp_hidden_layers = [F] * radial_mlp_hidden_layers
        self.radial_mlp = MLP(
            in_features=radial_output_dim,
            out_features=F * n_paths,
            hidden_features=radial_mlp_hidden_layers,
            out_activation=False,
        )
        self.n_paths = n_paths

    def forward(
        self,
        feats: Tensor,
        magmom_poly: Tensor,
        magmom_radial: Tensor,
        j_idx: Tensor,
    ) -> Tensor:
        """
        Args:
            feats: Shape (N, 1, F, T_in). Only the even sector (Nz=1).
            magmom_poly: Shape (Na, 2, T_mag). Indexed by j_idx internally.
            magmom_radial: Shape (Na, radial_output_dim). Indexed by j_idx internally.
            j_idx: Neighbour indices. Shape (N,).

        Returns:
            Shape (N, 2, F, T_out).
        """
        R = self.radial_mlp(magmom_radial).view(-1, self.n_paths, self.F)
        return self.tp(feats, magmom_poly[j_idx], R[j_idx])
