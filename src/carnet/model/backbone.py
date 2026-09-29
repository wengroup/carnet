"""CarNet backbone module that performs multiple iterations of feature updates."""

from typing import Any, Optional, Tuple

import torch
from torch import Tensor, nn

from carnet.core.unit_vector import Polyadics
from carnet.module.layer import Layer, LayerCollinear, LayerMagnetic
from carnet.module.radial import ChebyshevBasis, RadialBasis
from carnet.module.rank_defaults import resolve_backbone_rank_default


class BackboneBase(nn.Module):
    """
    Base class for CarNet backbone blocks.

    Holds the shared submodules (polyadics, radial basis, atom embedding)
    and helper methods used by :class:`Backbone` and :class:`BackboneMagnetic`.
    Subclasses are responsible for creating ``self.layers``.
    """

    def __init__(
        self,
        F: int,
        feature_max_L: int,
        polyadics_max_L: int,
        num_atom_types: int,
        r_cut: Tensor,
        num_layers: int,
        final_output_max_L: int = None,
        atomic_moment_max_L: int = None,
        hyper_moment_max_L: int = None,
        radial_basis_degree: int = 8,
        radial_basis_type: str = "chebyshev",
    ):
        """
        Args:
            F: Channel dimension.
            feature_max_L: Max rank of hidden features propagated between layers.
            polyadics_max_L: Max rank of the edge polyadics.
            num_atom_types: Number of atom types.
            r_cut: 0-D cutoff tensor for the radial basis.
            num_layers: Number of interaction layers.
            final_output_max_L: Max rank for the output feature tensor in the
                last layer. If None, set to feature_max_L.
            atomic_moment_max_L: Requested max rank of the atomic moment tensor
                product. If None, each layer uses max(feature, polyadics).
            hyper_moment_max_L: Max intermediate rank in the HyperMoment
                recursion. If None, each HyperMoment uses its atomic-moment rank.
            radial_basis_degree: Max degree of the Chebyshev polynomial for the
                radial basis. Total number of polynomials is radial_basis_degree + 1.
            radial_basis_type: Type of radial basis ("chebyshev" or "bessel").
        """
        super().__init__()
        self.F = F
        self.feature_max_L = feature_max_L
        self.polyadics_max_L = polyadics_max_L
        self.num_atom_types = num_atom_types
        self.num_layers = num_layers
        self.final_output_max_L = resolve_backbone_rank_default(
            feature_max_L, final_output_max_L
        )
        self.atomic_moment_max_L = atomic_moment_max_L
        self.hyper_moment_max_L = hyper_moment_max_L

        # Radial basis for interatomic distances
        self.radial_module = RadialBasis(
            radial_basis_degree,
            r_cut,
            envelope=6,
            basis_type=radial_basis_type,
        )

        # Atom-type embedding
        self.atom_embedding = nn.Embedding(num_atom_types, F)

    def _embed_atoms(self, atom_type: Tensor, Nz: int) -> Tensor:
        """
        Embed atom types into a feature tensor of shape (Na, Nz, F, 1).

        For Nz=1: a single even sector.
        For Nz=2: sector 0 holds the embedding, sector 1 is zero-initialised.
        """
        if Nz == 1:
            return self.atom_embedding(atom_type).unsqueeze(-1).unsqueeze(-3)
        else:
            x0 = self.atom_embedding(atom_type).unsqueeze(-1)  # (Na, F, 1)
            return torch.stack([x0, torch.zeros_like(x0)], dim=-3)  # (Na, 2, F, 1)

    def _select_output(self, atom_feats: Tensor, scalar_only: bool) -> Tensor:
        """Slice atom_feats to the desired output ranks."""
        if scalar_only:
            return atom_feats[..., 0:1]
        return atom_feats[..., : (3 ** (self.final_output_max_L + 1) - 1) // 2]


class Backbone(BackboneBase):
    """
    Backbone for z2_sym_mode="none" or "parity".

    Composes multiple :class:`~carnet.module.layer.Layer` modules.

    Args:
        z2_sym_mode: "none" (Nz=1, no Z2 symmetry) or "parity" (Nz=2,
            spatial inversion symmetry with even/odd sectors).
        For all other args, see :class:`BackboneBase`.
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
        # angular
        final_output_max_L: int = None,
        atomic_moment_max_L: int = None,
        hyper_moment_max_L: int = None,
        max_degree: int = 3,
        # radial
        radial_basis_degree: int = 8,
        radial_basis_type: str = "chebyshev",
        radial_mlp_hidden_layers: list[int] | int = 2,
        #
        tp_path_mode: str = "lite",
        tp_path_polar_only: bool = False,
        level: int = None,
        # Z2 symmetry
        z2_sym_mode: str = "none",
        # optional layers
        use_linear_channel_input: bool = False,
        use_linear_channel_hyper: bool = False,
        use_linear_channel_residual: bool = True,
        atomic_moment_weight_mode: str = "species_none",
        residual_weight_mode: str = "species_scale",
        hyper_moment_weight_mode: str = "species_none",
        residual: bool = True,
    ):
        super().__init__(
            F=F,
            feature_max_L=feature_max_L,
            polyadics_max_L=polyadics_max_L,
            num_atom_types=num_atom_types,
            r_cut=r_cut,
            num_layers=num_layers,
            final_output_max_L=final_output_max_L,
            atomic_moment_max_L=atomic_moment_max_L,
            hyper_moment_max_L=hyper_moment_max_L,
            radial_basis_degree=radial_basis_degree,
            radial_basis_type=radial_basis_type,
        )
        self.z2_sym_mode = z2_sym_mode

        self.polyadics_module = Polyadics(polyadics_max_L, normalize="unity")

        # First layer has scalar-only input (feature_max_L=0); last layer targets final_output_max_L.
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            feat_max_L = 0 if i == 0 else feature_max_L
            out_max_L = (
                self.final_output_max_L if i == num_layers - 1 else feature_max_L
            )
            self.layers.append(
                Layer(
                    F=F,
                    feature_max_L=feat_max_L,
                    polyadics_max_L=polyadics_max_L,
                    atomic_moment_max_L=atomic_moment_max_L,
                    num_atom_types=num_atom_types,
                    num_average_neigh=num_average_neigh,
                    radial_output_dim=self.radial_module.output_dim,
                    radial_mlp_hidden_layers=radial_mlp_hidden_layers,
                    out_max_L=out_max_L,
                    hyper_moment_max_L=hyper_moment_max_L,
                    max_degree=max_degree,
                    tp_path_mode=tp_path_mode,
                    tp_path_polar_only=tp_path_polar_only,
                    level=level,
                    residual=residual,
                    use_linear_channel_input=use_linear_channel_input,
                    use_linear_channel_hyper=use_linear_channel_hyper,
                    use_linear_channel_residual=use_linear_channel_residual,
                    atomic_moment_weight_mode=atomic_moment_weight_mode,
                    residual_weight_mode=residual_weight_mode,
                    hyper_moment_weight_mode=hyper_moment_weight_mode,
                    layer_index=i,
                    z2_sym_mode=z2_sym_mode,
                )
            )

    def forward(
        self,
        edge_vector: Tensor,
        edge_idx: Tensor,
        atom_type: Tensor,
        num_atoms: Tensor,
        return_all: bool = False,
        scalar_only: bool = False,
        lammps_natoms: Tuple[int, int] = (0, 0),
        lammps_class: Optional[Any] = None,
    ) -> list[Tensor]:
        """
        Args:
            edge_vector: Edge vectors. Shape (n_edges, 3).
            edge_idx: Edge index tensor. Shape (2, n_edges).
            atom_type: Atom types. Shape (n_atoms,).
            num_atoms: Number of atoms per configuration. Shape (n_configs,).
            return_all: If True, return features from every layer; otherwise only
                the last layer.
            scalar_only: If True, return only scalar (rank-0) features.
            lammps_natoms: (n_local, n_ghost) for LAMMPS MLIAP.
            lammps_class: The LAMMPS MLIAP Python object.

        Returns:
            List of atom-feature tensors. Shape of each: (..., Nz, F, T') where
            Nz=1 for z2_sym_mode="none", Nz=2 for "parity", and
            T' = (3^(final_output_max_L+1) - 1) / 2 (or 1 if scalar_only).
        """
        Nz = 1 if self.z2_sym_mode == "none" else 2
        atom_feats = self._embed_atoms(atom_type, Nz)

        unit_vecs = nn.functional.normalize(edge_vector, p=2.0, dim=-1)
        polyadics = self.polyadics_module(unit_vecs)
        radial_basis = self.radial_module(torch.linalg.vector_norm(edge_vector, dim=-1))

        output = []
        for i, layer in enumerate(self.layers):
            atom_feats = layer(
                edge_vector,
                edge_idx,
                atom_type,
                atom_feats,
                radial_basis,
                polyadics,
                lammps_natoms=lammps_natoms,
                lammps_class=lammps_class,
                first_layer=(i == 0),
            )
            if return_all or i == self.num_layers - 1:
                output.append(self._select_output(atom_feats, scalar_only))

        return output


class BackboneMagnetic(BackboneBase):
    """
    Backbone for z2_sym_mode="time_reversal".

    Composes multiple :class:`~carnet.module.layer.LayerMagnetic` modules.
    Accepts per-atom magnetic moment vectors (``magmom``) and encodes their
    magnitude via a dedicated radial basis and their direction via even/odd-split
    polyadics.  Feature tensors carry Nz=2 sectors (time-even=0, time-odd=1).

    Args:
        m_cut: Cutoff for the magnetic-moment magnitude radial basis. A scalar
            (shared by all species) or a per-species ``(max_Z+1,)`` tensor indexed by
            atomic number.
        m_radial_basis_degree: Polynomial degree for the magmom Chebyshev basis.
        m_radial_mlp_hidden_layers: Hidden-layer sizes for the magmom radial MLPs.
        For all other args, see :class:`BackboneBase`.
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
        m_cut: Tensor,
        # angular
        final_output_max_L: int = None,
        atomic_moment_max_L: int = None,
        hyper_moment_max_L: int = None,
        max_degree: int = 3,
        # radial
        radial_basis_degree: int = 8,
        radial_basis_type: str = "chebyshev",
        radial_mlp_hidden_layers: list[int] | int = 2,
        # magnetic radial
        m_radial_basis_degree: int = 8,
        m_radial_mlp_hidden_layers: list[int] | int = 2,
        magmom_polyadics_mode: str = "separate",
        magmom_scale: Tensor = None,
        #
        tp_path_mode: str = "lite",
        tp_path_polar_only: bool = True,
        level: int = None,
        # optional layers
        use_linear_channel_input: bool = False,
        use_linear_channel_hyper: bool = False,
        use_linear_channel_residual: bool = True,
        atomic_moment_weight_mode: str = "species_none",
        residual_weight_mode: str = "species_scale",
        hyper_moment_weight_mode: str = "species_none",
        residual: bool = True,
    ):
        super().__init__(
            F=F,
            feature_max_L=feature_max_L,
            polyadics_max_L=polyadics_max_L,
            num_atom_types=num_atom_types,
            r_cut=r_cut,
            num_layers=num_layers,
            final_output_max_L=final_output_max_L,
            atomic_moment_max_L=atomic_moment_max_L,
            hyper_moment_max_L=hyper_moment_max_L,
            radial_basis_degree=radial_basis_degree,
            radial_basis_type=radial_basis_type,
        )

        self.magmom_polyadics_mode = magmom_polyadics_mode

        # RMS ||magmom|| used by "by_dataset" (scalar) and "by_species" (per-species) modes.
        if (
            magmom_polyadics_mode in ("by_dataset", "by_species")
            and magmom_scale is None
        ):
            raise ValueError(
                f"magmom_scale must be provided when magmom_polyadics_mode={magmom_polyadics_mode!r}. "
                "Set magmom_polyadics_mode='by_dataset' or 'by_species' in the config and the "
                "training script will compute magmom_scale automatically from the dataset."
            )
        if magmom_scale is not None:
            self.register_buffer("magmom_scale", magmom_scale, persistent=False)
        else:
            self.magmom_scale = None

        # Position polyadics are time-even (no even/odd split)
        self.polyadics_module = Polyadics(polyadics_max_L, normalize="unity")
        # Magmom polyadics have even/odd split
        self.magmom_polyadics_module = Polyadics(polyadics_max_L, normalize="unity")

        # Chebyshev is the only viable basis for the magmom magnitude radial encoder:
        # sinc-based bases (Bessel) have a 0/0 singularity in their gradient at r=0
        # that produces NaN in the mixed derivative d²E/(dm·dw) during training, since
        # ‖m‖=0 is a regular working point for non-magnetic atoms.
        self.magmom_radial_module = ChebyshevBasis(
            degree=m_radial_basis_degree, r_max=m_cut
        )

        # First layer has scalar-only input (feature_max_L=0); last layer targets final_output_max_L.
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            feat_max_L = 0 if i == 0 else feature_max_L
            out_max_L = (
                self.final_output_max_L if i == num_layers - 1 else feature_max_L
            )
            self.layers.append(
                LayerMagnetic(
                    F=F,
                    feature_max_L=feat_max_L,
                    polyadics_max_L=polyadics_max_L,
                    atomic_moment_max_L=atomic_moment_max_L,
                    num_atom_types=num_atom_types,
                    num_average_neigh=num_average_neigh,
                    radial_output_dim=self.radial_module.output_dim,
                    m_radial_output_dim=self.magmom_radial_module.output_dim,
                    radial_mlp_hidden_layers=radial_mlp_hidden_layers,
                    m_radial_mlp_hidden_layers=m_radial_mlp_hidden_layers,
                    out_max_L=out_max_L,
                    hyper_moment_max_L=hyper_moment_max_L,
                    max_degree=max_degree,
                    tp_path_mode=tp_path_mode,
                    tp_path_polar_only=tp_path_polar_only,
                    level=level,
                    residual=residual,
                    use_linear_channel_input=use_linear_channel_input,
                    use_linear_channel_hyper=use_linear_channel_hyper,
                    use_linear_channel_residual=use_linear_channel_residual,
                    atomic_moment_weight_mode=atomic_moment_weight_mode,
                    residual_weight_mode=residual_weight_mode,
                    hyper_moment_weight_mode=hyper_moment_weight_mode,
                    layer_index=i,
                )
            )

    def forward(
        self,
        edge_vector: Tensor,
        edge_idx: Tensor,
        atom_type: Tensor,
        num_atoms: Tensor,
        magmom: Tensor,
        atomic_number: Tensor,
        return_all: bool = False,
        scalar_only: bool = False,
        lammps_natoms: Tuple[int, int] = (0, 0),
        lammps_class: Optional[Any] = None,
    ) -> list[Tensor]:
        """
        Args:
            edge_vector: Edge vectors. Shape (n_edges, 3).
            edge_idx: Edge index tensor. Shape (2, n_edges).
            atom_type: Atom types. Shape (n_atoms,).
            num_atoms: Number of atoms per configuration. Shape (n_configs,).
            magmom: Per-atom magnetic moment vectors. Shape (n_atoms, 3). Required.
            atomic_number: Atomic number of each atom. Shape (n_atoms,). Used to
                select per-species magmom cutoffs and scales when configured.
            return_all: If True, return features from every layer; otherwise only
                the last layer.
            scalar_only: If True, return only scalar (rank-0) features.
            lammps_natoms: (n_local, n_ghost) for LAMMPS MLIAP.
            lammps_class: The LAMMPS MLIAP Python object.

        Returns:
            List of atom-feature tensors. Shape of each: (..., 2, F, T') where
            T' = (3^(final_output_max_L+1) - 1) / 2 (or 1 if scalar_only).
        """
        # Nz=2: sector 0 = time-even embedding, sector 1 = 0
        atom_feats = self._embed_atoms(atom_type, Nz=2)

        # Position polyadics (all time-even; no even/odd split needed for TR)
        unit_vecs = nn.functional.normalize(edge_vector, p=2.0, dim=-1)
        polyadics = self.polyadics_module(unit_vecs)

        # Shared position radial basis
        radial_basis = self.radial_module(torch.linalg.vector_norm(edge_vector, dim=-1))

        if self.magmom_polyadics_mode == "separate":
            # Normalize each magmom to a unit vector independently.
            # Cleanly separates direction (polyadics) from magnitude (radial basis),
            # mirroring the position-vector treatment.
            # Gradient is I/||m|| at m=0, so training with near-zero moments may see
            # large magnetic forces. Typically not good.
            magmom_poly = self.magmom_polyadics_module(
                nn.functional.normalize(magmom, p=2, dim=-1)
            )
        elif self.magmom_polyadics_mode == "by_dataset":
            # Divide by a single global RMS scalar computed across the entire training set.
            # Gradient is I/magmom_scale everywhere — constant, no singularity at m=0.
            magmom_poly = self.magmom_polyadics_module(magmom / self.magmom_scale)
        elif self.magmom_polyadics_mode == "by_species":
            # Divide by per-species RMS; non-magnetic species are floored (see train_ip.py).
            # Gradient is I/magmom_scale[species] — constant per species, no singularity.
            magmom_poly = self.magmom_polyadics_module(
                magmom / self.magmom_scale[atomic_number].unsqueeze(-1)
            )
        else:
            raise ValueError(
                f"magmom_polyadics_mode must be 'separate', 'by_dataset', or 'by_species', "
                f"got {self.magmom_polyadics_mode!r}"
            )

        magmom_radial = self.magmom_radial_module(
            torch.linalg.vector_norm(magmom, dim=-1), idx=atomic_number
        )

        output = []
        for i, layer in enumerate(self.layers):
            atom_feats = layer(
                edge_vector,
                edge_idx,
                atom_type,
                atom_feats,
                radial_basis,
                polyadics,
                magmom_poly,
                magmom_radial,
                lammps_natoms=lammps_natoms,
                lammps_class=lammps_class,
                first_layer=(i == 0),
            )
            if return_all or i == self.num_layers - 1:
                output.append(self._select_output(atom_feats, scalar_only))

        return output


class BackboneCollinear(BackboneBase):
    """
    Backbone for z2_sym_mode="collinear".

    Accepts per-atom signed scalar magnetic moments (``magmom``), the collinear
    counterpart of :class:`BackboneMagnetic`. The moment is encoded by a time-even
    Chebyshev basis of ``(m / m_cut)^2`` and by the time-odd carrier ``m / m0``; both
    are passed to each
    :class:`~carnet.module.layer.LayerCollinear`. Feature tensors carry Nz=2 sectors
    (time-even=0, time-odd=1), so energies read from sector 0 are exactly invariant
    under reversal of all moments.

    Args:
        m_cut: Magnitude cutoff of the moment for the magnetic basis. A 0-D tensor or
            a per-species ``(max_Z+1,)`` tensor indexed by atomic number.
        magmom_scale: Scale ``m0`` of the time-odd carrier ``m / m0``. A 0-D tensor or
            a per-species ``(max_Z+1,)`` tensor indexed by atomic number, typically the
            dataset RMS moment. If None, ``m0 = 1``.
        m_radial_basis_degree: Polynomial degree for the magnetic basis.
        m_radial_mlp_hidden_layers: Hidden-layer sizes for the magnetic MLPs in
            each layer's AtomicMomentCollinear.
        magnetic_basis_weight_mode: Species conditioning of the magnetic basis.
            ``"species_none"``: the same basis for all species. ``"species_scale"``:
            each basis function is multiplied by a learnable per-species weight,
            initialized to one.
        For all other args, see :class:`BackboneBase`.

    Raises:
        ValueError: If ``magnetic_basis_weight_mode`` is not supported.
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
        m_cut: Tensor,
        magmom_scale: Tensor | None = None,
        m_radial_basis_degree: int = 2,
        m_radial_mlp_hidden_layers: list[int] | int = 2,
        magnetic_basis_weight_mode: str = "species_none",
        # angular
        final_output_max_L: int = None,
        atomic_moment_max_L: int = None,
        hyper_moment_max_L: int = None,
        max_degree: int = 3,
        # radial
        radial_basis_degree: int = 8,
        radial_basis_type: str = "chebyshev",
        radial_mlp_hidden_layers: list[int] | int = 2,
        #
        tp_path_mode: str = "lite",
        tp_path_polar_only: bool = True,
        level: int = None,
        # optional layers
        use_linear_channel_input: bool = False,
        use_linear_channel_hyper: bool = False,
        use_linear_channel_residual: bool = True,
        atomic_moment_weight_mode: str = "species_none",
        residual_weight_mode: str = "species_scale",
        hyper_moment_weight_mode: str = "species_none",
        residual: bool = True,
    ):
        super().__init__(
            F=F,
            feature_max_L=feature_max_L,
            polyadics_max_L=polyadics_max_L,
            num_atom_types=num_atom_types,
            r_cut=r_cut,
            num_layers=num_layers,
            final_output_max_L=final_output_max_L,
            atomic_moment_max_L=atomic_moment_max_L,
            hyper_moment_max_L=hyper_moment_max_L,
            radial_basis_degree=radial_basis_degree,
            radial_basis_type=radial_basis_type,
        )

        self.polyadics_module = Polyadics(polyadics_max_L, normalize="unity")

        # Time-even magnetic basis: expanding m^2 over [0, m_cut^2] is the same as
        # expanding (m / m_cut)^2 over [0, 1]. The vector model expands |m| / m_cut.
        self.magmom_radial_module = ChebyshevBasis(
            degree=m_radial_basis_degree, r_max=m_cut**2
        )
        if magnetic_basis_weight_mode == "species_scale":
            self.magmom_radial_species_scale = nn.Parameter(
                torch.ones(num_atom_types, m_radial_basis_degree + 1)
            )
        elif magnetic_basis_weight_mode == "species_none":
            self.register_parameter("magmom_radial_species_scale", None)
        else:
            raise ValueError(
                "`magnetic_basis_weight_mode` must be 'species_none' or "
                f"'species_scale'; got {magnetic_basis_weight_mode!r}."
            )

        magmom_scale = torch.as_tensor(1.0 if magmom_scale is None else magmom_scale)
        self.register_buffer("magmom_scale", magmom_scale, persistent=False)

        self.layers = nn.ModuleList()
        for i in range(num_layers):
            feat_max_L = 0 if i == 0 else feature_max_L
            out_max_L = (
                self.final_output_max_L if i == num_layers - 1 else feature_max_L
            )
            self.layers.append(
                LayerCollinear(
                    F=F,
                    feature_max_L=feat_max_L,
                    polyadics_max_L=polyadics_max_L,
                    atomic_moment_max_L=atomic_moment_max_L,
                    num_atom_types=num_atom_types,
                    num_average_neigh=num_average_neigh,
                    radial_output_dim=self.radial_module.output_dim,
                    m_radial_output_dim=self.magmom_radial_module.output_dim,
                    radial_mlp_hidden_layers=radial_mlp_hidden_layers,
                    m_radial_mlp_hidden_layers=m_radial_mlp_hidden_layers,
                    out_max_L=out_max_L,
                    hyper_moment_max_L=hyper_moment_max_L,
                    max_degree=max_degree,
                    tp_path_mode=tp_path_mode,
                    tp_path_polar_only=tp_path_polar_only,
                    level=level,
                    residual=residual,
                    use_linear_channel_input=use_linear_channel_input,
                    use_linear_channel_hyper=use_linear_channel_hyper,
                    use_linear_channel_residual=use_linear_channel_residual,
                    atomic_moment_weight_mode=atomic_moment_weight_mode,
                    residual_weight_mode=residual_weight_mode,
                    hyper_moment_weight_mode=hyper_moment_weight_mode,
                    layer_index=i,
                )
            )

    def forward(
        self,
        edge_vector: Tensor,
        edge_idx: Tensor,
        atom_type: Tensor,
        num_atoms: Tensor,
        magmom: Tensor,
        atomic_number: Tensor,
        return_all: bool = False,
        scalar_only: bool = False,
        lammps_natoms: Tuple[int, int] = (0, 0),
        lammps_class: Optional[Any] = None,
    ) -> list[Tensor]:
        """
        Args:
            edge_vector: Edge vectors. Shape (n_edges, 3).
            edge_idx: Edge index tensor. Shape (2, n_edges).
            atom_type: Atom types. Shape (n_atoms,).
            num_atoms: Number of atoms per configuration. Shape (n_configs,).
            magmom: Per-atom signed scalar magnetic moments. Shape (n_atoms,).
            atomic_number: Atomic number of each atom. Shape (n_atoms,). Selects
                per-species magmom cutoffs and scales when configured.
            return_all: If True, return features from every layer; otherwise only
                the last layer.
            scalar_only: If True, return only scalar (rank-0) features.
            lammps_natoms: (n_local, n_ghost) for LAMMPS MLIAP.
            lammps_class: The LAMMPS MLIAP Python object.

        Returns:
            List of atom-feature tensors. Shape of each: (Na, 2, F, T') where
            T' = (3^(final_output_max_L+1) - 1) / 2 (or 1 if scalar_only).
        """
        # Nz=2: sector 0 = time-even embedding, sector 1 = 0
        atom_feats = self._embed_atoms(atom_type, Nz=2)

        unit_vecs = nn.functional.normalize(edge_vector, p=2.0, dim=-1)
        polyadics = self.polyadics_module(unit_vecs)
        radial_basis = self.radial_module(torch.linalg.vector_norm(edge_vector, dim=-1))

        # Time-even basis of m^2 and time-odd carrier m / m0
        magmom_radial = self.magmom_radial_module(magmom**2, idx=atomic_number)
        if self.magmom_radial_species_scale is not None:
            magmom_radial = magmom_radial * self.magmom_radial_species_scale[atom_type]
        magmom_scaled = self._scale_magmom(magmom, atomic_number)

        output = []
        for i, layer in enumerate(self.layers):
            atom_feats = layer(
                edge_vector,
                edge_idx,
                atom_type,
                atom_feats,
                radial_basis,
                magmom_radial,
                magmom_scaled,
                polyadics,
                lammps_natoms=lammps_natoms,
                lammps_class=lammps_class,
                first_layer=(i == 0),
            )
            if return_all or i == self.num_layers - 1:
                output.append(self._select_output(atom_feats, scalar_only))

        return output

    def _scale_magmom(self, magmom: Tensor, atomic_number: Tensor | None) -> Tensor:
        """Return the time-odd carrier ``m / m0``.

        Raises:
            ValueError: If ``magmom_scale`` is per-species and ``atomic_number`` is
                None.
        """
        if self.magmom_scale.ndim == 0:
            return magmom / self.magmom_scale
        if atomic_number is None:
            raise ValueError(
                "BackboneCollinear has a per-species `magmom_scale`; pass "
                "`atomic_number` to forward()."
            )

        return magmom / self.magmom_scale[atomic_number]
