"""Full-storage interatomic potentials for numerical comparisons."""

from typing import Any, Optional, Tuple

import torch
from torch import Tensor, nn

from carnet.data.species import SpeciesMap
from carnet.legacy.backbone import Backbone, BackboneCollinear, BackboneMagnetic
from carnet.model._cutoff import as_cutoff_tensor
from carnet.model.prediction_head import PredictionHeadsMixin
from carnet.model.readout import StructureScalar, StructureScalarMagnetic
from carnet.model.zbl import ZBLEnergy


class InteratomicPotential(PredictionHeadsMixin, nn.Module):
    """
    Interatomic potential for z2_sym_mode="none" or "parity".

    For z2_sym_mode="none" (default) there is no Z2 symmetry.
    For z2_sym_mode="parity" the model is equivariant under spatial inversion:
    even-parity (polar) components live in sector 0 and odd-parity (axial)
    components in sector 1 of the Nz=2 feature tensor.

    For time-reversal symmetry with magnetic moments use
    :class:`InteratomicPotentialMagnetic`.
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
        # angular
        atomic_moment_max_L: int | None = None,
        hyper_moment_max_L: int | None = None,
        max_degree: int = 3,
        # radial
        radial_basis_degree: int = 8,
        radial_basis_type: str = "chebyshev",
        radial_mlp_hidden_layers: list[int] | int = 2,
        #
        tp_path_mode: str = "full",
        tp_path_polar_only: bool = False,
        level: int = None,
        # optional layers
        use_linear_channel_input: bool = False,
        use_linear_channel_hyper: bool = False,
        use_linear_channel_residual: bool = True,
        atomic_moment_weight_mode: str = "species_none",
        residual_weight_mode: str = "species_scale",
        hyper_moment_weight_mode: str = "species_none",
        residual: bool = True,
        # output
        output_mlp_hidden_layers: list[int] | int = 2,
        atomic_energy_shift: dict[int, float | list[float]] | Tensor | None = None,
        atomic_energy_scale: Tensor = None,
        element_bias: bool = True,
        # zbl
        use_zbl: bool = False,
        zbl_trainable: bool = True,
        # z2 symmetry: "none" or "parity"
        z2_sym_mode: str = "none",
        # optional multi-dataset output heads
        num_prediction_heads: int = 1,
    ):
        """
        Args:
            z2_sym_mode: "none" for no symmetry, "parity" for spatial inversion
                (even/odd split of polar and axial components).
            output_mlp_hidden_layers: Units in each hidden layer of the output MLP.
                If a list, each entry gives one hidden layer's size. If an int,
                that many hidden layers of size F are used.
            For all other args, see :class:`~carnet.legacy.backbone.Backbone`.
        """
        super().__init__()
        self.mode = "no_parity" if z2_sym_mode == "none" else z2_sym_mode
        self.species_map = SpeciesMap(atomic_numbers)
        num_atom_types = len(atomic_numbers)
        atomic_energy_scale = self.species_map.compact_table(atomic_energy_scale)
        atomic_energy_shift = self.species_map.compact_table(atomic_energy_shift)
        r_cut = as_cutoff_tensor(r_cut, "r_cut")

        self.backbone = Backbone(
            F=F,
            feature_max_L=feature_max_L,
            polyadics_max_L=polyadics_max_L,
            num_atom_types=num_atom_types,
            r_cut=r_cut,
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
            tp_path_polar_only=tp_path_polar_only,
            level=level,
            z2_sym_mode=z2_sym_mode,
            use_linear_channel_input=use_linear_channel_input,
            use_linear_channel_hyper=use_linear_channel_hyper,
            use_linear_channel_residual=use_linear_channel_residual,
            atomic_moment_weight_mode=atomic_moment_weight_mode,
            residual_weight_mode=residual_weight_mode,
            hyper_moment_weight_mode=hyper_moment_weight_mode,
            residual=residual,
        )

        self.readout = StructureScalar(
            num_layers=num_layers,
            in_features=F,
            hidden_features=output_mlp_hidden_layers,
            num_atom_types=num_atom_types,
            atomic_shift=atomic_energy_shift,
            atomic_scale=atomic_energy_scale,
            element_bias=element_bias,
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
        lammps_natoms: Tuple[int, int] = (0, 0),
        lammps_class: Optional[Any] = None,
        prediction_head: Tensor | int | None = None,
    ) -> tuple[Tensor, Tensor]:
        """
        Args:
            edge_vector: Edge vector tensor. Shape (n_edges, 3).
            edge_idx: Edge index tensor. Shape (2, n_edges).
            atom_type: Atom type of each atom. Shape (n_atoms,).
            num_atoms: Number of atoms per configuration. Shape (n_configs,).
            batch: Configuration index of each atom. Shape (n_atoms,).
                If None, inferred from num_atoms.
            lammps_natoms: (n_local, n_ghost) for LAMMPS MLIAP.
            lammps_class: The LAMMPS MLIAP Python object.
            prediction_head: Prediction-head index per configuration. ``None`` selects
                head 0 for every configuration.

        Returns:
            energy: Total energy per configuration. Shape (n_configs,).
            e_atom: Atomic energy of each atom. Shape (n_atoms,).
        """
        all_scalar_feats = self.backbone(
            edge_vector,
            edge_idx,
            atom_type,
            num_atoms,
            return_all=True,
            scalar_only=True,
            lammps_natoms=lammps_natoms,
            lammps_class=lammps_class,
        )

        # Truncate to local atoms if in LAMMPS mode.
        # If in LAMMPS mode, `all_scalar_feats` is already truncated in the backbone,
        # but other arguments like `atom_type` are not. So we perform the truncation
        # here to ensure the correct size in the readout.
        all_atom_types = atom_type
        atom_type, num_atoms, batch, _ = _lammps_postprocess(
            lammps_class, lammps_natoms, atom_type, num_atoms, batch
        )

        energy, e_atom = self._apply_prediction_head(
            all_scalar_feats,
            atom_type,
            num_atoms,
            batch,
            prediction_head,
        )

        if self.zbl is not None:
            zbl_conf, zbl_atom = self.zbl.get_energy(
                edge_vector,
                edge_idx,
                self.species_map.to_atomic_number(all_atom_types),
                lammps_natoms,
                lammps_class,
                batch,
                num_atoms,
            )
            energy = energy + zbl_conf
            e_atom = e_atom + zbl_atom

        return energy, e_atom


class InteratomicPotentialMagnetic(PredictionHeadsMixin, nn.Module):
    """
    Interatomic potential with time-reversal symmetry (z2_sym_mode="time_reversal").

    Accepts per-atom magnetic moment vectors (``magmom``).  The magnetic moment
    magnitude is encoded via a separate radial basis with cutoff ``m_cut``, and
    its direction enters tensor products as even/odd-split polyadics.  Feature
    tensors carry Nz=2 sectors: sector 0 for time-even and sector 1 for time-odd
    components.

    Use :class:`~carnet.training.pl_ip.PotentialLightningModule`
    for training.
    """

    def __init__(
        self,
        F: int,
        feature_max_L: int,
        polyadics_max_L: int,
        atomic_numbers: list[int],
        r_cut: float,  # distance cutoff
        num_layers: int,
        num_average_neigh: float,
        m_cut: Tensor,  # magnetic cutoff: 0-D or per-species (max_Z+1,) tensor (by Z)
        # angular
        atomic_moment_max_L: int | None = None,
        hyper_moment_max_L: int | None = None,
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
        tp_path_mode: str = "full",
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
        # output
        output_mlp_hidden_layers: list[int] | int = 2,
        atomic_energy_shift: dict[int, float | list[float]] | Tensor | None = None,
        atomic_energy_scale: Tensor = None,
        atomic_energy_shift_basis_degree: int = 0,
        element_bias: bool = True,
        # zbl
        use_zbl: bool = False,
        zbl_trainable: bool = True,
        # optional multi-dataset output heads
        num_prediction_heads: int = 1,
    ):
        """
        Args:
            m_cut: Cutoff for the magnetic-moment magnitude radial basis. A 0-D tensor
                (shared by all species) or a per-species ``(max_Z+1,)`` tensor indexed
                by atomic number. The training script resolves the config
                (float / dict / ``auto_global`` / ``auto_per_species``) into this tensor.
            m_radial_basis_degree: Polynomial degree for the magmom Chebyshev basis.
            m_radial_mlp_hidden_layers: Hidden-layer sizes for the magmom radial MLPs.
            atomic_energy_shift: Mapping from atomic number to fitted coefficients, or a tensor of shape
                ``(max_Z+1, atomic_energy_shift_basis_degree+1)`` for a Chebyshev
                expansion E_{0,z}(|m|) = Σ_n W[z,n] T_n(|m|/m_cut) via
                :class:`~carnet.model.readout.OneBodyMagneticEnergy`.
                If ``None``, no shift is applied.
            atomic_energy_shift_basis_degree: Chebyshev degree for the one-body energy
                expansion. Must match ``atomic_energy_shift.shape[1] - 1`` when
                ``atomic_energy_shift`` is provided.
            For all other args, see :class:`InteratomicPotential`.
        """
        super().__init__()
        self.mode = "noncollinear"
        self.species_map = SpeciesMap(atomic_numbers)
        num_atom_types = len(atomic_numbers)
        atomic_energy_scale = self.species_map.compact_table(atomic_energy_scale)
        atomic_energy_shift = self.species_map.compact_table(atomic_energy_shift)
        r_cut = as_cutoff_tensor(r_cut, "r_cut")
        m_cut = as_cutoff_tensor(m_cut, "m_cut")

        m_cut = self.species_map.compact_table(m_cut)
        magmom_scale = self.species_map.compact_table(magmom_scale)
        self.backbone = BackboneMagnetic(
            F=F,
            feature_max_L=feature_max_L,
            polyadics_max_L=polyadics_max_L,
            num_atom_types=num_atom_types,
            r_cut=r_cut,
            num_layers=num_layers,
            num_average_neigh=num_average_neigh,
            m_cut=m_cut,
            final_output_max_L=0,
            atomic_moment_max_L=atomic_moment_max_L,
            hyper_moment_max_L=hyper_moment_max_L,
            max_degree=max_degree,
            radial_basis_degree=radial_basis_degree,
            radial_basis_type=radial_basis_type,
            radial_mlp_hidden_layers=radial_mlp_hidden_layers,
            m_radial_basis_degree=m_radial_basis_degree,
            m_radial_mlp_hidden_layers=m_radial_mlp_hidden_layers,
            magmom_polyadics_mode=magmom_polyadics_mode,
            magmom_scale=magmom_scale,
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
        )

        self.readout = StructureScalarMagnetic(
            num_layers=num_layers,
            in_features=F,
            hidden_features=output_mlp_hidden_layers,
            num_atom_types=num_atom_types,
            atomic_shift=atomic_energy_shift,
            atomic_scale=atomic_energy_scale,
            element_bias=element_bias,
            m_cut=m_cut,
            m_one_body_degree=atomic_energy_shift_basis_degree,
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
        magmom: Tensor,
        batch: Tensor = None,
        lammps_natoms: Tuple[int, int] = (0, 0),
        lammps_class: Optional[Any] = None,
        prediction_head: Tensor | int | None = None,
    ) -> tuple[Tensor, Tensor]:
        """
        Args:
            edge_vector: Edge vector tensor. Shape (n_edges, 3).
            edge_idx: Edge index tensor. Shape (2, n_edges).
            atom_type: Atom type of each atom. Shape (n_atoms,).
            num_atoms: Number of atoms per configuration. Shape (n_configs,).
            magmom: Per-atom magnetic moment vectors. Shape (n_atoms, 3). Required.
            batch: Configuration index of each atom. Shape (n_atoms,).
            lammps_natoms: (n_local, n_ghost) for LAMMPS MLIAP.
            lammps_class: The LAMMPS MLIAP Python object.
            prediction_head: Prediction-head index per configuration. ``None`` selects
                head 0 for every configuration.

        Returns:
            energy: Total energy per configuration. Shape (n_configs,).
            e_atom: Atomic energy of each atom. Shape (n_atoms,).
        """
        all_scalar_feats = self.backbone(
            edge_vector,
            edge_idx,
            atom_type,
            num_atoms,
            magmom,
            return_all=True,
            scalar_only=True,
            lammps_natoms=lammps_natoms,
            lammps_class=lammps_class,
        )

        # Truncate to local atoms if in LAMMPS mode.
        # If in LAMMPS mode, `all_scalar_feats` is already truncated in the backbone,
        # but other arguments like `atom_type` are not. So we perform the truncation
        # here to ensure the correct size in the readout.
        all_atom_types = atom_type
        atom_type, num_atoms, batch, magmom = _lammps_postprocess(
            lammps_class,
            lammps_natoms,
            atom_type,
            num_atoms,
            batch,
            magmom=magmom,
        )

        energy, e_atom = self._apply_prediction_head(
            all_scalar_feats,
            atom_type,
            num_atoms,
            batch,
            prediction_head,
            magmom_magnitude=magmom.norm(dim=-1),
        )

        if self.zbl is not None:
            zbl_conf, zbl_atom = self.zbl.get_energy(
                edge_vector,
                edge_idx,
                self.species_map.to_atomic_number(all_atom_types),
                lammps_natoms,
                lammps_class,
                batch,
                num_atoms,
            )
            energy = energy + zbl_conf
            e_atom = e_atom + zbl_atom

        return energy, e_atom


class InteratomicPotentialCollinear(PredictionHeadsMixin, nn.Module):
    """
    Interatomic potential for collinear magnetic systems (z2_sym_mode="collinear").

    Accepts per-atom signed scalar magnetic moments (``magmom``), the component of each
    moment along a common axis. The energy is exactly invariant under reversal of all
    moments, ``E(r, -m) = E(r, m)``, and smooth at ``m = 0``; see
    :class:`~carnet.legacy.backbone.BackboneCollinear`.

    For non-collinear (general 3D) magnetic moments use
    :class:`InteratomicPotentialMagnetic` instead.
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
        # angular
        atomic_moment_max_L: int | None = None,
        hyper_moment_max_L: int | None = None,
        max_degree: int = 3,
        # radial
        radial_basis_type: str = "chebyshev",
        radial_basis_degree: int = 8,
        radial_mlp_hidden_layers: list[int] | int = 2,
        # magnetic: 0-D or per-species (max_Z+1,) tensors (indexed by atomic number)
        m_cut: Tensor | None = None,
        magmom_scale: Tensor | None = None,
        m_radial_basis_degree: int = 2,
        m_radial_mlp_hidden_layers: list[int] | int = 2,
        magnetic_basis_weight_mode: str = "species_none",
        #
        tp_path_mode: str = "full",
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
        # output
        output_mlp_hidden_layers: list[int] | int = 2,
        atomic_energy_shift: dict[int, float | list[float]] | Tensor | None = None,
        atomic_energy_scale: Tensor = None,
        atomic_energy_shift_basis_degree: int = 0,
        element_bias: bool = True,
        # zbl
        use_zbl: bool = False,
        zbl_trainable: bool = True,
        # optional multi-dataset output heads
        num_prediction_heads: int = 1,
    ):
        """
        Args:
            m_cut: Magnitude cutoff of the moment, used by the magnetic basis and the
                one-body energy. A 0-D tensor or a per-species ``(max_Z+1,)`` tensor
                indexed by atomic number. Defaults to ``4``.
            magmom_scale: Scale ``m0`` of the time-odd carrier ``m / m0``. A 0-D tensor
                or a per-species ``(max_Z+1,)`` tensor indexed by atomic number. If
                None, ``m0 = 1``.
            m_radial_basis_degree: Polynomial degree for the magnetic basis.
            m_radial_mlp_hidden_layers: Hidden-layer sizes for the magnetic MLPs.
            magnetic_basis_weight_mode: Species conditioning of the magnetic basis,
                ``"species_none"`` or ``"species_scale"``.
            atomic_energy_shift: Mapping from atomic number to fitted coefficients, or a tensor of shape
                ``(max_Z+1, atomic_energy_shift_basis_degree+1)`` for a Chebyshev
                expansion E_{0,z}(m) = Σ_n W[z,n] T_n((m/m_cut)^2) via
                :class:`~carnet.model.readout.OneBodyMagneticEnergy`. If ``None``, no
                shift is applied.
            atomic_energy_shift_basis_degree: Chebyshev degree for the one-body energy
                expansion. Must match ``atomic_energy_shift.shape[1] - 1`` when
                ``atomic_energy_shift`` is provided.
            For all other args, see :class:`InteratomicPotential`.
        """
        super().__init__()
        self.mode = "collinear"
        self.species_map = SpeciesMap(atomic_numbers)
        num_atom_types = len(atomic_numbers)
        atomic_energy_scale = self.species_map.compact_table(atomic_energy_scale)
        atomic_energy_shift = self.species_map.compact_table(atomic_energy_shift)
        r_cut = as_cutoff_tensor(r_cut, "r_cut")
        m_cut = as_cutoff_tensor(4.0 if m_cut is None else m_cut, "m_cut")

        m_cut = self.species_map.compact_table(m_cut)
        magmom_scale = self.species_map.compact_table(magmom_scale)
        self.backbone = BackboneCollinear(
            F=F,
            feature_max_L=feature_max_L,
            polyadics_max_L=polyadics_max_L,
            num_atom_types=num_atom_types,
            r_cut=r_cut,
            num_layers=num_layers,
            num_average_neigh=num_average_neigh,
            m_cut=m_cut,
            magmom_scale=magmom_scale,
            m_radial_basis_degree=m_radial_basis_degree,
            m_radial_mlp_hidden_layers=m_radial_mlp_hidden_layers,
            magnetic_basis_weight_mode=magnetic_basis_weight_mode,
            final_output_max_L=0,
            atomic_moment_max_L=atomic_moment_max_L,
            hyper_moment_max_L=hyper_moment_max_L,
            max_degree=max_degree,
            radial_basis_degree=radial_basis_degree,
            radial_basis_type=radial_basis_type,
            radial_mlp_hidden_layers=radial_mlp_hidden_layers,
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
        )

        self.readout = StructureScalarMagnetic(
            num_layers=num_layers,
            in_features=F,
            hidden_features=output_mlp_hidden_layers,
            num_atom_types=num_atom_types,
            atomic_shift=atomic_energy_shift,
            atomic_scale=atomic_energy_scale,
            element_bias=element_bias,
            m_cut=m_cut,
            m_one_body_degree=atomic_energy_shift_basis_degree,
            m_one_body_squared=True,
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
        magmom: Tensor,
        batch: Tensor = None,
        lammps_natoms: Tuple[int, int] = (0, 0),
        lammps_class: Optional[Any] = None,
        prediction_head: Tensor | int | None = None,
    ) -> tuple[Tensor, Tensor]:
        """
        Args:
            edge_vector: Edge vector tensor. Shape (n_edges, 3).
            edge_idx: Edge index tensor. Shape (2, n_edges).
            atom_type: Atom type of each atom. Shape (n_atoms,).
            num_atoms: Number of atoms per configuration. Shape (n_configs,).
            magmom: Signed scalar magnetic moment per atom. Shape (n_atoms,).
            batch: Configuration index of each atom. Shape (n_atoms,).
            lammps_natoms: (n_local, n_ghost) for LAMMPS MLIAP.
            lammps_class: The LAMMPS MLIAP Python object.
            prediction_head: Prediction-head index per configuration. ``None`` selects
                head 0 for every configuration.

        Returns:
            energy: Total energy per configuration. Shape (n_configs,).
            e_atom: Atomic energy of each atom. Shape (n_atoms,).
        """
        all_scalar_feats = self.backbone(
            edge_vector,
            edge_idx,
            atom_type,
            num_atoms,
            magmom,
            return_all=True,
            scalar_only=True,
            lammps_natoms=lammps_natoms,
            lammps_class=lammps_class,
        )

        all_atom_types = atom_type
        atom_type, num_atoms, batch, magmom = _lammps_postprocess(
            lammps_class,
            lammps_natoms,
            atom_type,
            num_atoms,
            batch,
            magmom=magmom,
        )

        energy, e_atom = self._apply_prediction_head(
            all_scalar_feats,
            atom_type,
            num_atoms,
            batch,
            prediction_head,
            magmom_magnitude=magmom,
        )

        if self.zbl is not None:
            zbl_conf, zbl_atom = self.zbl.get_energy(
                edge_vector,
                edge_idx,
                self.species_map.to_atomic_number(all_atom_types),
                lammps_natoms,
                lammps_class,
                batch,
                num_atoms,
            )
            energy = energy + zbl_conf
            e_atom = e_atom + zbl_atom

        return energy, e_atom


def _lammps_postprocess(
    lammps_class,
    lammps_natoms,
    atom_type,
    num_atoms,
    batch,
    magmom=None,
):
    """Truncate tensors to local atoms when running under LAMMPS."""
    if lammps_class is not None:
        n_real = lammps_natoms[0]
        atom_type = atom_type[:n_real]
        num_atoms = torch.tensor(
            [n_real], device=num_atoms.device, dtype=num_atoms.dtype
        )
        if batch is not None:
            batch = batch[:n_real]
        if magmom is not None:
            magmom = magmom[:n_real]
    return atom_type, num_atoms, batch, magmom
