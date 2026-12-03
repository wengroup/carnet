"""Compact energy models. Use build_potential to select one from model settings."""

import torch
from torch import Tensor, nn

from carnet.data.species import SpeciesMap
from carnet.model._cutoff import as_cutoff_tensor
from carnet.model.backbone import Backbone, BackboneCollinear, BackboneMagnetic
from carnet.model.prediction_head import PredictionHeadsMixin
from carnet.model.readout import StructureScalar
from carnet.model.zbl import ZBLEnergy
from carnet.module.reciprocal import ReciprocalEdges


class PotentialBase(PredictionHeadsMixin, nn.Module):
    """Common species mapping, prediction heads, and energy assembly for potentials."""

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
        z2_sym_mode: str | None = None,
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
        if z2_sym_mode is None:
            z2_sym_mode = self.backbone_class.modes[0]
        if self.magnetic_readout:
            m_cut = self.species_map.compact_table(
                as_cutoff_tensor(4.0 if m_cut is None else m_cut, "m_cut")
            )
            magmom_scale = self.species_map.compact_table(magmom_scale)
            if magmom_scale is not None:
                magmom_scale = magmom_scale.to(dtype=torch.get_default_dtype())
        self.backbone = self.backbone_class(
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
            tp_path_polar_only=self.magnetic_readout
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
            atomic_energy_shift_mode="magnetic" if self.magnetic_readout else None,
            m_cut=m_cut,
            m_one_body_degree=atomic_energy_shift_basis_degree,
            m_one_body_squared=self.squared_moment,
        )
        self._initialize_prediction_heads(num_prediction_heads)
        if use_zbl:
            self.zbl = ZBLEnergy(trainable=zbl_trainable)
        else:
            self.register_buffer("zbl", None)

    def _energy(
        self,
        feats,
        edge_vector,
        edge_idx,
        atom_type,
        num_atoms,
        batch,
        prediction_head,
        lammps_data,
        moment=None,
    ):
        """Read local atomic energies and add pair repulsion across the full domain."""
        all_types = atom_type
        domain = (0, 0)
        if lammps_data is not None:
            nlocal = lammps_data.nlocal
            domain = (nlocal, len(atom_type) - nlocal)
            atom_type = atom_type[:nlocal]
            if moment is not None:
                moment = moment[:nlocal]
        energy, e_atom = self._apply_prediction_head(
            feats,
            atom_type,
            num_atoms,
            batch,
            prediction_head,
            magmom_magnitude=moment,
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


class Potential(PotentialBase):
    """Nonmagnetic potential with optional spatial parity sectors."""

    backbone_class = Backbone
    magnetic_readout = False
    squared_moment = False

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
            magmom: Leave unset for a nonmagnetic potential.
            prediction_head: One head index per structure, or a scalar selecting
                the same head for all structures. ``None`` selects head 0.

        Returns:
            Energy per configuration (n_configs,) and per atom (n_atoms,).
        """
        if magmom is not None:
            raise ValueError("magmom requires a magnetic energy model")

        feats = self.backbone(
            edge_vector,
            edge_idx,
            atom_type,
            return_all=True,
            scalar_only=True,
            reciprocal=reciprocal,
            lammps_data=lammps_data,
        )

        return self._energy(
            feats,
            edge_vector,
            edge_idx,
            atom_type,
            num_atoms,
            batch,
            prediction_head,
            lammps_data,
        )


class PotentialMagnetic(PotentialBase):
    """Magnetic potential for one vector moment per atom."""

    backbone_class = BackboneMagnetic
    magnetic_readout = True
    squared_moment = False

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
            magmom: One vector per atom, shape (n_atoms, 3).
            prediction_head: One head index per structure, or a scalar selecting
                the same head for all structures. ``None`` selects head 0.

        Returns:
            Energy per configuration (n_configs,) and per atom (n_atoms,).
        """
        if magmom is None or magmom.shape != (atom_type.numel(), 3):
            raise ValueError("Vector magnetic energy requires one 3-vector per atom")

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

        return self._energy(
            feats,
            edge_vector,
            edge_idx,
            atom_type,
            num_atoms,
            batch,
            prediction_head,
            lammps_data,
            moment=magmom.norm(dim=-1),
        )


class PotentialCollinear(PotentialBase):
    """Collinear magnetic potential for one signed moment per atom."""

    backbone_class = BackboneCollinear
    magnetic_readout = True
    squared_moment = True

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
            magmom: One signed scalar per atom, shape (n_atoms,).
            prediction_head: One head index per structure, or a scalar selecting
                the same head for all structures. ``None`` selects head 0.

        Returns:
            Energy per configuration (n_configs,) and per atom (n_atoms,).
        """
        if magmom is None or magmom.shape != atom_type.shape:
            raise ValueError(
                "Collinear energy requires one signed scalar moment per atom"
            )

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

        return self._energy(
            feats,
            edge_vector,
            edge_idx,
            atom_type,
            num_atoms,
            batch,
            prediction_head,
            lammps_data,
            moment=magmom,
        )


def build_potential(**model_settings) -> PotentialBase:
    """Build an energy model for the configured symmetry.

    Args:
        **model_settings: Potential constructor arguments, including optional z2_sym_mode.

    Returns:
        The nonmagnetic, vector-magnetic, or collinear potential.
    """
    mode = model_settings.get("z2_sym_mode", "none")
    if mode in ("none", "parity"):
        return Potential(**model_settings)
    if mode == "time_reversal":
        return PotentialMagnetic(**model_settings)
    if mode == "collinear":
        return PotentialCollinear(**model_settings)

    raise ValueError(f"Unsupported compact energy model mode: {mode!r}")
