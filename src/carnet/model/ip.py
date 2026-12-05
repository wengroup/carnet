"""Compact energy models. Use build_potential to select one from model settings."""

import torch
from natto.ops import FixedGPUProfile, gpu_execution, gpu_execution_active
from torch import Tensor, nn

from carnet.data.species import SpeciesMap
from carnet.model._cutoff import as_cutoff_tensor
from carnet.model.backbone import Backbone, BackboneCollinear, BackboneMagnetic
from carnet.model.prediction_head import PredictionHeadsMixin
from carnet.model.readout import StructureScalar, StructureScalarMagnetic
from carnet.model.zbl import ZBLEnergy
from carnet.module.reciprocal import ReciprocalEdges


class PotentialBase(PredictionHeadsMixin, nn.Module):
    """Common species mapping, prediction heads, and energy assembly for potentials."""

    default_polar_only = False
    readout_class = StructureScalar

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
        edge_strategy: str | list[str] = "dense",
        atom_strategy: str | list[str] = "fused",
        backend: str = "torch",
        path_weight_mode: str | None = None,
        radial_sharing: str = "reciprocal",
        radial_silu: str = "torch",
        kernel_profile: dict | None = None,
        num_prediction_heads: int = 1,
        *,
        prune_final_sector: bool = False,
        **family_settings,
    ):
        super().__init__()
        self.kernel_profile = (
            FixedGPUProfile(backend, **kernel_profile) if kernel_profile else None
        )
        self.species_map = SpeciesMap(atomic_numbers)
        num_atom_types = len(atomic_numbers)
        atomic_energy_scale = self.species_map.compact_table(atomic_energy_scale)
        atomic_energy_shift = self.species_map.compact_table(atomic_energy_shift)
        backbone_options, readout_options = self._component_options(**family_settings)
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
            tp_path_polar_only=self.default_polar_only
            if tp_path_polar_only is None
            else tp_path_polar_only,
            level=level,
            z2_sym_mode={
                "no_parity": "none",
                "parity": "parity",
                "collinear": "collinear",
                "noncollinear": "time_reversal",
            }[self.mode],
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
            **backbone_options,
        )
        self.readout = self.readout_class(
            num_layers=num_layers,
            in_features=F,
            hidden_features=output_mlp_hidden_layers,
            num_atom_types=num_atom_types,
            atomic_shift=atomic_energy_shift,
            atomic_scale=atomic_energy_scale,
            element_bias=element_bias,
            **readout_options,
        )
        self._initialize_prediction_heads(num_prediction_heads)
        if use_zbl:
            self.zbl = ZBLEnergy(trainable=zbl_trainable)
        else:
            self.register_buffer("zbl", None)

    def _backbone_features(self, *args, **kwargs):
        if self.kernel_profile is None or gpu_execution_active():
            return self.backbone(*args, **kwargs)
        with gpu_execution(profile=self.kernel_profile):
            return self.backbone(*args, **kwargs)

    def _component_options(self):
        return {}, {}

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
        **readout_inputs,
    ):
        """Read local atomic energies and add pair repulsion across the full domain."""
        all_types = atom_type
        domain = (0, 0)
        if lammps_data is not None:
            nlocal = lammps_data.nlocal
            domain = (nlocal, len(atom_type) - nlocal)
            atom_type = atom_type[:nlocal]
            readout_inputs = {
                key: value[:nlocal] for key, value in readout_inputs.items()
            }
        energy, e_atom = self._apply_prediction_head(
            feats,
            atom_type,
            num_atoms,
            batch,
            prediction_head,
            **readout_inputs,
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
        mode: str = "no_parity",
        edge_strategy: str | list[str] = "dense",
        atom_strategy: str | list[str] = "fused",
        backend: str = "torch",
        path_weight_mode: str | None = None,
        radial_sharing: str = "reciprocal",
        radial_silu: str = "torch",
        kernel_profile: dict | None = None,
        num_prediction_heads: int = 1,
        *,
        prune_final_sector: bool = False,
    ):
        self.mode = mode
        super().__init__(
            F=F,
            feature_max_L=feature_max_L,
            polyadics_max_L=polyadics_max_L,
            atomic_numbers=atomic_numbers,
            r_cut=r_cut,
            num_layers=num_layers,
            num_average_neigh=num_average_neigh,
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
            output_mlp_hidden_layers=output_mlp_hidden_layers,
            atomic_energy_shift=atomic_energy_shift,
            atomic_energy_scale=atomic_energy_scale,
            element_bias=element_bias,
            use_zbl=use_zbl,
            zbl_trainable=zbl_trainable,
            edge_strategy=edge_strategy,
            atom_strategy=atom_strategy,
            backend=backend,
            path_weight_mode=path_weight_mode,
            radial_sharing=radial_sharing,
            radial_silu=radial_silu,
            kernel_profile=kernel_profile,
            num_prediction_heads=num_prediction_heads,
            prune_final_sector=prune_final_sector,
        )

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
            prediction_head: One head index per structure, or a scalar selecting
                the same head for all structures. ``None`` selects head 0.

        Returns:
            Energy per configuration (n_configs,) and per atom (n_atoms,).
        """

        feats = self._backbone_features(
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

    mode = "noncollinear"
    backbone_class = BackboneMagnetic
    default_polar_only = True
    readout_class = StructureScalarMagnetic

    def _component_options(self, **settings):
        return _magnetic_options(self.species_map, squared=False, **settings)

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

        feats = self._backbone_features(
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
            magmom_magnitude=magmom.norm(dim=-1),
        )


class PotentialCollinear(PotentialBase):
    """Collinear magnetic potential for one signed moment per atom."""

    mode = "collinear"
    backbone_class = BackboneCollinear
    default_polar_only = True
    readout_class = StructureScalarMagnetic

    def _component_options(self, **settings):
        return _magnetic_options(self.species_map, squared=True, **settings)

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

        feats = self._backbone_features(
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
            magmom_magnitude=magmom,
        )


def build_potential(*, mode: str = "no_parity", **model_settings) -> PotentialBase:
    """Build an energy model for the configured symmetry.

    Args:
        mode: Public IP mode: no_parity, parity, collinear, or noncollinear.
        **model_settings: Constructor settings for the selected potential.

    Returns:
        The nonmagnetic, vector-magnetic, or collinear potential.
    """
    if mode in ("no_parity", "parity"):
        return Potential(mode=mode, **model_settings)
    if mode == "noncollinear":
        return PotentialMagnetic(**model_settings)
    if mode == "collinear":
        return PotentialCollinear(**model_settings)

    raise ValueError(f"Unsupported compact energy model mode: {mode!r}")


def _magnetic_options(
    species_map,
    *,
    squared,
    m_cut=None,
    magmom_scale=None,
    atomic_energy_shift_basis_degree=0,
    **backbone_options,
):
    cutoff = species_map.compact_table(
        as_cutoff_tensor(4.0 if m_cut is None else m_cut, "m_cut")
    )
    scale = species_map.compact_table(magmom_scale)
    if scale is not None:
        scale = scale.to(dtype=torch.get_default_dtype())
    readout_options = dict(
        m_cut=cutoff,
        m_one_body_squared=squared,
        m_one_body_degree=atomic_energy_shift_basis_degree,
    )

    return dict(backbone_options, m_cut=cutoff, magmom_scale=scale), readout_options
