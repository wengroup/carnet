"""Backbones for compact nonmagnetic, vector-magnetic, and collinear features."""

import torch
from natto.ops import width
from torch import Tensor, nn

from carnet.ext.lammps.utils import handle_lammps
from carnet.module.harmonics import Harmonics
from carnet.module.layer import NZ, Layer, LayerCollinear, LayerMagnetic
from carnet.module.radial import ChebyshevBasis, RadialBasis
from carnet.module.rank_defaults import (
    resolve_backbone_rank_default,
)
from carnet.module.reciprocal import ReciprocalEdges


class BackboneBase(nn.Module):
    """Spatial features and layer execution shared by the potential backbones."""

    share_reciprocal_angles = False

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
        z2_sym_mode: str | None = None,
        use_linear_channel_input: bool = False,
        use_linear_channel_hyper: bool = False,
        use_linear_channel_residual: bool = True,
        atomic_moment_weight_mode: str = "species_none",
        residual_weight_mode: str = "species_scale",
        hyper_moment_weight_mode: str = "species_none",
        residual: bool = True,
        edge_strategy: str | list[str] = "dense",
        atom_strategy: str | list[str] = "fused",
        backend: str = "torch",
        path_weight_mode: str | None = None,
        radial_sharing: str = "reciprocal",
        radial_silu: str = "torch",
        prune_final_sector: bool = False,
        **layer_settings,
    ):
        super().__init__()
        if z2_sym_mode is None:
            z2_sym_mode = self.modes[0]
        if z2_sym_mode not in self.modes:
            raise ValueError(f"{type(self).__name__} does not support {z2_sym_mode!r}")
        if radial_sharing not in ("directed", "reciprocal"):
            raise ValueError("radial_sharing must be directed or reciprocal")
        self.radial_sharing = radial_sharing
        self.backend = backend
        self.num_layers = num_layers
        self.z2_sym_mode = z2_sym_mode
        self.Nz = NZ[z2_sym_mode]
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

        layer_options = self._prepare_layer_options(**layer_settings)
        edge_strategies = _per_layer(edge_strategy, num_layers)
        atom_strategies = _per_layer(atom_strategy, num_layers)
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            last = i == num_layers - 1
            self.layers.append(
                self.layer_class(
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
                    path_weight_mode=path_weight_mode,
                    radial_silu=radial_silu,
                    **layer_options[i],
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

    def _forward_layers(
        self,
        edge_vector,
        edge_idx,
        atom_type,
        return_all,
        scalar_only,
        reciprocal,
        lammps_data,
        **layer_inputs,
    ):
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
            and self.share_reciprocal_angles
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
            from carnet.backends.kernels._angular_triton import expand_harmonics

            harmonics = expand_harmonics(harmonics, reciprocal)
        radial = self.radial_module(torch.linalg.vector_norm(radial_vectors, dim=-1))

        if (
            self.backend == "triton"
            and x.is_cuda
            and x.dtype == torch.float32
            and len(atom_type)
            and not torch.is_autocast_enabled("cuda")
        ):
            from carnet.backends.kernels._species_triton import SpeciesGroups

            layer_inputs["groups"] = SpeciesGroups(
                atom_type, self.atom_embedding.num_embeddings
            )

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
                reciprocal=reciprocal,
                even_only=self.prune_final_sector and i == self.num_layers - 1,
                **layer_inputs,
            )
            if lammps_data is not None:
                x = x[: lammps_data.nlocal]
            if return_all or i == self.num_layers - 1:
                out.append(x[..., :size])
        return out


class Backbone(BackboneBase):
    """Compute compact atom features using Layer interactions."""

    modes = Layer.modes
    layer_class = Layer
    share_reciprocal_angles = True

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
        z2_sym_mode: str | None = None,
        use_linear_channel_input: bool = False,
        use_linear_channel_hyper: bool = False,
        use_linear_channel_residual: bool = True,
        atomic_moment_weight_mode: str = "species_none",
        residual_weight_mode: str = "species_scale",
        hyper_moment_weight_mode: str = "species_none",
        residual: bool = True,
        edge_strategy: str | list[str] = "dense",
        atom_strategy: str | list[str] = "fused",
        backend: str = "torch",
        path_weight_mode: str | None = None,
        radial_sharing: str = "reciprocal",
        radial_silu: str = "torch",
        prune_final_sector: bool = False,
    ):
        super().__init__(
            F=F,
            feature_max_L=feature_max_L,
            polyadics_max_L=polyadics_max_L,
            num_atom_types=num_atom_types,
            r_cut=r_cut,
            num_layers=num_layers,
            num_average_neigh=num_average_neigh,
            final_output_max_L=final_output_max_L,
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
            edge_strategy=edge_strategy,
            atom_strategy=atom_strategy,
            backend=backend,
            path_weight_mode=path_weight_mode,
            radial_sharing=radial_sharing,
            radial_silu=radial_silu,
            prune_final_sector=prune_final_sector,
        )

    def forward(
        self,
        edge_vector: Tensor,
        edge_idx: Tensor,
        atom_type: Tensor,
        return_all: bool = False,
        scalar_only: bool = False,
        reciprocal: ReciprocalEdges | None = None,
        *,
        lammps_data=None,
    ) -> list[Tensor]:
        """Compute features for the requested layers and output ranks."""

        return self._forward_layers(
            edge_vector,
            edge_idx,
            atom_type,
            return_all,
            scalar_only,
            reciprocal,
            lammps_data,
        )

    def _prepare_layer_options(self):
        return [{}] * self.num_layers


class BackboneMagnetic(BackboneBase):
    """Compute compact atom features using LayerMagnetic interactions."""

    modes = LayerMagnetic.modes
    layer_class = LayerMagnetic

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
        """Compute features for the requested layers and output ranks."""
        magnetic = dict(
            magmom_harmonics=self._moment_harmonics(magmom, atom_type),
            magmom_radial=self.magmom_radial_module(
                (magmom * magmom).sum(dim=-1), idx=atom_type
            ),
        )

        return self._forward_layers(
            edge_vector,
            edge_idx,
            atom_type,
            return_all,
            scalar_only,
            reciprocal,
            lammps_data,
            **magnetic,
        )

    def _moment_harmonics(self, magmom, atom_type):
        # Scaling by m0 keeps the harmonics smooth at zero moment.
        scale = self.magmom_scale
        if self.magmom_polyadics_mode == "by_species":
            scale = scale[atom_type].unsqueeze(-1)

        return self.harmonics(magmom / scale)

    def _prepare_layer_options(
        self,
        m_cut,
        magmom_scale,
        m_radial_basis_degree=None,
        m_radial_mlp_hidden_layers=2,
        moment_tp_strategy="dense",
        tiled_first_layer=False,
        indexed_sender_moment=False,
        magmom_polyadics_mode="by_dataset",
        collinear_mixing=None,
    ):
        if collinear_mixing is not None:
            raise ValueError("collinear_mixing requires collinear mode")
        if moment_tp_strategy not in ("dense", "sparse"):
            raise ValueError("moment_tp_strategy must be dense or sparse")
        self.magmom_polyadics_mode = magmom_polyadics_mode
        if self.magmom_polyadics_mode not in ("by_dataset", "by_species"):
            raise ValueError(
                "magmom_polyadics_mode must be 'by_dataset' or 'by_species' (the "
                "'separate' mode, singular at m = 0, is removed); got "
                f"{self.magmom_polyadics_mode!r}"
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

        options = dict(
            m_radial_output_dim=self.magmom_radial_module.output_dim,
            m_radial_mlp_hidden_layers=m_radial_mlp_hidden_layers,
            moment_tp_strategy=moment_tp_strategy,
            tiled_first_layer=tiled_first_layer,
            indexed_sender_moment=indexed_sender_moment,
        )

        return [dict(options, layer_index=i) for i in range(self.num_layers)]


class BackboneCollinear(BackboneBase):
    """Compute compact atom features using LayerCollinear interactions."""

    modes = LayerCollinear.modes
    layer_class = LayerCollinear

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
        """Compute features for the requested layers and output ranks."""
        radial = self.magmom_radial_module(magmom**2, idx=atom_type)
        if self.magmom_radial_species_scale is not None:
            radial = radial * self.magmom_radial_species_scale[atom_type]
        scale = self.magmom_scale
        if scale.ndim > 0:
            scale = scale[atom_type]
        magnetic = dict(magmom_radial=radial, magmom_scaled=magmom / scale)

        return self._forward_layers(
            edge_vector,
            edge_idx,
            atom_type,
            return_all,
            scalar_only,
            reciprocal,
            lammps_data,
            **magnetic,
        )

    def _prepare_layer_options(
        self,
        m_cut,
        magmom_scale=None,
        m_radial_basis_degree=None,
        m_radial_mlp_hidden_layers=2,
        magnetic_basis_weight_mode="species_none",
        collinear_mixing=None,
        indexed_sender_moment=False,
        tiled_first_layer=False,
        moment_tp_strategy="dense",
    ):
        if indexed_sender_moment or tiled_first_layer or moment_tp_strategy != "dense":
            raise ValueError("Vector moment strategies require time_reversal mode")
        num_atom_types = self.atom_embedding.num_embeddings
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

        options = dict(
            m_radial_output_dim=self.magmom_radial_module.output_dim,
            m_radial_mlp_hidden_layers=m_radial_mlp_hidden_layers,
            collinear_mixing=collinear_mixing,
        )

        return [options] * self.num_layers


def _per_layer(strategy: str | list[str], num_layers: int) -> list[str]:
    """One strategy for every layer, or a list with one per layer."""
    if isinstance(strategy, str):
        return [strategy] * num_layers
    if len(strategy) != num_layers:
        raise ValueError(f"need {num_layers} strategies, one per layer; got {strategy}")

    return list(strategy)
