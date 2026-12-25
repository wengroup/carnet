"""Models for predicting tensorial properties of materials and molecules."""

from natto.ops import FixedGPUProfile, gpu_execution, gpu_execution_active
from torch import Tensor, nn

from carnet.backends.profiles import tensor_execution_settings
from carnet.model.backbone import Backbone
from carnet.module.reciprocal import ReciprocalEdges

from ._cutoff import as_cutoff_tensor
from .readout_phys_tensor import AtomicTensor, StructureTensor, parse_output_signature

_SPATIAL_MODES = {"no_parity": "none", "parity": "parity"}


class _TensorBackbone(Backbone):
    """Use the spatial IP kernels while keeping all tensor output sectors."""

    def __init__(self, mode, backend, **options):
        profile = None
        if backend == "triton":
            settings = tensor_execution_settings(
                backend, mode, options["feature_max_L"]
            )
            profile = FixedGPUProfile(backend, **settings.pop("kernel_profile"))
            options.update(settings)
        elif backend != "torch":
            raise ValueError("Physical tensor models support torch or triton.")

        super().__init__(z2_sym_mode=_SPATIAL_MODES[mode], **options)
        self.kernel_profile = profile

    def forward(self, *args, **kwargs):
        if self.kernel_profile is None or gpu_execution_active():
            return super().forward(*args, **kwargs)
        with gpu_execution(profile=self.kernel_profile):
            return super().forward(*args, **kwargs)


class AtomicTensorModel(nn.Module):
    """
    Model to predict a tensorial property for each atom in a system, such as
    NMR shielding tensors.
    """

    def __init__(
        self,
        F: int,
        max_L: int,
        num_atom_types: int,
        r_cut: float,
        num_layers: int,
        num_average_neigh: float,
        output_signature: dict[int | str, int],
        # angular
        max_degree: int = 3,
        # radial
        radial_basis_degree: int = 8,
        radial_basis_type: str = "bessel",
        radial_mlp_hidden_layers: list[int] | int = 2,
        #
        tp_path_mode: str = "full",
        tp_path_polar_only: bool = False,
        level: int = None,
        # optional layers
        use_linear_channel_input: bool = False,
        use_linear_channel_hyper: bool = False,
        use_linear_channel_residual: bool = True,
        atomic_moment_weight_mode: str = "species_scale",
        residual_weight_mode: str = "species_scale",
        residual: bool = True,
        # output
        output_mlp_hidden_layers: list[int] | int = 2,
        target_shift: dict[str, Tensor] = None,
        target_scale: dict[str, Tensor] = None,
        output_from_all_layers: bool = False,
        element_bias: bool = True,
        use_layer_norm: bool = True,  # layer normalization for the readout
        edge_strategy: str = "shared",
        atom_strategy: str = "self",
        mode: str = "no_parity",
        backend: str = "torch",
    ):
        """
        Args:
            backend: ``torch`` for CPU or GPU, or ``triton`` for CUDA.
            mode: `no_parity` for one sector or `parity` for even and odd sectors.
            target_shift: A dictionary {l: shift} that specifies the shift to apply to
                the output of the model before computing the loss. Used together with
                target_scale.
            target_scale: A dictionary {l: scale} that specifies the scale to apply to
                the output of the model before computing the loss. Used together with
                target_shift. y = scale*z + shift, where z is the output of the
                network, and y is the predicted target.
            output_signature: Multiplicity by rank. For a polar symmetric matrix,
                use ``{0: 1, 2: 1}`` in no_parity mode or ``{"0e": 1, "2e": 1}``
                in parity mode.
            output_from_all_layers: If True, the output is constructed from the
                atom features of all layers. If False, the output is constructed from
                the atom features of the last layer only.
            element_bias: If True, a separate bias is learned for each atomic type and
            added to the scalar part of the model.
        """
        super().__init__()
        r_cut = as_cutoff_tensor(r_cut, "r_cut")
        self.output_from_all_layers = output_from_all_layers

        self.mode = mode
        ranks, _ = parse_output_signature(output_signature, mode)
        if mode == "no_parity":
            output_signature = ranks
        self.backbone = _TensorBackbone(
            mode=mode,
            backend=backend,
            edge_strategy=edge_strategy,
            atom_strategy=atom_strategy,
            F=F,
            feature_max_L=max_L,
            polyadics_max_L=max_L,
            num_atom_types=num_atom_types,
            r_cut=r_cut,
            num_layers=num_layers,
            num_average_neigh=num_average_neigh,
            final_output_max_L=max(ranks),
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
            residual=residual,
        )

        self.readout = AtomicTensor(
            z2_sym_mode=self.backbone.z2_sym_mode,
            polar_only=tp_path_polar_only or tp_path_mode in ("lite", "camp"),
            layer_max_L=self.backbone.layer_max_L
            if output_from_all_layers
            else self.backbone.layer_max_L[-1:],
            in_features=F,
            hidden_features=output_mlp_hidden_layers,
            output_signature=output_signature,
            num_atom_types=num_atom_types,
            target_shift=target_shift,
            target_scale=target_scale,
            element_bias=element_bias,
            use_layer_norm=use_layer_norm,
        )

    def forward(
        self,
        edge_vector: Tensor,
        edge_idx: Tensor,
        atom_type: Tensor,
        num_atoms: Tensor,
        atomic_selector: list[bool] = None,
        batch: Tensor = None,
        reciprocal: ReciprocalEdges | None = None,
    ) -> Tensor:
        """
        Args:
            edge_vector:
            edge_idx:
            atom_type:
            num_atoms:
            reciprocal: Optional reverse-edge pairs for shared radial features.
            batch: Optional graph indices accepted by the shared tensor-model interface.
            atomic_selector: A list of boolean values that indicates the features of which
                atoms to use for later processing. The length of the list should be equal to
                the number of atoms. If None, the features of all atoms are used.
        """

        # Get the atom feats
        all_atom_feats = self.backbone(
            edge_vector,
            edge_idx,
            atom_type,
            reciprocal=reciprocal,
            return_all=self.output_from_all_layers,
            scalar_only=False,
        )

        # Select the atomic features of the specified atoms
        if atomic_selector is not None:
            all_atom_feats = [x[atomic_selector] for x in all_atom_feats]
            atom_type = atom_type[atomic_selector]

        # Compute the atomic tensor on each atom
        output = self.readout(all_atom_feats, atom_type)

        return output


class StructureTensorModel(nn.Module):
    """
    CarNet model to predict a tensorial property for a material or molecular structure,
    such as dielectric and elastic tensors.

    In `parity` mode, label each output rank with its inversion character,
    e.g. ``{"0e": 2, "2e": 2, "4e": 1}`` for elastic stiffness.
    """

    def __init__(
        self,
        F: int,
        max_L: int,
        num_atom_types: int,
        r_cut: float,
        num_layers: int,
        num_average_neigh: float,
        output_signature: dict[int | str, int],
        # angular
        max_degree: int = 3,
        # radial
        radial_basis_degree: int = 8,
        radial_basis_type: str = "bessel",
        radial_mlp_hidden_layers: list[int] | int = 2,
        #
        tp_path_mode: str = "full",
        tp_path_polar_only: bool = False,
        level: int = None,
        # optional layers
        use_linear_channel_input: bool = False,
        use_linear_channel_hyper: bool = False,
        use_linear_channel_residual: bool = True,
        atomic_moment_weight_mode: str = "species_scale",
        residual_weight_mode: str = "species_scale",
        residual: bool = True,
        # output
        output_mlp_hidden_layers: list[int] | int = 2,
        target_shift: dict[str, Tensor] = None,
        target_scale: dict[str, Tensor] = None,
        output_from_all_layers: bool = False,
        reduce: str = "mean",
        element_bias: bool = True,
        use_layer_norm: bool = True,  # layer normalization for the readout
        edge_strategy: str = "shared",
        atom_strategy: str = "self",
        mode: str = "no_parity",
        backend: str = "torch",
    ):
        super().__init__()
        r_cut = as_cutoff_tensor(r_cut, "r_cut")

        self.output_from_all_layers = output_from_all_layers
        self.mode = mode
        ranks, _ = parse_output_signature(output_signature, mode)
        if mode == "no_parity":
            output_signature = ranks
        self.backbone = _TensorBackbone(
            mode=mode,
            backend=backend,
            edge_strategy=edge_strategy,
            atom_strategy=atom_strategy,
            F=F,
            feature_max_L=max_L,
            polyadics_max_L=max_L,
            num_atom_types=num_atom_types,
            r_cut=r_cut,
            num_layers=num_layers,
            num_average_neigh=num_average_neigh,
            final_output_max_L=max(ranks),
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
            residual=residual,
        )

        self.readout = StructureTensor(
            z2_sym_mode=self.backbone.z2_sym_mode,
            polar_only=tp_path_polar_only or tp_path_mode in ("lite", "camp"),
            layer_max_L=self.backbone.layer_max_L
            if output_from_all_layers
            else self.backbone.layer_max_L[-1:],
            in_features=F,
            hidden_features=output_mlp_hidden_layers,
            output_signature=output_signature,
            num_atom_types=num_atom_types,
            target_shift=target_shift,
            target_scale=target_scale,
            element_bias=element_bias,
            use_layer_norm=use_layer_norm,
            reduce=reduce,
        )

    def forward(
        self,
        edge_vector: Tensor,
        edge_idx: Tensor,
        atom_type: Tensor,
        num_atoms: Tensor,
        atomic_selector: list[bool] = None,
        # `atomic_selector` is not needed; it is added for API uniformity with the
        # AtomicTensorModel()
        batch: Tensor = None,
        reciprocal: ReciprocalEdges | None = None,
    ) -> Tensor:
        """
        Args:
            edge_vector:
            edge_idx:
            atom_type:
            num_atoms:
            reciprocal: Optional reverse-edge pairs for shared radial features.
            atomic_selector: A list of boolean values that indicates the features of which
                atoms to use for later processing. The length of the list should be equal to
                the number of atoms. If None, the features of all atoms are used.
            batch: Tensor of shape (n_atoms,) that identifies the configuration each
                atom belongs to. If None, it is inferred from `num_atoms`.
        """
        # Get the atom feats
        all_atom_feats = self.backbone(
            edge_vector,
            edge_idx,
            atom_type,
            reciprocal=reciprocal,
            return_all=self.output_from_all_layers,
            scalar_only=False,
        )

        # Compute the structure tensor of each configuration
        output = self.readout(all_atom_feats, atom_type, num_atoms, batch)

        return output
