"""Readout layer."""

import torch
from torch import Tensor, nn

from carnet.module.linear import LinearMap
from carnet.module.mlp import MLP
from carnet.module.normalize import LayerNorm
from carnet.module.radial import ChebyshevBasis
from carnet.module.scatter import scatter
from carnet.utils import BufferDict


# TODO, this can be reimplemented using _AtomicScalar
# TODO, this is for extensive structure properties, where shift and scale done at the
#  atomic level. For intensive properties, shift and scale should be done at the
#  structure level.
class StructureScalar(nn.Module):
    """Get a scalar output for each configuration.

    For a model with multiple layers, the scalar atomic feats of all layers are passed
    to this module. This module then computes a final scalar output for each atomic
    configuration, achieved by the steps:
    1. The scalar atom feats of each layer (but the last) are multiplied by a weight
       matrix to combine the features across the channel dimension.
    2. The scalar atom feats of the last layer are passed through an MLP.
    3. The feats of all layers are summed to get the total atom feats.
    4. The total atom feats are summed to get the scalar output for each configuration.

    Args:
        num_layers: Number of layers in the main model.
        in_features: Size of the input features.
        hidden_features: Size of the features for the hidden layers of MLP to process
            the scalar atom feats of the last layer. If a list, it provides the hidden
            layer sizes of the MLP. If an integer, it is interpreted as the number of
            hidden layers, and the hidden layer sizes are set to in_features.
        num_atom_types: Number of atomic types.
        atomic_shift: Shift of the output. Shape ``(max_Z+1,)`` for a constant
            per-element offset; shape ``(max_Z+1, degree+1)`` for a Chebyshev expansion
            used when ``atomic_energy_shift_mode`` is "magnetic". If None, no shift.
        atomic_scale: Scale of the output. The atomic shift and scale are used to
            transform the output. The final output for each atomic configuration is
            computed as y = x*scale + shift, where x result of the above four steps.
            If `atomic_shift` and `atomic_scale` is None, no transform is applied.
            If a scalar tensor is provided for `atomic_shift` and for `atomic_scale`,
            then it is then it is used for all atom types.
            If a tensor of shape (n_atom_types,) is provided for `atomic_shift` and
                `atomic_scale`, then it is applied to each atom type separately.
        element_bias: If True, a separate learnable bias is added for each atomic type.
        atomic_energy_shift_mode: "magnetic" to apply ``atomic_shift`` as a Chebyshev
            expansion via :class:`OneBodyMagneticEnergy`; any other value applies it as
            a constant per-element offset. Computed internally by the training script —
            not a user-facing config key.
        m_cut: Magnitude cutoff for the Chebyshev basis; required when
            ``atomic_energy_shift_mode`` is "magnetic". A 0-D tensor or a per-species
            ``(max_Z+1,)`` tensor indexed by atomic number.
        m_one_body_degree: Chebyshev degree passed to :class:`OneBodyMagneticEnergy`;
            only used when ``atomic_energy_shift_mode`` is "magnetic".
        m_one_body_squared: ``squared`` flag passed to :class:`OneBodyMagneticEnergy`;
            only used when ``atomic_energy_shift_mode`` is "magnetic".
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
        atomic_energy_shift_mode: str = None,
        m_cut: Tensor | None = None,
        m_one_body_degree: int = 0,
        m_one_body_squared: bool = False,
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

        if atomic_energy_shift_mode == "magnetic":
            # W is stored inside one_body_magnetic; no separate atomic_shift buffer.
            self.register_buffer("atomic_shift", None, persistent=False)
            if atomic_shift is not None:
                self.register_module(
                    "one_body_magnetic",
                    OneBodyMagneticEnergy(
                        degree=m_one_body_degree,
                        m_cut=m_cut,
                        W=atomic_shift,
                        squared=m_one_body_squared,
                    ),
                )
            else:
                self.register_module("one_body_magnetic", None)
        else:
            self.register_buffer("atomic_shift", atomic_shift, persistent=False)
            self.register_module("one_body_magnetic", None)

        # Register a separate bias for each atomic type
        if element_bias:
            self.element_bias = nn.Parameter(torch.zeros(num_atom_types))
        else:
            self.register_parameter("element_bias", None)

    def forward(
        self,
        atom_feats: list[Tensor],
        atom_type: Tensor,
        atomic_number: Tensor,
        num_atoms: Tensor,
        batch: Tensor = None,
        magmom_magnitude: Tensor = None,
    ) -> tuple[Tensor, Tensor]:
        """
        Args:
            atom_feats: list of scalar atomic features, each of shape (n_atoms, Nz, F, 1),
                where `Nz` is the Z2 symmetry sector dimension and `F` is the
                channel dimension.
            atom_type: The atomic type of each atom. Shape (n_atoms,).
            atomic_number: The atomic numbers of each atom. 1D tensor. Note the
                difference between atom_type and atomic_numbers: the former is the
                consecutive index of the atomic species in the dataset, while the latter
                is the actual atomic number according to the periodic table.
            num_atoms: The number of atoms in each atomic configuration.
                Shape (n_config,)
            batch: Tensor of shape (n_atoms,) that identifies the configuration each
                atom belongs to. If None, it is inferred from `num_atoms`.
            magmom_magnitude: Per-atom magnetic moment magnitude. Shape (n_atoms,).
                Required when ``atomic_energy_shift_mode`` is "magnetic".

        Returns:
            v: Total energy of each configuration. Shape (n_config,).
            v_atom: Energy of each atom. Shape (n_atoms,).
        """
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
                v_atom *= self.atomic_scale[atomic_number]

        if self.one_body_magnetic is not None:
            v_atom += self.one_body_magnetic(magmom_magnitude, atomic_number)
        elif self.atomic_shift is not None:
            if self.atomic_shift.ndim == 0:
                v_atom += self.atomic_shift
            else:
                v_atom += self.atomic_shift[atomic_number]

        # Bias for each atomic type
        if self.element_bias is not None:
            v_atom += self.element_bias[atom_type]

        # Output of each configuration; (num_config,)
        if batch is None:
            batch = torch.repeat_interleave(num_atoms)
        v = scatter(v_atom, batch, reduce="sum", dim=0, dim_size=num_atoms.shape[0])

        return v, v_atom


class OneBodyMagneticEnergy(nn.Module):
    """One-body magnetic energy as a function of magnetic moment magnitude.

    Computes E_{0,z_i}(|m_i|) = Σ_n W[z_i, n] · T_n(x_i), where T_n are Chebyshev
    polynomials and x_i = |m_i| / m_cut, or (|m_i| / m_cut)^2 when ``squared``.

    W is a frozen (non-trainable) buffer set from the result of
    linear_fit_atomic_energy_magnetic() before training.

    Args:
        degree: Maximum Chebyshev polynomial degree. The basis has ``degree+1``
            functions T_0 … T_degree. Controls the :class:`ChebyshevBasis`.
        m_cut: Magnitude cutoff for Chebyshev normalization (r_min=0, r_max=m_cut).
            A 0-D tensor (shared by all species) or a per-species ``(max_Z+1,)`` tensor
            indexed by atomic number (aligned with ``W``).
        W: Fitted coefficient tensor of shape ``(max_Z+1, degree+1)``.
           W[z, n] is the weight for species z and basis function T_n.
        squared: If True, expand in ``(|m| / m_cut)^2``, which is smooth at ``m = 0``.
            Must match the ``squared`` setting of the fit that produced ``W``.
    """

    def __init__(self, degree: int, m_cut: Tensor, W: Tensor, squared: bool = False):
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
        self.squared = squared
        # Expanding |m|^2 over [0, m_cut^2] is the same as expanding (|m|/m_cut)^2
        # over [0, 1].
        self.basis = ChebyshevBasis(degree=degree, r_max=m_cut**2 if squared else m_cut)

    def forward(self, magmom_magnitude: Tensor, atomic_number: Tensor) -> Tensor:
        """
        Args:
            magmom_magnitude: Per-atom magnetic moment magnitude ||m_i||. Shape (n_atoms,).
            atomic_number: Atomic number of each atom. Shape (n_atoms,). Also selects
                the per-species cutoff when ``m_cut`` is a per-species tensor.

        Returns:
            Per-atom one-body energy. Shape (n_atoms,).
        """
        x = magmom_magnitude**2 if self.squared else magmom_magnitude
        T = self.basis(x, idx=atomic_number)  # (n_atoms, degree+1)

        return (self.W[atomic_number] * T).sum(-1)


class AtomicTensor(nn.Module):
    """Get a tensor output for each atom in a configuration.

    For a model with multiple layers, the atomic feats of all layers are passed to this
    module. This module then: linearly maps them (via the channel dim) to get the atomic
    natural tensors.

    Note, this module does not use `atomic_selector` to select a subset of atoms. If
    needed, it should be done before passing the atomic features to this module.

    Args:
        num_layers: Number of layers in the main model.
        in_features: Size of the input features, namely the channel dimension F.
        hidden_features: Size of the features for the hidden layers of MLP to process
            the scalar atom feats of the last layer. If a list, it provides the hidden
            layer sizes of the MLP. If an integer, it is interpreted as the number of
            hidden layers, and the hidden layer sizes are set to in_features.
            If the output has no rank-0 natural tensor, this argument is ignored.
        output_signature: A dictionary {l: n_l} that specifies the natural tensor
            components to output for each atomic configuration. The key `l` gives
            the rank of the natural tensor, and the value `n_l` gives the number of
            rank-l natural tensor to output. For example, a dielectric tensor is a
            symmetric rank-2 tensor, which can be decomposed as 1 rank-0  and 1 rank-2
            natural tensors. To model the dielectric tensor, the output_signature
            should be {0: 1, 1: 1, 2: 1}. As another example, the elastic tensor is a
            rank-4 tensor, which can be decomposed as 2 rank-0, 2 rank-2, and 1 rank-4
            natural tensors. To model the elastic tensor, the output_signature should
            be {0: 2, 2: 2, 4: 1}.
        num_atom_types: Number of atomic types.
        target_shift: A dictionary {l: shift} that specifies the shift to apply to
            the output of the model before computing the loss. Used together with
            target_scale.
        target_scale: A dictionary {l: scale} that specifies the scale to apply to
            the output of the model before computing the loss. Used together with
            target_shift. y = scale*z + shift, where z is the output of the
            network, and y is the predicted target.
        element_bias: If True, a separate bias is learned for each atomic type and
            added to the scalar part of the model.
        num_atom_feats: Number of atomic features to expect in the forward pass. If
            None, it is set to `num_layers`, indicating that the atomic features of
            all layers are passed to this module.
    """

    def __init__(
        self,
        num_layers: int,
        in_features: int,
        hidden_features: list[int] | int,
        output_signature: dict[int, int],
        num_atom_types: int,
        target_shift: dict[int, Tensor] = None,
        target_scale: dict[int, Tensor] = None,
        element_bias: bool = True,
        num_atom_feats: int = None,
        use_layer_norm: bool = True,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.output_signature = output_signature
        self.num_atom_types = num_atom_types

        self.num_atom_feats = (
            num_atom_feats if num_atom_feats is not None else num_layers
        )

        # Layer norm (nonlinearity) for the last layer
        if use_layer_norm:
            self.layer_norm = LayerNorm(
                dim=in_features,
                slice_sizes=[3**l for l in range(max(output_signature.keys()) + 1)],
            )
        else:
            self.register_buffer("layer_norm", None)

        self.kernel = nn.ModuleDict()
        self.slice = dict()

        for l, n in output_signature.items():
            start = (3**l - 1) // 2
            end = (3 ** (l + 1) - 1) // 2
            self.slice[l] = slice(start, end)

            if target_scale is not None:
                scale = target_scale[l]
            else:
                scale = None

            if l == 0:
                if target_shift is not None:
                    shift = target_shift[l]
                else:
                    shift = None

                layer = _AtomicScalar(
                    num_layers=num_layers,
                    in_features=in_features,
                    hidden_features=hidden_features,
                    out_features=n,
                    num_atom_types=num_atom_types,
                    atomic_shift=shift,
                    atomic_scale=scale,
                    element_bias=element_bias,
                    num_atom_feats=num_atom_feats,
                )
            else:
                layer = _AtomicTensor(
                    num_layers=num_layers,
                    in_features=in_features,
                    out_features=n,
                    num_atom_types=num_atom_types,
                    atomic_scale=scale,
                    num_atom_feats=num_atom_feats,
                )

            self.kernel[str(l)] = layer

    def forward(self, atom_feats: list[Tensor], atom_type: Tensor) -> dict[int, Tensor]:
        """
        Args:
            atom_feats: list of atomic features, each of shape (n_atoms, F, T),
                where `F` is the channel dimension, and `T` is the tensor dimension.
            atom_type: The atomic type of each atom. Shape (n_atoms,).

        Returns:
            Dictionary of natural tensors for each atom. {l: T}, where `l` is the rank
            of the natural tensor, and `T` is the tensor. T has a shape of
            (n_atoms, n_l, 3**l), where `n_l` is the number of rank-l natural tensors.
            See `output_signature`.
        """
        assert len(atom_feats) == self.num_atom_feats, "Incorrect number of atom feats."

        # Select sector 0 (even / time-even) from the Nz axis.
        # atom_feats[i]: (Na, Nz, F, T) → (Na, F, T)
        new_atom_feats = [x[:, 0, :, :] for x in atom_feats]

        # Apply layer norm to the last layer's atomic feats
        if self.layer_norm is not None:
            new_atom_feats[-1] = self.layer_norm(new_atom_feats[-1])

        output = {}
        for l, s in self.slice.items():
            data = [x[..., s] for x in new_atom_feats]
            fn = self.kernel[str(l)]
            output[l] = fn(data, atom_type)

        return output


class StructureTensor(nn.Module):
    """Get a tensor output for each configuration.

    For a model with multiple layers, the atomic feats of all layers are passed to this
    module. This module then
    1. selects the corresponding natural tensors,
    2. linearly maps them (via the channel dim) to get the atomic natural tensors,
    3. Pool (sum/mean) the atomic natural tensors to get the configuration tensor.


    Args:
        num_layers: Number of layers in the main model.
        in_features: Size of the input features, namely the channel dimension F.
        hidden_features: Size of the features for the hidden layers of MLP to process
            the scalar atom feats of the last layer. If a list, it provides the hidden
            layer sizes of the MLP. If an integer, it is interpreted as the number of
            hidden layers, and the hidden layer sizes are set to in_features.
            If the output has no rank-0 natural tensor, this argument is ignored.
        output_signature: A dictionary {l: n_l} that specifies the natural tensor
            components to output for each atomic configuration. The key `l` gives
            the rank of the natural tensor, and the value `n_l` gives the number of
            rank-l natural tensor to output. For example, a dielectric tensor is a
            symmetric rank-2 tensor, which can be decomposed as 1 rank-0  and 1 rank-2
            natural tensors. To model the dielectric tensor, the output_signature
            should be {0: 1, 1: 1, 2: 1}. As another example, the elastic tensor is a
            rank-4 tensor, which can be decomposed as 2 rank-0, 2 rank-2, and 1 rank-4
            natural tensors. To model the elastic tensor, the output_signature should
        num_atom_types: Number of atomic types.
        target_shift: A dictionary {l: shift} that specifies the shift to apply to
            the output of the model before computing the loss. Used together with
            target_scale.
        target_scale: A dictionary {l: scale} that specifies the scale to apply to
            the output of the model before computing the loss. Used together with
            target_shift. y = scale*z + shift, where z is the output of the
            network, and y is the predicted target.
            be {0: 2, 2: 2, 4: 1}.
        element_bias: If True, a separate bias is learned for each atomic type and
            added to the scalar part of the model.
        num_atom_feats: Number of atomic features to expect in the forward pass. If
            None, it is set to `num_layers`, indicating that the atomic features of
            all layers are passed to this module.
        reduce: Reduction method to use for pooling the atomic natural tensors to
            get the configuration tensor. Can be "mean" or "sum".

    """

    def __init__(
        self,
        num_layers: int,
        in_features: int,
        hidden_features: list[int] | int,
        output_signature: dict[int, int],
        num_atom_types: int,
        target_shift: dict[int, Tensor] = None,
        target_scale: dict[int, Tensor] = None,
        element_bias: bool = True,
        num_atom_feats: int = None,
        use_layer_norm: bool = True,
        reduce: str = "mean",
    ):
        super().__init__()

        self.reduce = reduce

        # Note, all structure tensors we consider are extensive properties, so we do
        # shift and scale at the structure level instead of the atomic level.
        self.atomic_tensor_model = AtomicTensor(
            num_layers=num_layers,
            in_features=in_features,
            hidden_features=hidden_features,
            output_signature=output_signature,
            num_atom_types=num_atom_types,
            target_shift=None,
            target_scale=None,
            element_bias=element_bias,
            num_atom_feats=num_atom_feats,
            use_layer_norm=use_layer_norm,
        )

        if target_shift is not None:
            self.target_shift = BufferDict({str(k): v for k, v in target_shift.items()})
        else:
            self.target_shift = None

        if target_scale is not None:
            self.target_scale = BufferDict({str(k): v for k, v in target_scale.items()})
        else:
            self.target_scale = None

    def forward(
        self,
        atom_feats: list[Tensor],
        atom_type: Tensor,
        num_atoms: Tensor,
        batch: Tensor = None,
    ) -> dict[int, Tensor]:
        """
        Args:
            atom_feats: list of atomic features, each of shape (n_atoms, F, T),
                where `F` is the channel dimension, and `T` is the tensor dimension.
            atom_type: The atomic type of each atom. Shape (n_atoms,).
            num_atoms: The number of atoms in each atomic configuration.
                Shape (n_config,)
            batch: Tensor of shape (n_atoms,) that identifies the configuration each
                atom belongs to. If None, it is inferred from `num_atoms`.
        Returns:
            Dictionary of natural tensors for each atomic configuration.
            {l: T}, where `l` is the rank of the natural tensor, and `T` is the tensor.
            T has a shape of (n_config, n_l, 3**l), where `n_l` is the number of rank-l
            natural tensors. See `output_signature`.
        """

        # Atomic tensor for each layer; {l: (n_atoms, n_l, 3**l)}
        atom_out = self.atomic_tensor_model(atom_feats, atom_type)

        # Gather to get output for each configuration; {l: (n_config, n_l, 3**l)
        if batch is None:
            batch = torch.repeat_interleave(num_atoms)

        conf_out = {
            l: scatter(x, batch, reduce=self.reduce, dim=0, dim_size=num_atoms.shape[0])
            for l, x in atom_out.items()
        }

        # Shift and scale at the configuration level
        if self.target_scale is not None:
            for l, scale in self.target_scale.items():
                conf_out[int(l)] = conf_out[int(l)] * scale

        if self.target_shift is not None:
            for l, shift in self.target_shift.items():
                conf_out[int(l)] = conf_out[int(l)] + shift

        return conf_out


class _AtomicScalar(nn.Module):
    def __init__(
        self,
        num_layers: int,
        in_features: int,
        hidden_features: list[int] | int,
        out_features: int,
        num_atom_types: int,
        atomic_shift: Tensor = None,
        atomic_scale: Tensor = None,
        element_bias: bool = True,
        num_atom_feats: int = None,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.out_features = out_features
        self.num_atom_types = num_atom_types

        self.num_atom_feats = (
            num_atom_feats if num_atom_feats is not None else num_layers
        )

        self.layers = nn.ModuleList()

        for i in range(self.num_atom_feats):
            # Linear mapping for atom features in early layers
            if i < self.num_atom_feats - 1:
                self.layers.append(nn.Linear(in_features, out_features))

            # MLP for atom features in the last layer
            else:
                if isinstance(hidden_features, int):
                    hidden_features = [in_features for _ in range(hidden_features)]
                self.layers.append(
                    MLP(
                        in_features, out_features, hidden_features, out_activation=False
                    )
                )

        self.register_buffer("atomic_shift", atomic_shift)
        self.register_buffer("atomic_scale", atomic_scale)

        # Register a separate bias for each atomic type
        if element_bias:
            self.element_bias = nn.Parameter(torch.zeros(num_atom_types))
        else:
            self.register_parameter("element_bias", None)

    def forward(self, atom_feats: list[Tensor], atom_type: Tensor) -> Tensor:
        """
        Args:
            atom_feats: list of atomic features, each of shape (n_atoms, F, 1).
                The Nz axis has already been stripped by the caller (AtomicTensor).
            atom_type: The atomic type of each atom. Shape (n_atoms,).

        Returns:
            Shape (n_atoms, out_features, 1).
        """
        assert len(atom_feats) == self.num_atom_feats, "Incorrect number of atom feats."

        V = 0
        for i, fn in enumerate(self.layers):
            # atom_feats[i]: (Na, out_features, 1)
            # fn(af): (Na, out_features) → (Na, out_features, 1)
            V += fn(atom_feats[i].squeeze(-1)).unsqueeze(-1)

        # TODO, allow the per species scale and shift?
        # Shift and scale the output
        if self.atomic_scale is not None:
            if self.atomic_scale.ndim == 0:
                V *= self.atomic_scale
            else:
                V *= self.atomic_scale[atom_type]

        if self.atomic_shift is not None:
            if self.atomic_shift.ndim == 0:
                V += self.atomic_shift
            else:
                V += self.atomic_shift[atom_type]

        # Bias for each atomic type
        if self.element_bias is not None:
            V += self.element_bias[atom_type].view(-1, 1, 1)  # (Na,) → (Na, 1, 1)

        return V


class _AtomicTensor(nn.Module):
    def __init__(
        self,
        num_layers: int,
        in_features: int,
        out_features: int,
        num_atom_types: int,
        atomic_scale: Tensor = None,
        num_atom_feats: int = None,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.in_features = in_features
        self.out_features = out_features
        self.num_atom_types = num_atom_types

        self.num_atom_feats = (
            num_atom_feats if num_atom_feats is not None else num_layers
        )

        self.layers = nn.ModuleList()

        for i in range(self.num_atom_feats):
            # Linear mapping for atom features in early layers
            if i < self.num_atom_feats - 1:
                self.layers.append(LinearMap(in_features, out_features))

            # TODO, we can do a nonlinear layer and then this linear Map for this?
            # Linear mapping for atom features in the last layer
            else:
                self.layers.append(LinearMap(in_features, out_features))

        self.register_buffer("atomic_scale", atomic_scale)

    def forward(self, atom_feats: list[Tensor], atom_type: Tensor) -> Tensor:
        """
        Args:
            atom_feats: list of atomic features, each of shape (n_atoms, Nz, F, T).
            atom_type: The atomic type of each atom. Shape (n_atoms,).

        Returns:
            Shape (n_atoms, Nz, out_features, T).
        """
        assert len(atom_feats) == self.num_atom_feats, "Incorrect number of atom feats."

        V = 0
        for i, fn in enumerate(self.layers):
            V += fn(atom_feats[i])  # shape (n_atoms, Nz, out_features, 3**l)

        # TODO, allow the per species scale and shift?
        # Shift and scale the output
        if self.atomic_scale is not None:
            if self.atomic_scale.ndim == 0:
                V *= self.atomic_scale
            else:
                V *= self.atomic_scale[atom_type]

        return V
