"""Linear map and linear combination modules for equivariant feature tensors."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class LinearCombination(nn.Module):
    """
    Linear combination of tensors.

    Given a tensor of shape (..., P, F, t), this module computes the linear combination
    along the dimension P, but separately for each F dimension, resulting in a tensor
    of shape (..., F, t).

    Args:
        in_features: P
        const_features: F
    """

    def __init__(self, in_features: int, const_features: int):
        super().__init__()
        self.in_features = in_features
        self.const_features = const_features

        self.weight = nn.Parameter(torch.empty(in_features, const_features))
        self.reset_parameters()

    def reset_parameters(self):
        """
        https://github.com/pytorch/pytorch/blob/e3ca7346ce37d756903c06e69850bdff135b6009/torch/nn/modules/linear.py#L109
        """
        # We don't directly use nn.init.kaiming_uniform_ since in self.weight,
        # the in_features is not the last dimension
        k = 1 / self.in_features**0.5
        nn.init.uniform_(self.weight, -k, k)

    def forward(self, input: Tensor) -> Tensor:
        """
        Args:
            input: tensor of shape (..., P, F, t)

        Returns:
            tensor of shape (..., F, t)
        """

        return torch.einsum("pf, ...pft -> ...ft", self.weight, input)

    def path_weight(self, atom_type: Tensor | None = None) -> Tensor:
        """Return the path-combination weight for fusing into a larger einsum.

        Lets optimized call sites (e.g. :mod:`product.py`) read the weight in
        its native layout without touching :attr:`weight` directly.

        Args:
            atom_type: Not used; accepted only for a uniform interface with
                :class:`LinearCombination2`, since the weight is species-shared.

        Returns:
            Weight tensor of shape ``(P, F)``.

        Note:
            Callers (e.g. :mod:`product.py`) fuse this weight into a hand-written
            einsum and depend on both the exact shape and the axis order
            ``(P, F)``. Be careful to update those call sites if you change the
            returned layout when refactoring.
        """
        return self.weight

    def __repr__(self):
        return f"LinearCombination(in_features={self.in_features}, const_features={self.const_features})"


class LinearCombination2(nn.Module):
    """Species-conditioned linear combination of tensors.

    Given path tensors of shape ``(..., P, F, t)``, this module stores a
    separate path-mixing weight ``W_zpu`` for each species ``z`` and channel
    ``u``. The weights are scalar path weights; they do not map channels.

    Args:
        in_features: Number of paths ``P``.
        const_features: Channel dimension ``F``.
        num_atom_types: Number of species.
    """

    def __init__(self, in_features: int, const_features: int, num_atom_types: int):
        super().__init__()
        self.in_features = in_features
        self.const_features = const_features
        self.num_atom_types = num_atom_types

        self.weight = nn.Parameter(
            torch.empty(num_atom_types, in_features, const_features)
        )
        self.reset_parameters()

    def reset_parameters(self):
        k = 1 / self.in_features**0.5
        nn.init.uniform_(self.weight, -k, k)

    def forward(self, input: Tensor, atom_type: Tensor) -> Tensor:
        """Apply the species-conditioned path combination.

        Args:
            input: Tensor of shape ``(..., P, F, t)``.
            atom_type: Consecutive species indices matching the leading atom
                dimension of ``input``.

        Returns:
            Tensor of shape ``(..., F, t)``.
        """
        if atom_type is None:
            raise ValueError("atom_type is required for LinearCombination2.")

        weight = self.weight[atom_type]

        return torch.einsum("...pf, ...pft -> ...ft", weight, input)

    def path_weight(self, atom_type: Tensor) -> Tensor:
        """Return per-atom path-combination weights for fusing into an einsum.

        Args:
            atom_type: Consecutive species indices, shape ``(N,)``.

        Returns:
            Weight tensor of shape ``(N, P, F)`` (``N == len(atom_type)``): the
            per-species weights gathered for each atom.

        Note:
            Callers (e.g. :mod:`product.py`) fuse this weight into a hand-written
            einsum and depend on both the exact shape and the axis order
            ``(N, P, F)``. Be careful to update those call sites if you change
            the returned layout when refactoring.
        """
        return self.weight[atom_type]

    def __repr__(self):
        return (
            f"LinearCombination2(in_features={self.in_features}, "
            f"const_features={self.const_features}, "
            f"num_atom_types={self.num_atom_types})"
        )


class SlicedLinearCombination(nn.Module):
    """
    Sliced linear combination of tensors.

    Given a tensor of shape (..., P, F, t), this module computes the linear combination
    along the dimension P, resulting in a tensor of shape (..., F, t).

    Unlike LinearCombination, where a single weight matrix is used for the entire tensor,
    here separate weight matrices are used for each slice across the t dimension.
    """

    def __init__(self, in_features: int, const_features: int, slice_sizes: list[int]):
        super().__init__()
        self.in_features = in_features
        self.const_features = const_features
        self.slice_sizes = slice_sizes

        self.num_slices = len(slice_sizes)
        # Separate weights for each slice
        self.weight = nn.Parameter(
            torch.empty(self.num_slices, in_features, const_features)
        )

        # Mapping from t index to slice index
        weight_map = torch.repeat_interleave(torch.tensor(slice_sizes))
        self.register_buffer("weight_map", weight_map, persistent=False)

        self.reset_parameters()

    def reset_parameters(self):
        k = 1 / self.in_features**0.5
        nn.init.uniform_(self.weight, -k, k)

    def forward(self, input: Tensor) -> Tensor:
        """
        Args:
            input: tensor of shape (..., P, F, t)

        Returns:
            tensor of shape (..., F, t)
        """
        # Expand weights to (t, P, F)
        W_full = self.weight[self.weight_map]

        # (t, p, f) * (..., p, f, t) -> (..., f, t)
        # We use einsum to handle the shared t dimension correctly.
        return torch.einsum("tpf, ...pft -> ...ft", W_full, input)

    def weights_for_index(self, p: int, atom_type: Tensor | None = None) -> Tensor:
        """Return the combination weight for input index ``p``, expanded over ``t``.

        Exposes the per-slice weight for a single input index in the layout
        fused call sites need (e.g. :class:`~carnet.legacy.hyper_moment.HyperMoment`),
        so they do not read :attr:`weight` / :attr:`weight_map` directly. Useful
        when the linear combination is applied incrementally (one input index at
        a time) rather than all at once via :meth:`forward`.

        Args:
            p: Input index into the ``P`` (``in_features``) dimension.
            atom_type: Not used; accepted only for a uniform interface with
                :class:`SlicedLinearCombination2`, since the weight is
                species-shared.

        Returns:
            Weight tensor of shape ``(t, F)``.

        Note:
            Callers fuse this weight into a hand-written einsum and depend on
            both the exact shape and the axis order ``(t, F)``. Be careful to
            update those call sites if you change the returned layout.
        """
        # self.weight: (num_slices, P, F); pick input index p and expand the
        # slice dimension across t via weight_map -> (t, F).
        return self.weight[self.weight_map, p, :]

    def __repr__(self):
        return (
            f"SlicedLinearCombination(in_features={self.in_features}, "
            f"const_features={self.const_features}, "
            f"slice_sizes={self.slice_sizes})"
        )


class SlicedLinearCombination2(nn.Module):
    """Species-conditioned sliced linear combination of tensors.

    The species-conditioned counterpart of :class:`SlicedLinearCombination`:
    given a tensor of shape ``(..., P, F, t)``, it combines along ``P`` using a
    separate weight matrix per slice across ``t``, but each species ``z`` has
    its own independent weights. The weights are scalar combination weights;
    they do not map channels.

    Args:
        in_features: Number of inputs ``P`` to combine.
        const_features: Channel dimension ``F``.
        slice_sizes: Size of each slice along ``t``; ``sum(slice_sizes) == t``.
        num_atom_types: Number of species ``S``.
    """

    def __init__(
        self,
        in_features: int,
        const_features: int,
        slice_sizes: list[int],
        num_atom_types: int,
    ):
        super().__init__()
        self.in_features = in_features
        self.const_features = const_features
        self.slice_sizes = slice_sizes
        self.num_atom_types = num_atom_types

        self.num_slices = len(slice_sizes)
        # Separate weights for each species and each slice.
        self.weight = nn.Parameter(
            torch.empty(num_atom_types, self.num_slices, in_features, const_features)
        )

        # Mapping from t index to slice index.
        weight_map = torch.repeat_interleave(torch.tensor(slice_sizes))
        self.register_buffer("weight_map", weight_map, persistent=False)

        self.reset_parameters()

    def reset_parameters(self):
        k = 1 / self.in_features**0.5
        nn.init.uniform_(self.weight, -k, k)

    def forward(self, input: Tensor, atom_type: Tensor) -> Tensor:
        """
        Args:
            input: Tensor of shape ``(..., P, F, t)``.
            atom_type: Consecutive species indices matching the leading
                dimensions of ``input``.

        Returns:
            Tensor of shape ``(..., F, t)``.
        """
        # Pick per-atom weights (..., num_slices, P, F), then expand the slice
        # dimension to t -> (..., t, P, F).
        W_full = self.weight[atom_type][..., self.weight_map, :, :]

        return torch.einsum("...tpf, ...pft -> ...ft", W_full, input)

    def weights_for_index(self, p: int, atom_type: Tensor) -> Tensor:
        """Return per-atom combination weights for input index ``p``, expanded over ``t``.

        Args:
            p: Input index into the ``P`` (``in_features``) dimension.
            atom_type: Consecutive species indices matching the leading atom
                dimensions of the input.

        Returns:
            Weight tensor of shape ``(N, t, F)``.

        Note:
            Callers fuse this weight into a hand-written einsum and depend on
            both the exact shape and the axis order ``(N, t, F)``. Be careful to
            update those call sites if you change the returned layout.
        """
        # self.weight: (S, num_slices, P, F); gather per atom, pick input index
        # p, and expand the slice dimension across t -> (N, t, F).
        return self.weight[atom_type][:, self.weight_map, p, :]

    def __repr__(self):
        return (
            f"SlicedLinearCombination2(in_features={self.in_features}, "
            f"const_features={self.const_features}, "
            f"slice_sizes={self.slice_sizes}, "
            f"num_atom_types={self.num_atom_types})"
        )


class LinearMap(nn.Module):
    """
    Linear map of tensors.

    Given a tensor of shape (..., Nz, F, t), this module computes the linear map of the
    tensor along the F dimension, and returns a tensor of shape (..., Nz, F', t).

    Args:
        in_features: F
        out_features: F'
        bias: whether to add bias. If True, bias is added to the even Z2 sector
            (Nz=0) at the scalar position (T=0) only, preserving equivariance.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features, in_features))

        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        """
        The same as Linear in pytorch.
        https://github.com/pytorch/pytorch/blob/e3ca7346ce37d756903c06e69850bdff135b6009/torch/nn/modules/linear.py#l109
        """
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input: Tensor) -> Tensor:
        """
        Args:
            input: tensor of shape (..., Nz, F, t)

        Returns:
            tensor of shape (..., Nz, F', t)
        """
        # matmul broadcasts (F', F) over all leading dims including Nz:
        # (F', F) @ (..., Nz, F, t) -> (..., Nz, F', t)
        out = torch.matmul(self.weight, input)

        if self.bias is not None:
            # bias is an invariant constant (even/time-even) → add to
            # even Z2 sector (Nz=0), scalar position (T=0) only.
            out[..., 0, :, 0] = out[..., 0, :, 0] + self.bias

        return out

    def __repr__(self):
        return (
            f"LinearMap(in_features={self.in_features}, "
            f"out_features={self.out_features}, bias={self.bias is not None})"
        )


class LinearMap2(nn.Module):
    """
    Linear map of tensors.

    Similar to LinearMap, but the weight matrix is different for atoms of different
    species.

    Args:
        in_features: F, number of input features.
        out_features: F', number of output features.
        num_atom_types: number of distinct atom species.
        bias: whether to add bias. If True, bias is added to the even Z2 sector
            (Nz=0) at the scalar position (T=0) only, preserving equivariance.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_atom_types: int,
        bias: bool = False,
    ):

        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_atom_types = num_atom_types

        self.weight = nn.Parameter(
            torch.empty(num_atom_types, out_features, in_features)
        )

        if bias:
            self.bias = nn.Parameter(torch.empty(num_atom_types, out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        # init each of one of num_atom_types (dim 0) is the same as init them together
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        if self.bias is not None:
            bound = 1 / math.sqrt(self.in_features)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input: Tensor, atom_type: Tensor) -> Tensor:
        """
        Args:
            input: shape (N, Nz, F, t), where Nz is the Z2 symmetry sector dim,
                and F is the in_features.
            atom_type: shape (N,)

        Returns:
            shape (N, Nz, F', t), where F' is the out_features.
        """
        # Use each atom's matrix once across all sectors and components.
        # Broadcasting the matrix over sectors would copy N * Nz * F' * F values.
        n, sectors, channels, components = input.shape
        weight = self.weight[atom_type]
        if sectors == 1 or n == 0:
            out = weight[:, None] @ input
        else:
            columns = input.transpose(1, 2).reshape(n, channels, sectors * components)
            out = torch.bmm(weight, columns)
            out = out.reshape(n, self.out_features, sectors, components).transpose(1, 2)

        if self.bias is not None:
            b = self.bias[atom_type]  # (N, out_features)
            # bias is an invariant constant (even parity / time-even) → add to
            # even Z2 sector (Nz=0), scalar position (T=0) only.
            out[..., 0, :, 0] = out[..., 0, :, 0] + b

        return out


class LinearMap3(nn.Module):
    """Species-conditioned linear map via input/output channel modulation.

    The per-species weight is

        W_FF'z = s_F'z * W_FF' * s_Fz

    where ``W_FF'`` is shared across species, ``s_Fz`` rescales the input
    channels, and ``s_F'z`` rescales the output channels. Each species can
    independently up- or down-weight individual channels of the shared map.
    This is the ``species_scale`` mode for ``atomic_moment_weight_mode`` /
    ``residual_weight_mode`` — strictly more expressive than ``species_none``
    while staying much cheaper than ``species_full`` (no per-species ``F×F'``
    matrix).

    Both ``s_Fz`` and ``s_F'z`` are initialized to ones, so at initialization
    this module is equivalent to :class:`LinearMap` with the same shared
    weight.

    Args:
        in_features: Input channel dimension ``F``.
        out_features: Output channel dimension ``F'``.
        num_atom_types: Number of species ``S``.
        bias: Whether to add a per-species bias. If True, bias is added to the
            even Z2 sector (Nz=0) at the scalar position (T=0) only, preserving
            equivariance.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_atom_types: int,
        bias: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_atom_types = num_atom_types

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.scale_in = nn.Parameter(torch.empty(num_atom_types, in_features))
        self.scale_out = nn.Parameter(torch.empty(num_atom_types, out_features))

        if bias:
            self.bias = nn.Parameter(torch.empty(num_atom_types, out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.ones_(self.scale_in)
        nn.init.ones_(self.scale_out)

        if self.bias is not None:
            bound = 1 / math.sqrt(self.in_features)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input: Tensor, atom_type: Tensor) -> Tensor:
        """Apply the species-conditioned map.

        Args:
            input: Tensor of shape ``(N, Nz, F, t)``.
            atom_type: Tensor of shape ``(N,)`` with species indices.

        Returns:
            Tensor of shape ``(N, Nz, F', t)``.
        """
        # Embedding looks up the same species rows as table[atom_type]. Its
        # backward efficiently sums gradients from atoms sharing a species.
        s_in = F.embedding(atom_type, self.scale_in)[:, None, :, None]  # (N, 1, F, 1)
        s_out = F.embedding(atom_type, self.scale_out)[
            :, None, :, None
        ]  # (N, 1, F', 1)

        # (F', F) @ (N, Nz, F, t) -> (N, Nz, F', t); matmul broadcasts.
        out = torch.matmul(self.weight, input * s_in)
        out.mul_(s_out)

        if self.bias is not None:
            b = F.embedding(atom_type, self.bias)  # (N, F')
            # Invariant bias → even Z2 sector (Nz=0), scalar position (T=0) only.
            out[..., 0, :, 0] = out[..., 0, :, 0] + b

        return out


class LinearMap4(nn.Module):
    """Species-conditioned linear map via low-rank correction.

    The per-species weight is

        W_FF'z = W_FF' + U_F'nz * V_nFz

    where ``W_FF'`` is shared across species and ``U_F'nz @ V_nFz`` is a
    per-species rank-``n`` correction (``U_F'nz`` has shape ``(F', n)``,
    ``V_nFz`` has shape ``(n, F)``). This is the ``species_lowrank_<n>`` mode
    for ``atomic_moment_weight_mode`` / ``residual_weight_mode``: each species
    deviates from the shared baseline through a low-rank update, at far fewer
    parameters than ``species_full`` (cost grows as ``2·S·F·n`` rather than
    ``S·F·F'``).

    ``U_F'nz`` is zero-initialized and ``V_nFz`` is Kaiming-initialized
    (standard LoRA convention). At initialization, ``U @ V = 0`` so the module
    is equivalent to :class:`LinearMap` with the same shared weight, while
    keeping gradients nonzero on the first backward pass so the per-species
    correction can start learning.

    Args:
        in_features: Input channel dimension ``F``.
        out_features: Output channel dimension ``F'``.
        num_atom_types: Number of species ``S``.
        rank: Rank ``n`` of the per-species correction.
        bias: Whether to add a per-species bias. If True, bias is added to the
            even Z2 sector (Nz=0) at the scalar position (T=0) only, preserving
            equivariance.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_atom_types: int,
        rank: int,
        bias: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_atom_types = num_atom_types
        self.rank = rank

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.U = nn.Parameter(torch.empty(num_atom_types, out_features, rank))
        self.V = nn.Parameter(torch.empty(num_atom_types, rank, in_features))

        if bias:
            self.bias = nn.Parameter(torch.empty(num_atom_types, out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        # LoRA-style init: U=0 makes the per-species correction U @ V vanish so
        # forward starts at W_shared, while V Kaiming-init keeps Vx nonzero so
        # dL/dU is nonzero on the first backward and the (U, V) pair bootstraps.
        # Zero-init on BOTH would be a stuck fixed point (dL/dU = dL/dV = 0).
        nn.init.zeros_(self.U)
        nn.init.kaiming_uniform_(self.V, a=math.sqrt(5))

        if self.bias is not None:
            bound = 1 / math.sqrt(self.in_features)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input: Tensor, atom_type: Tensor) -> Tensor:
        """Apply the species-conditioned map.

        Args:
            input: Tensor of shape ``(N, Nz, F, t)``.
            atom_type: Tensor of shape ``(N,)`` with species indices.

        Returns:
            Tensor of shape ``(N, Nz, F', t)``.
        """
        # (F', F) @ (N, Nz, F, t) -> (N, Nz, F', t).
        out = torch.matmul(self.weight, input)
        # (N, 1, rank, F) @ (N, Nz, F, t) -> (N, Nz, rank, t); then
        # (N, 1, F', rank) @ (N, Nz, rank, t) -> (N, Nz, F', t).
        V = self.V[atom_type][:, None]
        U = self.U[atom_type][:, None]
        out = out + U @ (V @ input)

        if self.bias is not None:
            b = self.bias[atom_type]  # (N, F')
            # Invariant bias → even Z2 sector (Nz=0), scalar position (T=0) only.
            out[..., 0, :, 0] = out[..., 0, :, 0] + b

        return out


class SlicedLinearMap(nn.Module):
    """
    Sliced linear map of tensors.

    Given a tensor of shape (..., F, T), this module computes the linear map of the
    tensor along the F (last but one) dimension to a tensor of shape (..., F', T).

    Unlike LinearMap, where a single weight matrix is used for the entire tensor, here
    separate weight matrices are used for each slice across the T dimension.

    Args:
        bias: whether to add bias. If True, the bias is only added to the first slice,
            which should be a scalar (size 1); otherwise, an error is raised.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        slice_sizes: list[int],
        bias: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.slice_sizes = slice_sizes
        self.bias = bias

        self.num_slices = len(slice_sizes)
        # Separate weights for each slice
        self.weight = nn.Parameter(
            torch.empty(self.num_slices, out_features, in_features)
        )

        # Bias only for the first slice, which should be a scalar (size 1)
        if bias:
            if slice_sizes[0] != 1 or any(s == 1 for s in slice_sizes[1:]):
                raise ValueError(
                    f"Bias can only be added if the first slice is a scalar (size 1) "
                    f"and it is the only scalar. Got slice_sizes {slice_sizes}."
                )
            self.bias_param = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias_param", None)

        # Mapping from T index to slice index
        weight_map = torch.repeat_interleave(torch.tensor(slice_sizes))
        self.register_buffer("weight_map", weight_map, persistent=False)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias_param is not None:
            fan_in = self.in_features
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias_param, -bound, bound)

    def forward(self, input: Tensor, atom_type: Tensor | None = None) -> Tensor:
        """
        Args:
            input: tensor of shape (..., Nz, F, T)
            atom_type: Accepted for a uniform interface with the species-
                conditioned variants (``SlicedLinearMap2/3/4``); ignored here
                since this map is species-shared.

        Returns:
            tensor of shape (..., Nz, F', T)
        """
        del atom_type  # uniform interface; species-shared map ignores it

        # Expand weights to (T, out_F, in_F)
        W_full = self.weight[self.weight_map]

        # (T, out_F, in_F) * (..., in_F, T) -> (..., out_F, T)
        # We use einsum to handle the shared T dimension correctly.
        out = torch.einsum("tif, ...ft -> ...it", W_full, input)

        if self.bias_param is not None:
            # bias_param is an invariant constant (even parity / time-even).
            # Add to even Z2 sector (Nz=0, dim -3), scalar position (T=0, dim -1) only.
            out[..., 0, :, 0] = out[..., 0, :, 0] + self.bias_param

        return out


class _SlicedLinearMapSpeciesBase(nn.Module):
    """Base class for sliced species-conditioned linear maps.

    Subclasses set :attr:`_per_slice_cls` to one of :class:`LinearMap2`,
    :class:`LinearMap3`, or :class:`LinearMap4`, and may pass extra
    constructor kwargs through ``**per_slice_kwargs``. The base handles
    slicing along the last (T) dimension, the per-slice ``ModuleList``, bias
    routing (only the scalar size-1 slice carries bias), and concatenation in
    :meth:`forward`. Input is ``(..., Nz, F, T)`` and output is
    ``(..., Nz, F', T)`` — the Nz axis is forwarded by the per-slice module.

    Args:
        in_features: Input channel dimension ``F``.
        out_features: Output channel dimension ``F'``.
        slice_sizes: Sizes of the slices along the ``T`` dimension. If
            ``bias=True``, the first slice must be size 1.
        num_atom_types: Number of species ``S``.
        bias: Whether to add a per-species bias on the scalar slice.
        **per_slice_kwargs: Extra kwargs forwarded to ``_per_slice_cls``.
    """

    _per_slice_cls: type = None  # subclasses override

    def __init__(
        self,
        in_features: int,
        out_features: int,
        slice_sizes: list[int],
        num_atom_types: int,
        bias: bool = True,
        **per_slice_kwargs,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.slice_sizes = slice_sizes
        self.bias = bias
        self.num_atom_types = num_atom_types

        self.slices: list[slice] = []
        self.linear = nn.ModuleList()
        start = 0
        for size in slice_sizes:
            end = start + size
            self.slices.append(slice(start, end))
            start = end

            self.linear.append(
                self._per_slice_cls(
                    in_features=in_features,
                    out_features=out_features,
                    num_atom_types=num_atom_types,
                    bias=bool(bias and size == 1),
                    **per_slice_kwargs,
                )
            )

    def forward(self, input: Tensor, atom_type: Tensor) -> Tensor:
        """Apply the sliced species-conditioned map.

        Args:
            input: Tensor of shape ``(..., Nz, F, T)``.
            atom_type: Tensor of shape ``(N,)``.

        Returns:
            Tensor of shape ``(..., Nz, F', T)``.
        """
        parts = [
            layer(input[..., s], atom_type)
            for layer, s in zip(self.linear, self.slices)
        ]

        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)


class SlicedLinearMap2(_SlicedLinearMapSpeciesBase):
    """Sliced species-conditioned linear map with a separate dense weight per species.

    Wraps one :class:`LinearMap2` per tensor-rank slice along the ``T``
    dimension; each species ``z`` has its own dense weight ``W_FF'z`` per
    slice. This is the sliced version used by the ``species_full`` mode.

    Bias is only added to the scalar (size 1) slice. See
    :class:`_SlicedLinearMapSpeciesBase` for constructor arguments.
    """

    _per_slice_cls = LinearMap2


class SlicedLinearMap3(_SlicedLinearMapSpeciesBase):
    """Sliced species-conditioned linear map using input/output modulation.

    Wraps one :class:`LinearMap3` per tensor-rank slice along the ``T``
    dimension; each slice uses

        W_FF'z = s_F'z * W_FF' * s_Fz

    with its own shared ``W_FF'`` and per-species scaling vectors. This is the
    sliced version used by the ``species_scale`` mode.

    Bias is only added to the scalar (size 1) slice. See
    :class:`_SlicedLinearMapSpeciesBase` for constructor arguments.
    """

    _per_slice_cls = LinearMap3


class SlicedLinearMap4(_SlicedLinearMapSpeciesBase):
    """Sliced species-conditioned linear map using low-rank correction.

    Wraps one :class:`LinearMap4` per tensor-rank slice along the ``T``
    dimension; each slice uses

        W_FF'z = W_FF' + U_F'nz * V_nFz

    with its own shared ``W_FF'`` and per-species rank-``n`` correction. This
    is the sliced version used by the ``species_lowrank_<n>`` mode.

    Bias is only added to the scalar (size 1) slice.

    Args:
        in_features: Input channel dimension ``F``.
        out_features: Output channel dimension ``F'``.
        slice_sizes: Sizes of the slices along the ``T`` dimension. If
            ``bias=True``, the first slice must be size 1.
        num_atom_types: Number of species ``S``.
        rank: Rank ``n`` of the per-species correction.
        bias: Whether to add a per-species bias on the scalar slice.
    """

    _per_slice_cls = LinearMap4

    def __init__(
        self,
        in_features: int,
        out_features: int,
        slice_sizes: list[int],
        num_atom_types: int,
        rank: int,
        bias: bool = True,
    ):
        super().__init__(
            in_features=in_features,
            out_features=out_features,
            slice_sizes=slice_sizes,
            num_atom_types=num_atom_types,
            bias=bias,
            rank=rank,
        )
