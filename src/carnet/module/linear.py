"""Linear map and linear combination modules for equivariant feature tensors."""

import math

import torch
from torch import Tensor, nn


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

    def get_weights(self) -> Tensor:
        """Return the combination weights of shape (in_features, const_features)."""
        return self.weight

    def __repr__(self):
        return f"LinearCombination(in_features={self.in_features}, const_features={self.const_features})"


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
        self.register_buffer("weight_map", weight_map)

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

    def get_in_feature_weights(self, i: int) -> Tensor:
        """
        Return the combination weights for a single in_features index, expanded
        over the full t dimension.

        This is useful when the linear combination is applied incrementally (one
        in_features index at a time) rather than all at once via forward().

        Args:
            i: 0-based index into the in_features dimension.

        Returns:
            Weights of shape (const_features, t).
        """
        # weight: (num_slices, in_features, const_features)
        # weight_map: (t,) — maps each t position to its slice index
        w = self.weight[self.weight_map, i, :]  # (t, const_features)
        return w.t()  # (const_features, t)

    def __repr__(self):
        return (
            f"SlicedLinearCombination(in_features={self.in_features}, "
            f"const_features={self.const_features}, "
            f"slice_sizes={self.slice_sizes})"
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
        # self.weight: (num_atom_types, out_features, in_features)
        # W: (N, out_features, in_features)
        W = self.weight[atom_type]

        # (N, 1, out, in) @ (N, Nz, in, t) -> (N, Nz, out, t)
        out = W[:, None] @ input

        if self.bias is not None:
            b = self.bias[atom_type]  # (N, out_features)
            # bias is an invariant constant (even parity / time-even) → add to
            # even Z2 sector (Nz=0), scalar position (T=0) only.
            out[..., 0, :, 0] = out[..., 0, :, 0] + b

        return out


class LinearMap3(nn.Module):
    """
    Linear map of tensors.

    Similar to LinearMap, but separates the weight into a feature weight and a
    per-species scalar, rather than a full species-dependent matrix as in LinearMap2.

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

        self.weight_feats = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_species = nn.Parameter(torch.empty(num_atom_types))

        if bias:
            self.bias = nn.Parameter(torch.empty(num_atom_types, out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        # init each of one of num_atom_types (dim 0) is the same as init them together
        nn.init.kaiming_uniform_(self.weight_feats, a=math.sqrt(5))
        nn.init.normal_(self.weight_species, mean=0.0, std=1.0)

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
        # (out, in) @ (N, Nz, in, t) -> (N, Nz, out, t)  — matmul broadcasts over leading dims
        out = torch.matmul(self.weight_feats, input)
        w_species = self.weight_species[atom_type]  # (N,)
        out = (
            out * w_species[:, None, None, None]
        )  # (N, 1, 1, 1) broadcasts over (N, Nz, out, t)

        if self.bias is not None:
            b = self.bias[atom_type]  # (N, out_features)
            # bias is an invariant constant (even parity / time-even) → add to
            # even Z2 sector (Nz=0), scalar position (T=0) only.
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
        self.register_buffer("weight_map", weight_map)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias_param is not None:
            fan_in = self.in_features
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias_param, -bound, bound)

    def forward(self, input: Tensor) -> Tensor:
        """
        Args:
            input: tensor of shape (..., Nz, F, T)

        Returns:
            tensor of shape (..., Nz, F', T)
        """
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


class SlicedLinearMap2(nn.Module):
    """
    Sliced linear map of tensors.

    Similar to SlicedLinearMap, but the weight matrix is different for atoms of
    different species.

    Args:
        bias: whether to add bias. If True, the bias is only added to the first slice,
            which should be a scalar (size 1); otherwise, an error is raised.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        slice_sizes: list[int],
        num_atom_types: int,
        bias: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.slice_sizes = slice_sizes
        self.bias = bias
        self.num_atom_types = num_atom_types

        self.slices = []
        self.linear = nn.ModuleList()
        start = 0
        for size in slice_sizes:
            end = start + size
            self.slices.append(slice(start, end))
            start = end

            # Apply bias for scalars
            if bias and size == 1:
                b = True
            else:
                b = False

            self.linear.append(
                LinearMap2(
                    in_features=in_features,
                    out_features=out_features,
                    num_atom_types=num_atom_types,
                    bias=b,
                )
            )

    def forward(self, input: Tensor, atom_type: Tensor) -> Tensor:
        """
        Args:
            input: tensor of shape (..., Nz, F, T)
            atom_type: shape (N,)

        Returns:
            tensor of shape (..., Nz, F', T)
        """

        out = []
        for layer, s in zip(self.linear, self.slices):
            out.append(layer(input[..., s], atom_type))
        out = torch.cat(out, dim=-1)  # Shape (..., Nz, F', T)
        return out


class SlicedLinearMap3(nn.Module):
    """
    Sliced linear map of tensors.

    Similar to SlicedLinearMap, but the weight matrix is different for atoms of
    different species.

    Args:
        bias: whether to add bias. If True, the bias is only added to the first slice,
            which should be a scalar (size 1); otherwise, an error is raised.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        slice_sizes: list[int],
        num_atom_types: int,
        bias: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.slice_sizes = slice_sizes
        self.bias = bias
        self.num_atom_types = num_atom_types

        self.slices = []
        self.linear = nn.ModuleList()
        start = 0
        for size in slice_sizes:
            end = start + size
            self.slices.append(slice(start, end))
            start = end

            # Apply bias for scalars
            if bias and size == 1:
                b = True
            else:
                b = False

            self.linear.append(
                LinearMap3(
                    in_features=in_features,
                    out_features=out_features,
                    num_atom_types=num_atom_types,
                    bias=b,
                )
            )

    def forward(self, input: Tensor, atom_type: Tensor) -> Tensor:
        """
        Args:
            input: tensor of shape (..., Nz, F, T)
            atom_type: shape (N,)

        Returns:
            tensor of shape (..., Nz, F', T)
        """

        out = []
        for layer, s in zip(self.linear, self.slices):
            out.append(layer(input[..., s], atom_type))
        out = torch.cat(out, dim=-1)  # Shape (..., Nz, F', T)
        return out
