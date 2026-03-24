r"""
Product of natural tensors.

This module provides the most optimized implementation of the tensor product
between two feature tensors. It is a faster version of `product1.py` and
`product2.py`.

The optimization is achieved by:
1. Pre-combining the transformation matrices H for all paths that lead to the
   same output rank l3 into a single "super-tensor" H_combined_l3.
2. Integrating the kernel weights directly into the `torch.einsum` call.

This allows the entire contribution to rank l3 from all paths to be computed
with a single `torch.einsum` call without materializing intermediate tensors
with an explicit path dimension, significantly reducing operational overhead
and peak memory usage.
"""

from pathlib import Path
from typing import Optional

import torch
from torch import Tensor, nn

from carnet.core.generate_H import load_H_tensor_and_rule
from carnet.module.linear import LinearCombination
from carnet.module.utils import BufferList, check_rank, get_paths


class TensorProduct(nn.Module):
    r"""
    Tensor product of two feature tensors.

    z_L3 = x_L1 \otimes y_L2

    Multiple paths l1, l2 -> l3 can lead to the same l3, and these paths are linearly
    combined to get the output tensor of rank l3.


    A feature tensor is a collection of natural tensors with rank 0, 1, and up to L.
    It has the shape (..., F, T), where ... can be any batching dimensions, `F` is the
    number of features (channels) and `T = \sum_{l=0}^L 3**l= (3**(L+1)-1)/2` is the
    tensor dimension. The tensor dimension combines all elements of the natural tensors
    up to rank L.

    In other words, the innermost dim `T` of a feature tensor looks like:
    X_0, X_1^0, X_1^1, X_1^2, X_2^00, X_2^01, X_2^02, X_2^10, X_2^11, X_2^12, X_2^20, X_2^21, X_2^22, ...
    where subscripts denote the rank of the natural tensor and superscripts denote the
    index of the element.

    The innermost dim `T` can be sliced to get the natural tensors of rank l:
    x_l = x[..., [3**l-1]//2 : [3**(l+1)-1]//2]

    This class optimizes the forward pass by batching all paths for each output rank
    l3 into a single einsum operation.
    """

    def __init__(
        self,
        F: int,
        L1: int,
        L2: int,
        L3: int | list[int] = None,
        normalize: str = "unity",
        path_mode: str = "full",
        path_polar_only: bool = False,
        level: int = None,
        for_atomic_moment: bool = False,
    ):
        """
        Args:
            F: number of features (channel dimension) in the input feature tensors.
            L1: maximum rank of the natural tensor in the first input feature tensor.
            L2: maximum rank of the natural tensor in the second input feature tensor.
            L3: rank of the output feature tensor.
                If int, it is the maximum allowed rank of the natural tensor in the
                output feature tensor. Then the output feature tensor will consist of
                natural tensors of rank 0, 1, ..., L3.
                If a tuple or list, only natural tensors of ranks in the tuple will be
                included in the output feature tensor.
                If None, the output feature tensor will consist of natural tensors of
                rank up to the maximum rank of the input feature tensors, namely
                0, 1, ..., max(L1, L2).
            normalize: normalization method for the output tensor. Options are:
                `unity` or `none`. See `carnet.core.tp.tp_even`.
            path_mode: mode to construct the paths from L1 and L2 to L3. Options are:
                `full`, `camp`, or `lite`. See `carnet.module.utils.get_paths`.
            level: If path_mode is `level`, this is the maximum level of the paths.
            for_atomic_moment: If False, this is for a general tensor product,
                which is simply a wrapper around the tp_even and tp_odd functions.
                When it is True, it is used in the context of atomic moments,
                Z= RXY, where X is of shape (..., F, T1) and Y is of shape (..., T2),
                and R is an additional weight tensor of shape (..., P, F).
        """
        super().__init__()
        self.L1 = L1
        self.L2 = L2
        self.L3 = check_rank(L1, L2, L3)
        self.normalize = normalize
        self.path_mode = path_mode
        self.for_atomic_moment = for_atomic_moment

        # Set default value for level
        if path_mode == "level" and level is None:
            level = max(L1, L2)

        self.paths = get_paths(
            self.L1,
            self.L2,
            self.L3,
            path_mode,
            level=level,
            polar_only=path_polar_only,
            l2_even_parity=False,
            downward=False,
        )

        # Kernel parameters for linear combination of paths to each l3
        # Each (l1, l2, l3) has its own kernel parameters
        self.kernels = nn.ModuleList()

        H_data = self._get_H_tensor_and_rule()

        for l3 in self.L3:
            paths_l3 = self.paths[l3]
            if len(paths_l3) == 1:
                # If only one path, no need to do a linear combination.
                # None as a placeholder, but never used below in forward()
                self.kernels.append(None)
            else:
                self.kernels.append(LinearCombination(len(paths_l3), F))

        T1 = (3 ** (L1 + 1) - 1) // 2
        T2 = (3 ** (L2 + 1) - 1) // 2

        # Precompute indices for slicing weight tensor R if provided as a tensor
        self._l3_path_slices = []
        start_idx = 0
        for l3 in self.L3:
            num_paths = len(self.paths[l3])
            self._l3_path_slices.append(slice(start_idx, start_idx + num_paths))
            start_idx += num_paths

        # Combine H matrices for all paths of each l3
        H_combined = []
        for l3 in self.L3:
            paths_l3 = self.paths[l3]
            num_paths = len(paths_l3)

            # Combined H tensor for all paths of this l3
            # Shape: (Np, 3^l3, T1, T2)
            H_combined_l3 = torch.zeros(num_paths, 3**l3, T1, T2)
            for j, (l1, l2, _) in enumerate(paths_l3):
                H = H_data[f"{l1}-{l2}-{l3}-{normalize}"]["H"]
                start1, end1 = (3**l1 - 1) // 2, (3 ** (l1 + 1) - 1) // 2
                start2, end2 = (3**l2 - 1) // 2, (3 ** (l2 + 1) - 1) // 2
                H_combined_l3[j, :, start1:end1, start2:end2] = H
            H_combined.append(H_combined_l3)
        self.H_combined = BufferList(H_combined)

    def forward(self, x: Tensor, y: Tensor, R: Optional[Tensor] = None) -> Tensor:
        """
        Evaluate the tensor product of two feature tensors:
        z_l3 = R_l1l2l3 x_l1 \otimes y_l2

        Args:
            x: Feature tensor of maximum rank L1. Shape (..., F, T1),
                where T1 = \sum_{l1} 3**l1.
            y: Feature tensor of maximum rank L2.
                If `for_atomic_moment=False`: shape (..., F, T2).
                If `for_atomic_moment=True`: shape (..., T2) — polyadics shared across
                all Nd discrete-symmetry sectors.
            R: additional parameters to be multiplied with the tensor product. If None,
                the tensor product is evaluated without additional parameters.
                If Tensor, it has shape (..., P, F) where P is the total number of paths.
                The shape of R should be (..., F) for each path.

        Returns:
            z: Output feature tensor, whose ranks are determined the input L3.
                If `for_atomic_moment=False`: shape (..., F, T3).
                If `for_atomic_moment=True`: shape (..., Nd, F, T3), where Nd is the
                discrete-symmetry channel of x.
        """
        if self.for_atomic_moment:
            assert R is not None, "Weights are needed for atomic moment, but R is None"

        z = []
        for idx, l3 in enumerate(self.L3):
            H_combined_l3 = self.H_combined[idx]
            kernel = self.kernels[idx]

            if self.for_atomic_moment:
                # R is a Tensor of shape (..., P, F)
                # Slice it to get (..., Np, F)
                W_l3 = R[..., self._l3_path_slices[idx], :]

                # Combine path weights in R and linear combination weights in kernel
                if kernel is not None:
                    W_l3 = W_l3 * kernel.get_weights()

                # H_combined_l3: (Np, 3^l3, T1, T2)
                # W_l3: (..., Np, F)
                # x: (..., Nd, F, T1)
                # y: (..., T2)
                # Result z_l3: (..., Nd, F, 3^l3)
                z_l3 = torch.einsum(
                    "pabc, ...pF, ...dFb, ...c -> ...dFa", H_combined_l3, W_l3, x, y
                )
            else:
                # Standard tensor product
                if kernel is not None:
                    # Multi-path: use kernel weights in einsum to reduce over p

                    # H_combined_l3: (Np, 3^l3, T1, T2)
                    # kernel.weight: (Np, F)
                    # x: (..., F, T1)
                    # y: (..., F, T2)
                    # Result z_l3: (..., F, 3^l3)
                    z_l3 = torch.einsum(
                        "pabc, pF, ...Fb, ...Fc -> ...Fa",
                        H_combined_l3,
                        kernel.get_weights(),
                        x,
                        y,
                    )
                else:
                    # Single-path: kernel is None, use first slice of H_combined_l3

                    # H_combined_l3[0]: (3^l3, T1, T2)
                    # x: (..., F, T1)
                    # y: (..., F, T2)
                    # Result z_l3: (..., F, 3^l3)
                    z_l3 = torch.einsum(
                        "abc, ...Fb, ...Fc -> ...Fa", H_combined_l3[0], x, y
                    )

            z.append(z_l3)

        # Combine all l3 ranks in the last dim
        z = torch.cat(z, dim=-1)  # (..., F, T3)

        return z

    @classmethod
    def _get_H_tensor_and_rule(cls) -> dict:
        """Load the pre-computed H tensors."""
        filename = Path(__file__).parent.parent / "core" / "H_tensor_and_rule.json.gz"
        return load_H_tensor_and_rule(filename, mode="flatten")
