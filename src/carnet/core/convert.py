"""Convert Cartesian training targets using Natto's dual-basis channel ordering."""

import torch
from natto.ops import ExactBuffers, lift, selection
from torch import Tensor

from carnet.model.heads import TensorMap


class Converter(ExactBuffers):
    """Convert between physical tensors and dataset-format natural tensors.

    Each dataset block contains all Cartesian components of one weight, ordered
    by Natto multiplicity. Internally the tensor map uses retained components.

    Args:
        symmetry: Index signature such as `ij`, `ij=ji`, or `ijkl=jikl=klij`.
    """

    def __init__(self, symmetry: str):
        super().__init__()
        self.rank = len(symmetry.split("=")[0].strip())
        self.tensor_map = None
        if self.rank >= 2:
            self.tensor_map = TensorMap(
                self.rank, symmetry if "=" in symmetry else None
            )
            for weight in self.tensor_map.signature:
                if weight >= 2:
                    self.register_exact(f"lift_{weight}", lift(weight))
                    indices = selection(weight).argmax(axis=1)
                    self.register_buffer(
                        f"index_{weight}", torch.from_numpy(indices), persistent=False
                    )

    def to_natural_tensor(self, T: Tensor) -> dict[int, Tensor]:
        """Extract natural tensors in Natto channel order.

        Args:
            T: Physical tensor with any leading batch dimensions.

        Returns:
            Weight-indexed blocks with trailing dimensions (multiplicity, 3**weight).
        """
        if self.tensor_map is None:
            return {self.rank: T.unsqueeze(-2)}
        blocks = self.tensor_map.extract(T)
        for weight, values in blocks.items():
            if weight >= 2:
                blocks[weight] = values @ self.exact(f"lift_{weight}", values).T

        return blocks

    def to_ordinary_tensor(
        self, X: dict[int, Tensor], flatten_tensor_dim: bool = False
    ) -> Tensor:
        """Embed dataset-format natural tensors into a physical Cartesian tensor.

        Args:
            X: Symmetric traceless blocks as returned by `to_natural_tensor`.
            flatten_tensor_dim: Combine physical indices into one trailing axis.

        Returns:
            Physical tensor with the same leading batch dimensions as the blocks.
        """
        if self.tensor_map is None:
            return X[self.rank].squeeze(-2)
        retained = {
            weight: X[weight].index_select(-1, getattr(self, f"index_{weight}"))
            if weight >= 2
            else X[weight]
            for weight in self.tensor_map.signature
        }
        tensor = self.tensor_map.embed(retained)
        if flatten_tensor_dim:
            return tensor.flatten(start_dim=-self.rank)

        return tensor
