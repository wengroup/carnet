"""Reusable radial rows for a physical, periodically repeated neighbor graph."""

from dataclasses import dataclass

import numpy as np
import torch
from natto.ops import WeightRows
from torch import Tensor


@dataclass(frozen=True)
class ReciprocalEdges:
    """Radial row indices for a particular directed edge ordering.

    Build once with from_graph and rebuild whenever connectivity, image shifts,
    or edge order changes. Sharing preserves position and strain derivatives.
    Omit this metadata when differentiating independent directed displacements.
    """

    representative_edge: Tensor
    weight_rows: WeightRows
    reverse_edge: Tensor

    @classmethod
    def from_graph(cls, edge_idx: Tensor, image_shifts: Tensor) -> "ReciprocalEdges":
        """Prepare one radial row per reciprocal pair of periodic edges.

        Args:
            edge_idx: Integer endpoints of shape (2, E), using batch-wide atom IDs.
            image_shifts: Integer lattice translations of shape (E, 3).

        Returns:
            Metadata on the edge index device, with one row per physical bond.
        """
        pairs, rows = cls.graph_indices(edge_idx, image_shifts)
        representatives, reverse = pairs.unbind()

        return cls(representatives, WeightRows(rows, pairs.size(1)), reverse).to(
            edge_idx.device
        )

    @staticmethod
    def graph_indices(edge_idx: Tensor, image_shifts: Tensor) -> tuple[Tensor, Tensor]:
        """Return CPU edge pairs and the radial row of each directed edge.

        Raises:
            ValueError: If an edge lacks a unique reverse with opposite image shift.
        """
        if edge_idx.ndim != 2 or edge_idx.shape[0] != 2:
            raise ValueError("edge_idx must have shape (2, E)")
        if image_shifts.shape != (edge_idx.shape[1], 3):
            raise ValueError("image_shifts must have shape (E, 3)")
        i, j = edge_idx.detach().cpu().numpy()
        shifts = image_shifts.detach().cpu().numpy()
        if i.dtype.kind not in "iu" or shifts.dtype.kind != "i":
            raise ValueError("integer atom indices and signed integer shifts required")
        keys = np.column_stack((i, j, shifts)).astype(np.int64, copy=False)
        opposite = keys[:, [1, 0, 2, 3, 4]].copy()
        opposite[:, 2:] *= -1
        # Sort both orientations together. Only unique entries with unique
        # opposites define a physical bond.
        _, inverse, counts = np.unique(
            np.concatenate((keys, opposite)),
            axis=0,
            return_inverse=True,
            return_counts=True,
        )
        direct, reverse = np.split(inverse.reshape(-1), 2)
        ids = np.arange(len(i))
        lookup = np.full(len(counts), -1, dtype=np.int64)
        lookup[direct] = ids
        partner = lookup[reverse]
        paired = (counts[direct] == 2) & (partner >= 0) & (direct != reverse)
        first = ids[paired & (ids < partner)]
        if 2 * len(first) != len(ids):
            raise ValueError(
                "Reciprocal sharing requires a unique reverse for every edge."
            )
        pairs = torch.from_numpy(np.stack((first, partner[first])))
        rows = pairs.new_empty(len(ids))
        rows[pairs] = torch.arange(len(first))

        return pairs, rows

    def two_pass_message(self, op, features, harmonics, weights, edge_idx):
        """Accumulate the representative and reverse messages from directed inputs.

        Args:
            op: A directed message tensor product.
            features: Per-atom sender features.
            harmonics: Harmonics in the original directed edge order.
            weights: Radial weights in pair order, shared by both passes.
            edge_idx: Directed receiver and sender indices, shape (2, E).

        Returns:
            Summed messages per receiver.
        """

        receiver, sender = edge_idx.index_select(1, self.representative_edge).unbind()

        def accumulate(edges, sender, receiver):
            return op(
                features,
                harmonics.index_select(0, edges),
                weights,
                sender,
                receiver,
                len(features),
            )

        return accumulate(self.representative_edge, sender, receiver) + accumulate(
            self.reverse_edge, receiver, sender
        )

    def to(
        self, device: torch.device | str, non_blocking: bool = False
    ) -> "ReciprocalEdges":
        """Move graph indices to the device used for message passing."""
        return ReciprocalEdges(
            self.representative_edge.to(device, non_blocking=non_blocking),
            self.weight_rows.to(device),
            self.reverse_edge.to(device, non_blocking=non_blocking),
        )
