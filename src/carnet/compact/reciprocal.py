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
        """Pair opposite periodic edges, giving unmatched edges individual rows.

        Args:
            edge_idx: Integer endpoints of shape (2, E), using batch-wide atom IDs.
            image_shifts: Integer lattice translations of shape (E, 3).

        Returns:
            Metadata on the edge index device. Paired rows precede singleton rows.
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
        # opposites can share; ambiguous duplicates retain their directed rows.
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
        reps = np.concatenate((first, ids[~paired]))
        seconds = partner[first]
        rows = np.empty(len(ids), dtype=np.int64)
        rows[reps] = np.arange(len(reps))
        rows[seconds] = np.arange(len(first))

        return cls(
            torch.as_tensor(reps),
            WeightRows(torch.as_tensor(rows), len(reps)),
            torch.as_tensor(seconds),
        ).to(edge_idx.device)

    def two_pass_message(self, op, features, harmonics, weights, edge_idx):
        """Accumulate the representative and reverse messages from directed inputs.

        Args:
            op: A directed message tensor product.
            features: Per-atom sender features.
            harmonics: Harmonics in the original directed edge order.
            weights: Radial weights in representative order, paired rows first.
            edge_idx: Directed receiver and sender indices, shape (2, E).

        Returns:
            Summed messages per receiver.
        """

        def accumulate(edges, rows):
            receiver, sender = edge_idx.index_select(1, edges).unbind()

            return op(
                features,
                harmonics.index_select(0, edges),
                rows,
                sender,
                receiver,
                len(features),
            )

        result = accumulate(self.representative_edge, weights)
        if len(self.reverse_edge):
            result = result + accumulate(
                self.reverse_edge, weights[: len(self.reverse_edge)]
            )

        return result

    def to(self, device: torch.device | str) -> "ReciprocalEdges":
        """Move graph indices to the device used for message passing."""
        return ReciprocalEdges(
            self.representative_edge.to(device),
            self.weight_rows.to(device),
            self.reverse_edge.to(device),
        )
