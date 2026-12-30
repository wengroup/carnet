"""ALCHEMI neighbor lists for a single moving structure."""

import numpy as np
import torch
from natto.ops import WeightRows
from nvalchemiops.torch.neighbors import neighbor_list
from nvalchemiops.torch.neighbors.neighbor_utils import NeighborOverflowError
from nvalchemiops.torch.neighbors.rebuild_detection import neighbor_list_needs_rebuild
from torch_geometric.data import Data

from carnet.module.reciprocal import ReciprocalEdges


class AlchemiNeighbors:
    """Build directed CarNet edges from full or half ALCHEMI lists.

    Args:
        cutoff: Physical cutoff in angstroms.
        skin: Extra distance in angstroms for reusing a candidate list.
            Zero rebuilds on every call. With a positive skin the model
            suppresses pairs beyond the physical cutoff.
        reciprocal: Share one radial row between opposite edge directions.
        device: Torch device on which to build the graph.
    """

    def __init__(self, cutoff, skin, reciprocal, device):
        self.cutoff = cutoff
        self.skin = skin
        if self.skin < 0:
            raise ValueError("skin must be nonnegative.")
        self.reciprocal = reciprocal
        self.device = device
        self.capacity = None
        self.reference = None

    def graph(
        self,
        positions: np.ndarray,
        cell: np.ndarray,
        pbc: np.ndarray,
        dtype: torch.dtype,
    ):
        """Return graph geometry and the optional reciprocal map for this frame.

        Args:
            positions: Cartesian coordinates in angstroms, shape (N, 3).
            cell: Lattice vectors in rows, shape (3, 3), in angstroms. Use a
                zero matrix for a nonperiodic structure without a cell.
            pbc: Three boolean flags for periodic directions.
            dtype: Floating-point dtype of the potential.

        Returns:
            Graph data and reciprocal indices on the selected device.
        """
        volume = bool(cell.any())
        if not volume:
            if pbc.any():
                raise ValueError("Periodic axes require a supplied cell.")
            cell = np.eye(3)
        elif not np.isfinite(cell).all() or np.linalg.det(cell) <= 0:
            raise ValueError(
                "A supplied cell must have a finite, positive determinant."
            )

        # Match matscipy's double precision for topology, even for FP32 models.
        pos = torch.tensor(positions, device=self.device, dtype=torch.float64)
        lattice = torch.tensor(cell, device=self.device, dtype=torch.float64)
        if self._needs_rebuild(pos, cell, pbc):
            topology = self._build_topology(pos, lattice, pbc, dtype)
            if self.skin:
                self.topology = topology
                self.reference = pos
                self.cell = cell.copy()
                self.pbc = pbc.copy()
        else:
            topology = self.topology

        edges, shifts, reciprocal = topology
        data = Data(
            pos=pos.to(dtype),
            cell=lattice.to(dtype),
            edge_index=edges,
            shift_vector=shifts,
            num_atoms=torch.tensor([len(positions)], device=self.device),
            has_input_volume=volume,
        )

        return data, reciprocal

    def _needs_rebuild(self, pos, cell, pbc):
        # Use raw displacements so wrapping an atom also refreshes its image shifts.
        return (
            not self.skin
            or self.reference is None
            or self.reference.shape != pos.shape
            or not np.array_equal(self.cell, cell)
            or not np.array_equal(self.pbc, pbc)
            or neighbor_list_needs_rebuild(self.reference, pos, self.skin / 2)
        )

    def _build_topology(self, pos, lattice, pbc, dtype):
        # Keep all candidates. The radial cutoff is applied by the potential.
        edges, shifts = self._build(pos, lattice, pbc)
        reciprocal = None
        if self.reciprocal:
            # Each image (i, j, S) has reverse (j, i, -S), including i == j.
            n = edges.shape[1]
            rows = torch.arange(n, device=self.device)
            reciprocal = ReciprocalEdges(rows, WeightRows(rows.repeat(2), n), rows + n)
            edges = torch.cat((edges, edges.flip(0)), dim=1)
            shifts = torch.cat((shifts, -shifts))

        return edges.long(), shifts.to(dtype), reciprocal

    def _build(self, pos, lattice, pbc):
        options = dict(
            cutoff=self.cutoff + self.skin,
            method="cell_list",
            half_fill=self.reciprocal,
            return_neighbor_list=True,
        )
        if pbc.any():
            options.update(cell=lattice, pbc=torch.tensor(pbc, device=self.device))
        try:
            result = neighbor_list(pos, max_neighbors=self.capacity, **options)
        except NeighborOverflowError as overflow:
            self.capacity = overflow.num_neighbors
            result = neighbor_list(pos, max_neighbors=self.capacity, **options)
        edges = result[0]
        if pbc.any():
            return edges, result[2]

        return edges, edges.new_zeros((edges.shape[1], 3))
