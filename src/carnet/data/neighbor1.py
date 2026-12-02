import numpy as np
from ase.neighborlist import primitive_neighbor_list


def get_neigh(
    coords: np.ndarray,
    r_cut: float,
    pbc: bool | tuple[bool, bool, bool] = False,
    cell: np.ndarray | None = None,
    self_interaction: bool = False,
    *,
    include_edge_vector: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """
    Create neighbor list for all points in a point cloud.

    Args:
        coords: (N, 3) array of positions, where N is the number of points.
        r_cut: cutoff distance for neighbor finding.
        pbc: Whether to use periodic boundary conditions. If a list of bools, then
            each entry corresponds to a supercell vector. If a single bool, then the
            same value is used for all supercell vectors.
        cell: (3, 3) array of supercell vectors. cell[i] is the i-th supercell vector.
            Rows along non-periodic axes are unused. May be None only when `pbc`
            is fully False.
        include_edge_vector: Request Cartesian displacements for the returned edges.
        self_interaction: If True, include the zero-shift self-edge for every atom
            (i.e. an atom is its own neighbor in the same cell, with shift_vec = 0
            and edge_vec = 0). Should be False for most applications.
            Note: an atom always interacts with its own periodic images
            (entries where i == j and shift_vec != 0); that behaviour is
            governed by `pbc` and `cell`, not by this flag.

    Returns:
        edge_index: (2, num_edges) array of edge indices. The first row contains the
            i atoms (center), and the second row contains the j atoms (neighbor).
        shift_vec: (num_edges, 3) array of shift vectors. The number of cell boundaries
            crossed by the bond between atom i and j. The distance vector between atom
            j and atom i is given by `coords[j] - coords[i] + shift_vec.dot(cell)`.
        edge_vec: (num_edges, 3) array of displacements when requested, otherwise None.
        num_neigh: (N,) array of the number of neighbors for each atom.
    """
    if isinstance(pbc, bool):
        pbc = [pbc] * 3

    if cell is None:
        if not np.any(pbc):
            cell = np.eye(3)  # dummy cell to use
        else:
            raise RuntimeError("`cell` vectors not provided")

    neighbors = primitive_neighbor_list(
        "ijSD" if include_edge_vector else "ijS",
        pbc=pbc,
        cell=cell,
        positions=coords,
        cutoff=r_cut,
        self_interaction=self_interaction,
    )
    first_idx, second_idx, shift_vec = neighbors[:3]
    edge_vec = neighbors[3] if include_edge_vector else None

    n_atoms = len(coords)
    # Number of neighbors for each atom
    num_neigh = np.bincount(first_idx, minlength=n_atoms)

    edge_index = np.vstack((first_idx, second_idx))

    return edge_index, shift_vec, edge_vec, num_neigh
