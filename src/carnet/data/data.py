"""
PyG data point to represent an atomic configuration.
"""

from typing import Optional, Union

import numpy as np
import torch
from pymatgen.core import Structure
from torch import Tensor
from torch_geometric.data import Data

from carnet._dtype import DTYPE_BOOL, DTYPE_INT, TORCH_FLOATS, TORCH_INTS
from carnet.data.neighbor import get_neigh


class Config(Data):
    """
    Base class of a graph data point (be it a molecule or a crystal).

    Args:
        pos: (num_atoms, 3) array of atomic positions.
        atomic_number: (num_atoms,) array of atomic numbers.
        cell: (3, 3) array of lattice vectors.
        edge_index: (2, num_edges) array of edge indices, where the first row is the
            source node index and the second row is the target node index.
        shift_vector: (num_edges, 3) array of shift vectors. The number of cell
            boundaries crossed by the bond between atom i and j. The distance vector
            between atom j and atom i is given by:
             `edge_vector = pos[j] - pos[i] + shift_vector.dot(cell)`.
        edge_vector: (num_edges, 3) array of distance vectors.
        magmom_format: Source representation (scalar, vector, x, y, z). Omit for already prepared inputs.
        magmom: Signed moments (N,) or Cartesian moments (N, 3), in atom order.
        x: input to the model, e.g. initial node features.
        y: reference value for the output of the model, such as energy and forces.
        num_neigh: (num_atoms,) array of the number of neighbors for each atom.
        kwargs: extra property of a data point, e.g. prediction output such as energy
            and forces.

    Notes:
        To use PyG ``InMemoryDataset`` and ``Batch``, all arguments of `Data` should
        be keyword arguments. This is because in collate()
        (see https://github.com/pyg-team/pytorch_geometric/blob/74245f3a680c1f6fd1944623e47d9e677b43e827/torch_geometric/data/collate.py#L14)
         something like `out = cls()` (cls is the subclassed Data class) is used.
        We see that a `Data` class is instantiated without passing arguments.
        For this class, we use ``*`` to distinguish them in the initializer. Arguments
        before ``*`` are necessary (although a default None is provided); arguments
        after it are optional.
    """

    def __init__(
        self,
        pos: np.ndarray = None,
        atomic_number: np.ndarray = None,
        cell: np.ndarray = None,
        edge_index: np.ndarray = None,
        shift_vector: np.ndarray = None,
        edge_vector: np.ndarray = None,
        x: dict[str, np.ndarray] = None,
        y: dict[str, np.ndarray] = None,
        num_neigh: Optional[np.ndarray] = None,
        geometry_dtype: torch.dtype | None = None,
        *,
        magmom: np.ndarray | Tensor | None = None,
        magmom_format: str | None = None,
        **kwargs,
    ):
        ## Should not do the following check, because PyG will create an empty data by
        ## passing None in batching.
        # for name, v in [
        #     ("pos", pos),
        #     ("edge_index", edge_index),
        #     ("shift_vector", shift_vector),
        #     ("x", x),
        #     ("y", y),
        # ]:
        #     if v is None:
        #         raise ValueError(f"None is not allowed for input {name}.")

        DTYPE = geometry_dtype or torch.get_default_dtype()

        # convert to tensors
        if pos is not None:
            pos = torch.as_tensor(pos, dtype=DTYPE)
            if pos.shape[1] != 3:
                raise ValueError(
                    f"Expect `poss` to be of shape (num_atoms, 3), got {pos.shape}."
                )

            num_atoms = torch.tensor([pos.shape[0]])
        else:
            num_atoms = None

        if magmom is not None:
            magmom = magnetic_tensor(magmom, magmom_format, len(pos), dtype=DTYPE)

        if atomic_number is not None:
            atomic_number = torch.as_tensor(atomic_number, dtype=DTYPE_INT)

        if cell is not None:
            cell = torch.as_tensor(cell, dtype=DTYPE)
            if cell.shape != (3, 3):
                raise ValueError(
                    f"Expect `cell` to be of shape (3, 3), got {cell.shape}."
                )

        if edge_index is not None:
            edge_index = torch.as_tensor(edge_index, dtype=DTYPE_INT)
            if edge_index.shape[0] != 2:
                raise ValueError(
                    f"Expect `edge_index` to be of shape (2, num_edges), got "
                    f"{edge_index.shape}."
                )
            num_edges = edge_index.shape[1]
        else:
            num_edges = None

        # Tensor-property models request fixed edge vectors. Potentials rebuild
        # them from positions and image shifts for force and stress derivatives.
        if shift_vector is not None:
            shift_vector = torch.tensor(shift_vector, dtype=DTYPE)
            if shift_vector.shape[0] != num_edges:
                raise ValueError(
                    f"Expect `shift_vector` to be of shape (num_edges, 3), got "
                    f"{shift_vector.shape}."
                )

        if edge_vector is not None:
            edge_vector = torch.tensor(edge_vector, dtype=DTYPE)
            if edge_vector.shape[0] != num_edges:
                raise ValueError(
                    f"Expect `edge_vector` to be of shape (num_edges, 3), got "
                    f"{edge_vector.shape}."
                )

        if num_neigh is not None:
            num_neigh = torch.as_tensor(num_neigh, dtype=DTYPE_INT)
            if len(num_neigh) != len(pos):
                raise ValueError(
                    f"Expect `num_neigh` to be of length {len(pos)}, got "
                    f"{len(num_neigh)}."
                )

        # convert input and output to tensors
        if x is not None:
            tensor_x = {}
            for k, v in x.items():
                v_out = self._convert_to_tensor(v)
                if v_out is None:
                    raise ValueError(
                        f"Only accepts np.ndarray or torch.Tensor. `{k}` of x is of "
                        f"type `{type(v)}`."
                    )
                tensor_x[k] = v_out
            self._check_tensor_shape(tensor_x, name="x")
        else:
            tensor_x = None

        if y is not None:
            tensor_y = {}
            for k, v in y.items():
                v_out = self._convert_to_tensor(v)
                if v_out is None:
                    raise ValueError(
                        f"Only accepts np.ndarray or torch.Tensor. `{k}` of y is of "
                        f"type `{type(v)}`."
                    )
                tensor_y[k] = v_out
            self._check_tensor_shape(tensor_y, name="y")
        else:
            tensor_y = None

        # convert kwargs to tensor
        tensor_kwargs = {}
        for k, v in kwargs.items():
            v_out = self._convert_to_tensor(v)
            if v_out is None:
                raise ValueError(
                    f"Only accepts np.ndarray or torch.Tensor. kwarg `{k}` is of type "
                    f" `{type(v)}`."
                )
            tensor_kwargs[k] = v_out
        self._check_tensor_shape(tensor_kwargs, name="kwargs")

        super().__init__(
            pos=pos,
            magmom=magmom,
            atomic_number=atomic_number,
            cell=cell,
            edge_index=edge_index,
            shift_vector=shift_vector,
            edge_vector=edge_vector,
            x=tensor_x,
            y=tensor_y,
            num_atoms=num_atoms,
            num_nodes=num_atoms,
            num_neigh=num_neigh,
            **tensor_kwargs,
        )

    def __inc__(self, key, value, *args, **kwargs):
        if key == "radial_row":
            return self.reciprocal_index.size(1)
        if key == "reciprocal_index":
            return self.edge_index.size(1)

        return super().__inc__(key, value, *args, **kwargs)

    # def tensor_property_to_dict(self):
    #     """
    #     Convert all tensor properties to a dict.
    #     """
    #     d = self.to_dict()
    #
    #     out = {}
    #     for k, v in d.items():
    #         if isinstance(v, Tensor):
    #             out[k] = v
    #         elif isinstance(v, dict):
    #             out.update(v)
    #
    #     return out

    @staticmethod
    def _check_tensor_shape(d, name: str):
        """
        Check to be at least 1D tensors.

        The input can be a dictionary, and the dictionary can be nested.
        """
        if isinstance(d, dict):
            for k, v in d.items():
                Config._check_tensor_shape(v, name=f"{name}.{k}")
        else:
            assert isinstance(d, Tensor), (
                f"Expect `{name}` to be a tensor, got `{type(d)}`."
            )

            assert len(d.shape) >= 1, (
                f"Expect `{name}` to be a tensor at least 1D, got shape `{d.shape}`."
            )

    @staticmethod
    def _convert_to_tensor(x):
        """Convert a numpy array or torch tensor to a torch tensor.

        The value can be given in a dictionary, and the dictionary can be nested.

        If cannot convert, return None.
        """
        DTYPE = torch.get_default_dtype()

        if isinstance(x, dict):
            return {k: Config._convert_to_tensor(v) for k, v in x.items()}

        elif isinstance(x, np.ndarray):
            if np.issubdtype(x.dtype, np.floating):
                return torch.as_tensor(x, dtype=DTYPE)
            elif np.issubdtype(x.dtype, np.integer):
                return torch.as_tensor(x, dtype=DTYPE_INT)
            elif x.dtype == bool:
                return torch.as_tensor(x, dtype=DTYPE_BOOL)
            else:
                return None

        elif isinstance(x, Tensor):
            if x.dtype in TORCH_FLOATS:
                return torch.as_tensor(x, dtype=DTYPE)
            elif x.dtype in TORCH_INTS:
                return torch.as_tensor(x, dtype=DTYPE_INT)
            elif x.dtype == torch.bool:
                return torch.as_tensor(x, dtype=DTYPE_BOOL)
            else:
                return None

        else:
            return None

    @classmethod
    def from_points(
        cls,
        pos: np.ndarray,
        atomic_number: np.ndarray,
        pbc: bool | tuple[bool, bool, bool] | None,
        cell: np.ndarray | None,
        r_cut: float,
        x: dict[str, np.ndarray],
        y: dict[str, np.ndarray],
        *,
        magmom: np.ndarray | Tensor | None = None,
        magmom_format: str | None = None,
        include_edge_vector: bool = False,
        geometry_dtype: torch.dtype | None = None,
        **kwargs,
    ):
        """Build a neighbor graph and record whether the input defines a volume.

        Args:
            pos: Cartesian coordinates of shape (N, 3).
            atomic_number: Atomic numbers in coordinate order.
            pbc: One or three periodic boundary flags. None means nonperiodic.
            cell: Lattice vectors as rows. A missing or zero nonperiodic cell
                is stored as an identity matrix with has_input_volume set to false.
            r_cut: Neighbor cutoff in the same length units as pos.
            magmom_format: Source representation or Cartesian component to extract.
            magmom: Per-atom signed scalars or Cartesian vectors, in coordinate order.
            x: Optional input features.
            y: Optional target tensors.
            include_edge_vector: Store Cartesian edge displacements on the graph.
            geometry_dtype: Floating-point dtype for geometry; defaults to the PyTorch default dtype.
            **kwargs: Additional graph tensors.

        Returns:
            A graph with cell, has_input_volume, and periodic image shifts.

        Raises:
            ValueError: If the boundary flags or cell vectors are invalid.
        """
        pbc_flags = np.asarray(False if pbc is None else pbc)
        if pbc_flags.dtype != np.bool_ or pbc_flags.shape not in ((), (3,)):
            raise ValueError("pbc must be one or three booleans.")
        pbc_flags = np.broadcast_to(pbc_flags, (3,))

        if cell is not None:
            cell = np.asarray(cell)
            if cell.shape != (3, 3) or not np.isfinite(cell).all():
                raise ValueError("Expected a finite 3x3 cell.")
        if cell is None or not np.any(cell):
            if pbc_flags.any():
                raise ValueError("Periodic axes require a supplied cell.")
            cell = np.eye(3)
            has_input_volume = torch.tensor([False])
        else:
            volume = torch.linalg.det(
                torch.as_tensor(cell, dtype=geometry_dtype or torch.get_default_dtype())
            )
            if not torch.isfinite(volume) or volume <= 0:
                raise ValueError(
                    "A supplied cell must have a finite, positive determinant."
                )
            has_input_volume = torch.tensor([True])

        edge_index, shift_vector, edge_vector, num_neigh = get_neigh(
            coords=pos,
            r_cut=r_cut,
            pbc=pbc_flags,
            cell=cell,
            include_edge_vector=include_edge_vector,
        )

        return cls(
            pos=pos,
            magmom=magmom,
            magmom_format=magmom_format,
            atomic_number=atomic_number,
            cell=cell,
            edge_index=edge_index,
            shift_vector=shift_vector,
            edge_vector=edge_vector,
            x=x,
            y=y,
            num_neigh=num_neigh,
            geometry_dtype=geometry_dtype,
            has_input_volume=has_input_volume,
            **kwargs,
        )

    @classmethod
    def from_structure(
        cls,
        structure: Structure,
        r_cut: float,
        x: dict[str, np.ndarray],
        y: dict[str, np.ndarray],
        atomic_number: np.ndarray = None,
        pbc=(True, True, True),
        *,
        magmom: np.ndarray | Tensor | None = None,
        magmom_format: str | None = None,
        include_edge_vector: bool = False,
        geometry_dtype: torch.dtype | None = None,
        **kwargs,
    ):
        """
        Create a Config from a pymatgen structure.
        """
        return cls.from_points(
            pos=structure.cart_coords,
            atomic_number=(
                atomic_number if atomic_number is not None else structure.atomic_numbers
            ),
            pbc=pbc,
            cell=structure.lattice.matrix.copy(),
            r_cut=r_cut,
            x=x,
            y=y,
            magmom=magmom,
            magmom_format=magmom_format,
            include_edge_vector=include_edge_vector,
            geometry_dtype=geometry_dtype,
            **kwargs,
        )

    @classmethod
    def from_ase(
        cls,
        atoms,
        r_cut: float,
        *,
        magmom: np.ndarray | Tensor | None = None,
        magmom_format: str | None = None,
        include_edge_vector: bool = False,
        geometry_dtype: torch.dtype | None = None,
    ):
        """
        Create a Config from an ASE atoms object.
        """

        return cls.from_points(
            pos=atoms.get_positions(),
            atomic_number=atoms.get_atomic_numbers(),
            pbc=atoms.pbc,
            cell=atoms.cell.array.copy(),
            r_cut=r_cut,
            x={},
            y={},
            magmom=magmom,
            magmom_format=magmom_format,
            include_edge_vector=include_edge_vector,
            geometry_dtype=geometry_dtype,
        )


def magnetic_tensor(values, layout, num_atoms, *, dtype):
    """Build an atom-aligned magnetic input or force label in the requested dtype.

    Args:
        values: Per-atom magnetic values in source order.
        layout: Scalar (s or scalar), vector, or a Cartesian component (x, y, z).
            None preserves an already prepared scalar or vector input.
        num_atoms: Number of positions in the configuration.
        dtype: Floating-point dtype of the configuration.

    Returns:
        Signed scalars or Cartesian vectors in atom order.
    """
    tensor = torch.as_tensor(values, dtype=dtype)
    scalar = (num_atoms,)
    vector = (num_atoms, 3)
    if layout is None and tensor.shape in (scalar, vector):
        return tensor
    if layout in ("s", "scalar") and tensor.shape == scalar:
        return tensor
    if tensor.shape == vector:
        if layout == "vector":
            return tensor
        if layout in ("x", "y", "z"):
            return tensor[:, "xyz".index(layout)].contiguous()
    raise ValueError(
        f"Magnetic values of shape {tuple(tensor.shape)} do not match layout {layout!r} for {num_atoms} atoms."
    )


@torch.jit.script
def get_edge_vec_single(
    pos: Tensor,
    shift_vector: Tensor,
    cell: Union[Tensor, None],
    edge_index: Tensor,
):
    """Get edge vector of a single config.

    Args:
        pos: (n_atoms, 3) array of atomic positions.
        shift_vector: (n_edges, 3) array of shift vectors.
        cell: (3, 3) array of lattice vectors.
        edge_index: (2, n_edges) array of edge indices.
    """

    i_idx = edge_index[0]
    j_idx = edge_index[1]
    edge_vec = pos[j_idx] - pos[i_idx]

    if cell is not None:
        edge_vec = edge_vec + shift_vector @ cell

    return edge_vec


@torch.jit.script
def get_edge_vec_batch(
    pos: Tensor,
    shift_vector: Tensor,
    cell: Union[Tensor, None],
    edge_index: Tensor,
    batch: Tensor,
) -> Tensor:
    """
    Create edge vectors for each edge, considering periodic boundary conditions.

    Args:
        pos: (n_nodes, 3) array of atomic positions.
        shift_vector: (n_edges, 3) array of shift vectors.
        cell: (n_graph, 3, 3) array of lattice vectors.
        edge_index: (2, n_edges) array of edge indices.
        batch: (n_nodes,) array of batch indices.

    Returns:
        edge_vec: (n_edges, 3) array of distance vectors.
    """
    i_idx = edge_index[0]
    j_idx = edge_index[1]

    edge_vec = pos[j_idx] - pos[i_idx]

    if cell is not None:
        # (n_edges, 3, 3)
        expanded_cell = cell[batch[i_idx]]
        # (n_edges, 1, 3) @ (n_edges, 3, 3) -> (n_edges, 1, 3)
        pbc_shift = torch.bmm(shift_vector.unsqueeze(-2), expanded_cell).squeeze(-2)
        edge_vec = edge_vec + pbc_shift

    return edge_vec


def add_reciprocal_indices(graph: Data) -> Data:
    """Prepare one radial row per bond; require a unique reverse for every edge."""
    from carnet.module.reciprocal import ReciprocalEdges

    graph.reciprocal_index, graph.radial_row = ReciprocalEdges.graph_indices(
        graph.edge_index, graph.shift_vector.long()
    )

    return graph
