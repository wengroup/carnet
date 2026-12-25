"""Convert and preprocess Cartesian labels for structure and atomic tensor models."""

import numpy as np
import pandas as pd
import torch
from natto import compact as natto_compact
from natto import get_gram_matrices
from natto.ops import ExactBuffers, lift, metric
from pymatgen.core.elasticity.elastic import ElasticTensor
from torch import Tensor

from carnet.data.data import Config
from carnet.data.dataset import BaseDataset, optional_array
from carnet.data.species import SpeciesMap


class DatasetTensor(BaseDataset):
    """Derive Natto channels once from Cartesian labels.

    Args:
        filename: JSON structures or a processed dataset.
        target_name: Cartesian column name, or None for prediction without labels.
        target_symmetry: Cartesian index symmetry for Natto, or None for atomic scalars.
        **kwargs: Graph and storage settings passed to BaseDataset.
    """

    def __init__(self, filename, target_name, target_symmetry, **kwargs):
        self.name = target_name
        self.symmetry = target_symmetry
        self.converter = TensorConverter(target_symmetry) if target_symmetry else None
        names = [] if target_name is None else [f"{target_name}_natural"]
        if self.converter is not None:
            if target_name is not None:
                names.insert(0, target_name)
            names.extend(self._extra_targets())
        super().__init__(filename, names, **kwargs)

    @property
    def signature(self):
        """Number of natural channels at each rank."""
        return self.converter.signature if self.converter is not None else {0: 1}

    def set_species(self, species_map: SpeciesMap):
        """Keep the training species order for normalization and checkpoint export."""
        super().set_species(species_map)
        self.species = species_map.atomic_numbers_by_type.tolist()

    def read_data(self, filename: str) -> list[Config]:
        df = pd.read_json(filename, dtype={"pbc": object})

        def process_a_row(row):
            y = self._read_targets(row)

            cell = optional_array(row.get("cell"))
            pbc = optional_array(row.get("pbc"))

            data = Config.from_points(
                pos=np.asarray(row["coords"]),
                atomic_number=np.asarray(row["atomic_number"]),
                pbc=pbc,
                cell=cell,
                r_cut=self.r_cut,
                x=None,
                y=y,
                include_edge_vector=True,
            )

            return data

        configs = df.apply(process_a_row, axis=1).tolist()

        return configs

    def get_shift_and_scale_tensors(self):
        """Center scalars and use the RMS Cartesian norm for each higher rank."""
        shifts, scales = {}, {}
        for key, q in self._data.y[f"{self.name}_natural"].items():
            rank = int(key)
            if rank == 0:
                scales[0], shifts[0] = torch.std_mean(q)
            else:
                scales[rank] = self.converter.squared_norm(rank, q).mean().sqrt()

        return shifts, scales

    def _input_metadata(self):
        return {"target_symmetry": self.symmetry}


class DatasetStructureTensor(DatasetTensor):
    """Read one full Cartesian tensor per structure."""

    def _extra_targets(self):
        if self.name and self.symmetry == "ijkl=jikl=klij":
            return [f"{self.name}_voigt"]

        return []

    def _read_targets(self, row):
        if self.name is None:
            return {}

        targets = _tensor_targets(row, self.name, self.converter)
        if self.symmetry == "ijkl=jikl=klij":
            stiffness = ElasticTensor(targets[self.name][0])
            targets[f"{self.name}_voigt"] = stiffness.voigt.reshape(1, 36)

        return targets


class DatasetAtomicTensor(DatasetTensor):
    """Read one Cartesian tensor per selected atom, in structure order."""

    def _extra_targets(self):
        return ["atomic_selector"]

    def _read_targets(self, row):
        mask = _atomic_selector(row)
        targets = {"atomic_selector": mask}
        if self.name is not None:
            targets.update(_tensor_targets(row, self.name, self.converter, mask))

        return targets


class DatasetAtomicScalar(DatasetTensor):
    """Read a flat property as one rank-zero tensor per atom.

    Pass ``target_name=None`` to load only the graph inputs for prediction.
    """

    def __init__(self, filename, target_name, species_map=None, **kwargs):
        super().__init__(
            filename,
            target_name,
            target_symmetry=None,
            species_map=species_map,
            **kwargs,
        )

    def _read_targets(self, row):
        if self.name is None:
            return {}

        values = np.asarray(row[self.name], dtype=float)
        if values.shape != (len(row["atomic_number"]),):
            raise ValueError(f"{self.name} must contain one scalar per atom.")

        return {self.target_names[0]: {"0": values.reshape(-1, 1, 1)}}

    def get_shift_and_scale_tensors(self):
        """Return the per-species mean and population standard deviation at rank zero."""
        values = self._data.y[self.target_names[0]]["0"]
        types = self._data.atom_type
        shifts = values.new_zeros(len(self.species), 1, 1)
        scales = torch.ones_like(shifts)
        for species in types.unique():
            std, mean = torch.std_mean(values[types == species], correction=0)
            shifts[species] = mean
            if std > 0:
                scales[species] = std

        return {0: shifts}, {0: scales}


class TensorConverter(ExactBuffers):
    """Convert a Cartesian tensor to independent natural components and back.

    A physical rank-n target T with an intrinsic symmetry reduces to channels
    (l, p): an ICT of weight l for each multiplicity p. natto composes the
    extraction A_lp and embedding B_lp with the compact maps once, so

        q_lp = S_l A_lp T,        T = sum_lp B_lp U_l q_lp,

    without expanding each rank during conversion. The Frobenius product of targets is
    metric weighted in these coordinates, <T, T'> = sum_l sum_pq g_pq q_lp^T G_l q'_lq,
    with g the channel Gram matrix and G_l the compact metric; channel and
    component metrics are separate.

    Args:
        symmetry: Cartesian index signature, e.g. `i`, `ij`, `ij=ji` or `ijkl=jikl=klij`.
        basis: Natto channel basis, `dual` or `orthonormal`.
        axial: Reverse the inversion sign of a polar tensor of the same rank.
        time_reversal: Target character under time reversal, `even` or `odd`.

    Attributes:
        rank: Cartesian rank of the physical tensor.
        signature: Number of natural tensors at each rank.
        inversion: Inversion character shared by all natural components.
    """

    def __init__(
        self,
        symmetry: str,
        *,
        basis: str = "dual",
        axial: bool = False,
        time_reversal: str = "even",
    ):
        super().__init__()
        if time_reversal not in ("even", "odd"):
            raise ValueError("time_reversal must be 'even' or 'odd'.")
        self.rank = n = len(symmetry.split("=")[0].strip())
        self.inversion = ("even", "odd")[(n + axial) % 2]
        self.time_reversal = time_reversal
        symmetry = symmetry if "=" in symmetry else None
        extraction = natto_compact.get_compact_extraction(n, symmetry, basis)
        embedding = natto_compact.get_compact_embedding(n, symmetry, basis)
        keys = sorted(extraction)
        self.signature = {}
        for l, _ in keys:
            self.signature[l] = self.signature.get(l, 0) + 1

        for l in self.signature:
            ps = [p for ll, p in keys if ll == l]
            A = np.stack([extraction[l, p].numpy().reshape(2 * l + 1, -1) for p in ps])
            B = np.stack([embedding[l, p].numpy().reshape(-1, 2 * l + 1) for p in ps])
            self.register_exact(f"A_{l}", A)
            self.register_exact(f"B_{l}", B)
            if l >= 2:
                self.register_exact(f"lift_{l}", lift(l))
                self.register_exact(f"metric_{l}", metric(l))
            if basis == "orthonormal":
                g = np.eye(len(ps))
            else:
                gram = get_gram_matrices(n, ell=l, symmetry=symmetry)[l]
                g = np.array([[float(v) for v in row] for row in gram])
            # (n_l (2l+1))^2, the target metric
            self.register_exact(f"M_{l}", np.kron(g, metric(l)))

    def to_natural_tensor(self, tensor: Tensor) -> dict[int, Tensor]:
        """Extract natural components for any batch of Cartesian tensors.

        Args:
            tensor: Physical tensor with `rank` trailing Cartesian axes of length 3.

        Returns:
            Blocks with shape (..., multiplicity, 2 * l + 1) keyed by rank l.
        """
        if self.rank == 1:
            return {1: tensor.unsqueeze(-2)}
        flat = tensor.flatten(start_dim=-self.rank)

        return {
            l: torch.einsum("pjt,...t->...pj", self.exact(f"A_{l}", flat), flat)
            for l in self.signature
        }

    def to_cartesian_tensor(
        self, blocks: dict[int, Tensor], flatten_tensor_dim: bool = False
    ) -> Tensor:
        """Reconstruct the physical Cartesian tensor from natural components.

        Args:
            blocks: Rank-indexed blocks as returned by `to_natural_tensor`.
            flatten_tensor_dim: Combine the Cartesian indices into a single axis.

        Returns:
            Cartesian tensor with the same leading batch dimensions as the blocks.
        """
        if self.rank == 1:
            return blocks[1].squeeze(-2)
        out = sum(
            torch.einsum("ptj,...pj->...t", self.exact(f"B_{l}", x), x)
            for l, x in blocks.items()
        )
        if flatten_tensor_dim:
            return out

        return out.reshape(out.shape[:-1] + (3,) * self.rank)

    def inner(self, q: dict[int, Tensor], r: dict[int, Tensor]) -> Tensor:
        """Frobenius product of the physical tensors of q and r, from compact ones."""
        total = 0
        for l, x in q.items():
            M = self.exact(f"M_{l}", x)
            a = x.flatten(-2)
            b = r[l].flatten(-2)
            total = total + ((a @ M) * b).sum(dim=-1)

        return total

    def squared_norm(self, rank: int, q: Tensor) -> Tensor:
        """Return the squared Cartesian norm of each natural tensor."""
        if rank < 2:
            return q.square().sum(-1)

        return ((q @ self.exact(f"metric_{rank}", q)) * q).sum(-1)

    def components(self, rank: int, q: Tensor) -> Tensor:
        """Recover all Cartesian entries for componentwise MAE and Huber errors."""
        if rank < 2:
            return q

        return q @ self.exact(f"lift_{rank}", q).T


def _atomic_selector(row):
    count = len(row["atomic_number"])
    selector = optional_array(row.get("atomic_selector"))
    mask = np.ones(count, dtype=bool) if selector is None else np.asarray(selector)
    if np.issubdtype(mask.dtype, np.integer) and ((mask == 0) | (mask == 1)).all():
        mask = mask.astype(bool)
    if mask.shape != (count,) or mask.dtype != np.bool_:
        raise ValueError(
            "atomic_selector must contain one boolean or integer 0 or 1 per atom."
        )

    return mask


def _tensor_targets(row, name, converter, mask=None):
    full = np.asarray(row[name], dtype=float)
    expected = (3,) * converter.rank
    if mask is not None:
        expected = (int(mask.sum()),) + expected
    if full.shape != expected or not full.size:
        raise ValueError(
            f"Row {row.name}, {name}: expected Cartesian shape {expected}, got {full.shape}."
        )

    # PyG concatenates either the structure axis or the selected atom axis.
    if mask is None:
        full = full[None]
    blocks = converter.to_natural_tensor(torch.from_numpy(full))

    return {name: full, f"{name}_natural": {str(k): v for k, v in blocks.items()}}
