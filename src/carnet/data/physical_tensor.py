"""Preprocess Cartesian labels for structure and atomic tensor models."""

import numpy as np
import torch
from pymatgen.core.elasticity.elastic import ElasticTensor

from carnet.data.convert import Converter
from carnet.data.dataset import (
    DatasetTensor,
    optional_array,
)


class DatasetPhysicalTensor(DatasetTensor):
    """Derive Natto channels once from Cartesian labels.

    Args:
        filename: JSON structures or a processed dataset.
        target_name: Cartesian column name, or None for prediction without labels.
        target_symmetry: Cartesian index symmetry for Natto.
        **kwargs: Graph and storage settings passed to DatasetTensor.
    """

    def __init__(self, filename, target_name, target_symmetry, **kwargs):
        self.name = target_name
        self.symmetry = target_symmetry
        self.converter = Converter(target_symmetry)
        names = [] if target_name is None else [target_name, f"{target_name}_natural"]
        names.extend(self._extra_targets())
        super().__init__(filename, names, **kwargs)

    @property
    def signature(self):
        """Number of Natto channels at each rank."""
        if self.converter.tensor_map is None:
            return {self.converter.rank: 1}

        return self.converter.tensor_map.signature

    def _input_metadata(self):
        return {"target_symmetry": self.symmetry}


class DatasetStructureTensor(DatasetPhysicalTensor):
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


class DatasetAtomicTensor(DatasetPhysicalTensor):
    """Read one Cartesian tensor per selected atom, in structure order."""

    def _extra_targets(self):
        return ["atomic_selector"]

    def _read_targets(self, row):
        mask = _atomic_selector(row)
        targets = {"atomic_selector": mask}
        if self.name is not None:
            targets.update(_tensor_targets(row, self.name, self.converter, mask))

        return targets


def _atomic_selector(row):
    count = len(row["atomic_number"])
    selector = optional_array(row.get("atomic_selector"))
    mask = np.ones(count, dtype=bool) if selector is None else np.asarray(selector)
    if mask.shape != (count,) or mask.dtype != np.bool_:
        raise ValueError("atomic_selector must contain one boolean per atom.")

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
