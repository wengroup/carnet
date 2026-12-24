"""Datasets for archived trainers that read predecomposed tensor labels."""

from torch import Tensor

from carnet.data.dataset import DatasetTensor as TensorDatasetBase
from carnet.data.dataset import (
    _get_mean_atomic_energy,
    _get_root_mean_square_force,
    _get_tensor_shifts_and_scales,
    _to_numpy,
)


class DatasetTensor(TensorDatasetBase):
    """Batch the original suffixed structure and atomic columns."""

    def _read_targets(self, row):
        # The archived PyTorch scripts read predecomposed targets.
        targets = _to_numpy({name: row[name] for name in self.target_names})
        for name, value in targets.items():
            if name.endswith("_full") and "shielding" not in name:
                targets[name] = value[None]
            elif name.endswith("_voigt"):
                targets[name] = value.reshape(1, -1)

        return targets


class DatasetMultiTask(DatasetTensor):
    """
    An extension of DatasetTensor to handle multiple tensor targets.
    """

    def get_shift_and_scale_tensors(
        self,
    ) -> tuple[dict[str, dict[int, Tensor]], dict[str, dict[int, Tensor]]]:

        shifts = {}
        scales = {}

        # energy
        shifts["energy"] = _get_mean_atomic_energy(self)
        scales["energy"] = _get_root_mean_square_force(self)

        # TODO, this is hard coded, we get the natural tensor by name search
        target_names = [n for n in self.target_names if n.endswith("_natural")]

        for name in target_names:
            s, c = _get_tensor_shifts_and_scales(self, name)
            shifts[name] = s
            scales[name] = c

        return shifts, scales
