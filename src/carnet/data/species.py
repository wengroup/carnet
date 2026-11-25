"""Species identity for interatomic potentials."""

import torch
from torch import Tensor, nn


class SpeciesMap(nn.Module):
    """Map between atomic numbers and compact model rows in ascending Z order.

    Args:
        atomic_numbers: Supported positive atomic numbers, one per species.
    """

    def __init__(self, atomic_numbers: list[int]):
        super().__init__()
        numbers = torch.as_tensor(atomic_numbers)
        if (
            numbers.ndim != 1
            or numbers.numel() == 0
            or numbers.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Expected a nonempty list of integer atomic numbers.")
        numbers = numbers.long().sort().values
        if numbers[0] < 1 or numbers.unique().numel() != numbers.numel():
            raise ValueError("Atomic numbers must be positive and unique.")
        self.register_buffer("atomic_numbers_by_type", numbers)
        reverse = numbers.new_full((int(numbers[-1]) + 1,), -1)
        reverse[numbers] = torch.arange(len(numbers), device=numbers.device)
        self.register_buffer("atomic_number_to_atom_type", reverse, persistent=False)

        self.register_load_state_dict_pre_hook(self._check_species)

    @staticmethod
    def _check_species(module, state_dict, prefix, *args):
        saved = state_dict.get(prefix + "atomic_numbers_by_type")
        if saved is not None and not torch.equal(
            saved.to(module.atomic_numbers_by_type.device),
            module.atomic_numbers_by_type,
        ):
            raise ValueError("Checkpoint species differ from the model species.")

    def to_atom_type(self, atomic_number: Tensor) -> Tensor:
        """Return compact rows for an integer tensor of supported atomic numbers.

        Raises:
            ValueError: If an element is outside the model's species set.
        """
        if atomic_number.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected integer atomic numbers.")
        if (
            (atomic_number < 1)
            | (atomic_number >= len(self.atomic_number_to_atom_type))
        ).any():
            raise ValueError("Atomic number outside the model's supported species.")
        rows = self.atomic_number_to_atom_type[atomic_number]
        if (rows < 0).any():
            raise ValueError("Atomic number outside the model's supported species.")

        return rows

    def to_atomic_number(self, atom_type: Tensor) -> Tensor:
        """Return physical atomic numbers for compact model rows."""
        return self.atomic_numbers_by_type.index_select(0, atom_type)

    def compact_table(
        self, values: Tensor | dict[int, float | list[float]] | None
    ) -> Tensor | None:
        """Select supported rows from a Z-indexed configuration table.

        Args:
            values: Scalar, absent value, Z-keyed dictionary, or tensor with Z as its first axis.

        Returns:
            Scalar or absent value unchanged, or a table in compact type order.
        """
        if values is None:
            return None
        if isinstance(values, dict):
            rows = [values[z] for z in self.atomic_numbers_by_type.tolist()]

            return torch.tensor(
                rows,
                dtype=torch.get_default_dtype(),
                device=self.atomic_numbers_by_type.device,
            )
        values = torch.as_tensor(values)
        if values.ndim == 0:
            return values

        return values.index_select(0, self.atomic_numbers_by_type.to(values.device))
