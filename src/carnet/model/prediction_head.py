"""Prediction-head routing for interatomic potential models."""

import copy

import torch
from torch import Tensor, nn


class PredictionHeadsMixin:
    """Share one backbone across independently trainable energy predictions."""

    def _initialize_prediction_heads(self, num_prediction_heads: int) -> None:
        if not isinstance(num_prediction_heads, int) or num_prediction_heads < 1:
            raise ValueError(
                "`num_prediction_heads` must be a positive integer; got "
                f"{num_prediction_heads!r}."
            )
        self.prediction_heads = nn.ModuleList(
            copy.deepcopy(self.readout) for _ in range(num_prediction_heads - 1)
        )

    def _apply_prediction_head(
        self,
        all_scalar_feats: list[Tensor],
        atom_type: Tensor,
        atomic_number: Tensor,
        num_atoms: Tensor,
        batch: Tensor,
        prediction_head: Tensor | int | None = None,
        **readout_kwargs,
    ) -> tuple[Tensor, Tensor]:
        """Evaluate and select the requested prediction head for each graph.

        Args:
            all_scalar_feats: Scalar atomic features from every backbone layer.
            atom_type: Consecutive atom-type index per atom.
            atomic_number: Atomic number per atom.
            num_atoms: Number of atoms per graph.
            batch: Graph index per atom.
            prediction_head: Prediction-head index per graph. ``None`` selects head 0.
            readout_kwargs: Extra keyword arguments passed to every head.

        Returns:
            Selected total and atomic energies.
        """
        if prediction_head is None:
            return self.readout(
                all_scalar_feats,
                atom_type,
                atomic_number,
                num_atoms,
                batch,
                **readout_kwargs,
            )

        num_graphs = len(num_atoms)
        prediction_head = torch.as_tensor(
            prediction_head, dtype=torch.long, device=num_atoms.device
        ).reshape(-1)
        if prediction_head.numel() == 1 and num_graphs != 1:
            prediction_head = prediction_head.expand(num_graphs)
        if prediction_head.numel() != num_graphs:
            raise ValueError(
                "`prediction_head` must contain one index per graph; got "
                f"{prediction_head.numel()} indices for {num_graphs} graphs."
            )

        heads = [self.readout, *self.prediction_heads]
        if prediction_head.min().item() < 0 or prediction_head.max().item() >= len(
            heads
        ):
            raise ValueError(
                f"`prediction_head` indices must be in [0, {len(heads) - 1}]."
            )

        energies = []
        atomic_energies = []
        for head in heads:
            energy, e_atom = head(
                all_scalar_feats,
                atom_type,
                atomic_number,
                num_atoms,
                batch,
                **readout_kwargs,
            )
            energies.append(energy)
            atomic_energies.append(e_atom)

        energy = torch.stack(energies, dim=1).gather(1, prediction_head.unsqueeze(1))[
            :, 0
        ]
        atomic_head = torch.repeat_interleave(prediction_head, num_atoms)
        e_atom = torch.stack(atomic_energies, dim=1).gather(
            1, atomic_head.unsqueeze(1)
        )[:, 0]

        return energy, e_atom
