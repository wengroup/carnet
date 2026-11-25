from pathlib import Path

import torch
from ase.calculators.calculator import (
    Calculator,
    PropertyNotImplementedError,
    all_changes,
)

from carnet.data.data import Config, get_edge_vec_single
from carnet.model.force_stress import (
    apply_strain_single_config,
    compute_forces,
    compute_forces_stress_single_config,
)
from carnet.model.ip import InteratomicPotential
from carnet.training.pl_ip import InteratomicPotentialLitModule
from carnet.training.utils import load_model


class CarnetCalculator(Calculator):
    """
    Calculator for the CAMP models.

    Args:
        model_path: Path to the trained model.
        use_ema_params: Whether to use the exponential moving average (EMA) parameters
            of the model. If False, the parameters at a single checkpoint are used.
            Typically, this should be "True".
        device: Device to run the model on. Options: "cpu", "cuda", "mps" etc.
        need_stress: This calculator can compute stress. But if you don't need stress,
            you can set this to `False` to save some computation time.
        model_cls: Energy model class used to reconstruct the checkpoint. Pass
            ``carnet.compact.model.InteratomicPotential`` for compact checkpoints;
            their saved configuration selects the execution strategies and backend.
    """

    implemented_properties = ["energy", "forces", "stress"]

    def __init__(
        self,
        model_path: Path,
        use_ema_params: bool = True,
        device: str = "cpu",
        need_stress: bool = True,
        model_cls: type[torch.nn.Module] = InteratomicPotential,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.model_path = model_path
        self.use_ema_params = use_ema_params
        self.device = torch.device(device)
        self.need_stress = need_stress

        lit_model = load_model(
            InteratomicPotentialLitModule,
            model_cls,
            model_path,
            map_location=device,
        )

        if use_ema_params:
            lit_model.ema.copy_params_from_ema_to_model()
        self.model = lit_model.model
        self.model.to(self.device)

        # Eval mode: no-op for the current IP backbone (no dropout / BatchNorm /
        # other train-vs-eval modules), but protects inference against any such
        # module added later. Orthogonal to autograd — force computation still
        # works via `compute_forces` / `compute_forces_stress_single_config`.
        self.model.eval()

        self.r_cut = lit_model.hparams["other_hparams"]["data"]["r_cut"]

        self.results = {}

    def calculate(self, atoms=None, properties=["energy"], system_changes=all_changes):
        """
        Calculate properties.

        Args:
            atoms: ASE Atoms object
            properties: properties to be computed
            system_changes: system changes since last calculation, used by ASE internally
        """
        super().calculate(atoms, properties, system_changes)

        # prepare data
        data = Config.from_ase(atoms, r_cut=self.r_cut)
        compute_stress = self.need_stress and data.has_input_volume.item()
        data.to(self.device)
        data.pos.requires_grad_(True)

        # convert atomic numbers to consecutive integer code starting from 0, which
        # is what the model internally expects
        data.atom_type = self.model.species_map.to_atom_type(data.atomic_number)

        if "stress" in properties and not compute_stress:
            raise PropertyNotImplementedError(
                "Stress requires an enabled calculator and a supplied finite-volume cell."
            )

        if compute_stress:
            # apply strain and get strained positions and cell
            strain, strained_pos, strained_cell = apply_strain_single_config(
                data.pos, data.cell
            )
            data.pos = strained_pos
            data.cell = strained_cell

        edge_vector = get_edge_vec_single(
            data.pos, data.shift_vector, data.cell, data.edge_index
        )

        # Compute energy
        energy, _ = self.model(
            edge_vector,
            data.edge_index,
            data.atom_type,
            data.num_atoms,
        )

        # Compute forces (and stress)
        if compute_stress:
            forces, stress = compute_forces_stress_single_config(
                energy, data.pos, data.cell, strain
            )
            stress = stress.detach().cpu().numpy()
        else:
            forces = compute_forces(energy, data.pos)

        self.results = {
            "energy": energy[0].item(),
            "forces": forces.detach().cpu().numpy(),
        }
        if compute_stress:
            self.results["stress"] = stress
