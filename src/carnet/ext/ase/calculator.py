from copy import deepcopy
from pathlib import Path

import torch
from ase.calculators.calculator import (
    Calculator,
    PropertyNotImplementedError,
    all_changes,
)

from carnet.data.data import Config, get_edge_vec_single
from carnet.inference.export import load_potential
from carnet.model.force_stress import (
    apply_strain_single_config,
    compute_forces,
    compute_forces_stress_single_config,
)
from carnet.module.reciprocal import ReciprocalEdges
from carnet.training.utils import load_potential_checkpoint


class CarnetCalculator(Calculator):
    """
    ASE calculator for nonmagnetic compact CarNet potentials (ordinary and parity).

    Args:
        model_path: Training checkpoint (.ckpt) or exported inference potential (.pt).
        use_ema_params: Use EMA weights for a checkpoint. Inference exports use the
            weights selected at export.
        device: Device on which to evaluate the potential.
        need_stress: This calculator can compute stress. But if you don't need stress,
            you can set this to `False` to save some computation time.
        compile: Use runtime torch.compile for energy and force evaluation.
        backend: Select the execution backend for the checkpoint or validate the exported backend.
    """

    implemented_properties = ["energy", "forces", "stress"]

    def __init__(
        self,
        model_path: str | Path,
        use_ema_params: bool = True,
        device: str = "cpu",
        need_stress: bool = True,
        backend: str | None = None,
        *,
        compile: bool = False,
        **kwargs,
    ):
        if "execution_preset" in kwargs:
            raise TypeError("Use backend to select the calculator implementation.")
        super().__init__(**kwargs)
        self.model_path = model_path
        self.need_stress = need_stress
        self.device = torch.device(device)
        self.use_ema_params = use_ema_params

        suffix = Path(model_path).suffix.lower()
        if suffix == ".ckpt":
            lit_model = load_potential_checkpoint(
                model_path, map_location=self.device, backend=backend
            )
            if use_ema_params:
                lit_model.ema.copy_params_from_ema_to_model()

            # Eval mode: no-op for the current IP backbone (no dropout / BatchNorm /
            # other train-vs-eval modules), but protects inference against any such
            # module added later. Orthogonal to autograd — force computation still
            # works via `compute_forces` / `compute_forces_stress_single_config`.
            self.model = lit_model.model.to(self.device).requires_grad_(False).eval()
            self.r_cut = lit_model.hparams["other_hparams"]["data"]["r_cut"]
        elif suffix == ".pt":
            self.model = load_potential(model_path, device=self.device, backend=backend)
            self.r_cut = self.model.inference_r_cut
        else:
            raise ValueError(
                "Expected a .ckpt training checkpoint or .pt inference potential."
            )

        backbone = self.model.backbone
        self.dtype = backbone.atom_embedding.weight.dtype
        self.use_reciprocal = backbone.radial_sharing == "reciprocal"
        if self.model.mode not in ("no_parity", "parity"):
            raise ValueError(
                "CarnetCalculator requires a nonmagnetic checkpoint or inference potential."
            )
        if compile:
            self.model.compile()
        self._cpu_species_map = deepcopy(self.model.species_map).cpu()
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
        data = Config.from_ase(atoms, r_cut=self.r_cut, geometry_dtype=self.dtype)
        data.atom_type = self._cpu_species_map.to_atom_type(data.atomic_number)
        compute_stress = self.need_stress and data.has_input_volume.item()
        reciprocal = None
        if self.use_reciprocal:
            reciprocal = ReciprocalEdges.from_graph(
                data.edge_index, data.shift_vector.long()
            ).to(self.device)
        data.to(self.device)
        data.pos.requires_grad_(True)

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
            reciprocal=reciprocal,
        )

        # Compute forces (and stress)
        if compute_stress:
            forces, stress = compute_forces_stress_single_config(
                energy, data.pos, data.cell, strain
            )
        else:
            forces = compute_forces(energy, data.pos)

        self.results = {
            "energy": energy[0].item(),
            "forces": forces.detach().cpu().numpy(),
        }
        if compute_stress:
            self.results["stress"] = stress.detach().cpu().numpy()
