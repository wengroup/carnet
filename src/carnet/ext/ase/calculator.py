from copy import deepcopy
from pathlib import Path

import numpy as np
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
    """ASE calculator for nonmagnetic CarNet potentials with or without parity.

    Args:
        model_path: Path to a training checkpoint (`.ckpt`) or exported model (`.pt`).
        device: Use `"cpu"`, `"cuda"`, or a specific GPU such as `"cuda:1"`.
        use_ema_params: For checkpoints, use EMA weights (`True`, default) or
            online weights (`False`). Exports use the weights selected at export.
        need_stress: Compute stress for cells with nonzero volume (`True`, default).
            Set to `False` to save time when only energy and forces are needed.
        compile: Set to `True` to use `torch.compile`. Defaults to `False`.
        backend: For checkpoints, the default (`None`) selects `"triton"` on CUDA
            and `"torch"` otherwise. Override it with a backend name or a YAML
            profile path. Exports use the backend selected at export. An explicit
            backend name must match it.
        neighbor_backend: By default (`None`), use `"alchemi"` on CUDA and
            `"matscipy"` otherwise. Set either name explicitly to override the
            default. With `"matscipy"`, neighbor lists are always built on the CPU.
        skin: Extra neighbor-list radius in angstroms. Both backends rebuild
            on every geometry change by default (`0.0`). With ALCHEMI, set a
            positive value to reuse the full neighbor list until an atom moves
            more than half the skin or the cell or periodicity changes.
        **kwargs: Additional arguments passed to ASE's `Calculator`.
    """

    implemented_properties = ["energy", "forces", "stress"]

    def __init__(
        self,
        model_path: str | Path,
        device: str,
        *,
        use_ema_params: bool = True,
        need_stress: bool = True,
        compile: bool = False,
        backend: str | None = None,
        neighbor_backend: str | None = None,
        skin: float = 0.0,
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
            if backend is None:
                backend = "triton" if self.device.type == "cuda" else "torch"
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
        self._numbers = None
        self._neighbors = None
        if neighbor_backend is None:
            neighbor_backend = "alchemi" if self.device.type == "cuda" else "matscipy"
        self.neighbor_backend = neighbor_backend
        if neighbor_backend == "alchemi":
            try:
                from carnet.data.neighbor_alchemi import AlchemiNeighbors
            except ModuleNotFoundError as exc:
                if exc.name != "nvalchemiops":
                    raise
                raise ImportError(
                    "Install CarNet with the 'gpu' extra or set "
                    'neighbor_backend="matscipy" to build neighbors on CPU.'
                ) from exc

            self._neighbors = AlchemiNeighbors(
                self.r_cut, skin, self.use_reciprocal, self.device
            )
        elif neighbor_backend != "matscipy" or skin:
            raise ValueError(
                "Choose matscipy without a skin or alchemi with an optional skin."
            )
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

        data, reciprocal, has_volume = self._prepare_graph(atoms)
        compute_stress = self.need_stress and has_volume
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

    def _prepare_graph(self, atoms):
        if self._neighbors is not None:
            data, reciprocal = self._neighbors.graph(
                atoms.positions, atoms.cell.array, atoms.pbc, self.dtype
            )
            if not np.array_equal(self._numbers, atoms.numbers):
                numbers = torch.as_tensor(atoms.numbers, dtype=torch.long)
                self._atom_type = self._cpu_species_map.to_atom_type(numbers).to(
                    self.device
                )
                self._numbers = atoms.numbers.copy()
            data.atom_type = self._atom_type

            return data, reciprocal, data.has_input_volume

        data = Config.from_ase(atoms, r_cut=self.r_cut, geometry_dtype=self.dtype)
        data.atom_type = self._cpu_species_map.to_atom_type(data.atomic_number)
        has_volume = data.has_input_volume.item()
        reciprocal = None
        if self.use_reciprocal:
            reciprocal = ReciprocalEdges.from_graph(
                data.edge_index, data.shift_vector.long()
            ).to(self.device)

        return data.to(self.device), reciprocal, has_volume
