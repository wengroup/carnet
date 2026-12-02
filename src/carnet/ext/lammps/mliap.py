from __future__ import annotations

import logging
import os
import sys
import time
from contextlib import contextmanager
from typing import Any, Dict, Tuple

import torch
from ase.data import chemical_symbols

from carnet._dtype import DTYPE_INT

try:
    from lammps.mliap.mliap_unified_abc import MLIAPUnified
except ImportError:

    class MLIAPUnified:
        def __init__(self, *args, **kwargs):
            pass


from carnet.model.ip import InteratomicPotential


class CarNetLammpsConfig:
    """Configuration settings for CarNet-LAMMPS integration."""

    def __init__(self):
        self.debug_time = self._get_env_bool("CARNET_TIME", False)
        self.debug_profile = self._get_env_bool("CARNET_PROFILE", False)
        self.profile_start_step = int(os.environ.get("CARNET_PROFILE_START", "5"))
        self.profile_end_step = int(os.environ.get("CARNET_PROFILE_END", "10"))
        self.allow_cpu = self._get_env_bool("CARNET_ALLOW_CPU", False)
        self.force_cpu = self._get_env_bool("CARNET_FORCE_CPU", False)

    @staticmethod
    def _get_env_bool(var_name: str, default: bool) -> bool:
        return os.environ.get(var_name, str(default)).lower() in (
            "true",
            "1",
            "t",
            "yes",
        )


@contextmanager
def timer(name: str, enabled: bool = True):
    """Context manager for timing code blocks."""
    if not enabled:
        yield
        return

    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        logging.info(f"Timer - {name}: {elapsed * 1000:.3f} ms")


class LAMMPS_MLIAP_CarNet(MLIAPUnified):
    """
    LAMMPS ML-IAP Unified interface for CarNet.

    Example LAMMPS input (when using a Python script to set up LAMMPS):
    ```python
    from carnet.ext.lammps.mliap import load_model_for_lammps, LAMMPS_MLIAP_CarNet

    model = load_model_for_lammps("model.ckpt", use_ema=True)
    mliap = LAMMPS_MLIAP_CarNet(model, device="cuda")
    # pass mliap to lammps
    ```
    """

    def __init__(
        self, model: InteratomicPotential, dtype: str | None = None, device: str = "cpu"
    ):
        """
        Initialize the CarNet ML-IAP interface.

        Args:
            model: An instance of InteratomicPotential (prepared by load_model_for_lammps).
            device: Device to run the model on (e.g., 'cpu', 'cuda').
        """
        super().__init__()
        if model.backbone.z2_sym_mode not in ("none", "parity"):
            raise ValueError("ML-IAP requires a nonmagnetic checkpoint")
        self.model = model
        self.dtype = (
            getattr(torch, dtype)
            if dtype
            else model.backbone.atom_embedding.weight.dtype
        )
        self.device = device

        # Set standard MLIAP Unified fields
        self.element_types = [
            chemical_symbols[s]
            for s in model.species_map.atomic_numbers_by_type.tolist()
        ]
        self.rcutfac = 0.5 * model.backbone.radial_module.r_cut.item()
        self.ndescriptors = 1
        self.nparams = 1

        # Eval mode: no-op for the current IP backbone (no dropout / BatchNorm /
        # other train-vs-eval modules), but protects inference against any such
        # module added later.
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

        self.config = CarNetLammpsConfig()
        self.initialized = False
        self.step = 0

        logging.info("LAMMPS_MLIAP_CarNet initialized")

    def _initialize_device(self, data):
        """Initialize the model on the correct device."""
        using_kokkos = "kokkos" in data.__class__.__module__.lower()

        if using_kokkos and not self.config.force_cpu:
            device = torch.as_tensor(data.elems).device
            if device.type == "cpu" and not self.config.allow_cpu:
                raise ValueError(
                    "GPU requested but tensor is on CPU. Set CARNET_ALLOW_CPU=true to "
                    "allow CPU computation."
                )
        else:
            device = torch.device(self.device)

        self.device = device
        self.model = self.model.to(self.device, self.dtype)

        self.initialized = True
        logging.info(f"LAMMPS_MLIAP_CarNet model loaded on {self.device}")

    def compute_forces(self, data):
        """Compute forces and per-atom energies for LAMMPS."""
        nlocal = data.nlocal
        ntotal = data.ntotal

        if not self.initialized:
            self._initialize_device(data)

        self.step += 1
        self._manage_profiling()

        with timer("total_step", enabled=self.config.debug_time):
            with timer("prepare_batch", enabled=self.config.debug_time):
                batch = self._prepare_batch(data, ntotal, nlocal)

            with timer("model_forward", enabled=self.config.debug_time):
                atom_energies, pair_forces = self._model_forward(**batch)

                if self.device.type != "cpu":
                    torch.cuda.synchronize()

            with timer("update_lammps", enabled=self.config.debug_time):
                self._update_lammps_data(data, atom_energies, pair_forces, nlocal)

    def _model_forward(
        self,
        edge_vector: torch.Tensor,
        edge_index: torch.Tensor,
        atom_type: torch.Tensor,
        num_atoms: torch.Tensor,
        batch: torch.Tensor,
        lammps_class: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute energies and per-pair forces."""
        edge_vector.requires_grad_(True)

        _, e_atom = self.model(
            edge_vector,
            edge_index,
            atom_type,
            num_atoms,
            batch,
            lammps_data=lammps_class,
        )

        # force = -dE/dR, but here we do not apply -1 to match LAMMPS sign convention
        pair_forces = torch.autograd.grad(
            e_atom.sum(), edge_vector, retain_graph=False, allow_unused=True
        )[0]

        if pair_forces is None:
            pair_forces = torch.zeros_like(edge_vector)

        return e_atom, pair_forces

    def _prepare_batch(self, data, ntotal, nlocal) -> Dict[str, torch.Tensor]:
        """Prepare the input batch for the CarNet model."""

        # data.elems: 0-based index into self.element_types, which is exactly the
        # consecutive atom type carnet expects
        atom_type = (
            torch.as_tensor(data.elems, dtype=DTYPE_INT, device=self.device)
            if ntotal
            else torch.empty(0, dtype=DTYPE_INT, device=self.device)
        )

        if data.npairs:
            edge_vector = torch.as_tensor(
                data.rij, dtype=self.dtype, device=self.device
            )
            edge_index = torch.stack(
                [
                    torch.as_tensor(data.pair_i, dtype=DTYPE_INT, device=self.device),
                    torch.as_tensor(data.pair_j, dtype=DTYPE_INT, device=self.device),
                ]
            )
        else:
            # ML-IAP may expose null pointers for arrays with no entries.
            edge_vector = torch.empty((0, 3), dtype=self.dtype, device=self.device)
            edge_index = torch.empty((2, 0), dtype=DTYPE_INT, device=self.device)

        return {
            "edge_vector": edge_vector,
            "edge_index": edge_index,
            "atom_type": atom_type,
            "num_atoms": torch.tensor([nlocal], dtype=DTYPE_INT, device=self.device),
            "batch": torch.zeros(nlocal, dtype=DTYPE_INT, device=self.device),
            "lammps_class": data,
        }

    def _update_lammps_data(self, data, atom_energies, pair_forces, nlocal):
        """Update LAMMPS data structures with computed energies and forces."""
        local_energies = atom_energies[:nlocal].detach()
        if nlocal:
            if hasattr(data, "forward_exchange"):
                torch.as_tensor(data.eatoms).copy_(local_energies)
            else:
                data.eatoms = local_energies.to(
                    device="cpu", dtype=torch.float64
                ).numpy()
        data.energy = local_energies.sum().item()

        if data.npairs:
            forces = pair_forces.detach().to(torch.float64).contiguous()
            if forces.is_cuda:
                data.update_pair_forces_gpu(forces)
            else:
                data.update_pair_forces(forces.numpy())

    def _manage_profiling(self):
        if not self.config.debug_profile:
            return

        if self.step == self.config.profile_start_step:
            logging.info(f"Starting CUDA profiler at step {self.step}")
            torch.cuda.profiler.start()

        if self.step == self.config.profile_end_step:
            logging.info(f"Stopping CUDA profiler at step {self.step}")
            torch.cuda.profiler.stop()
            logging.info("Profiling complete. Exiting.")
            sys.exit()

    def compute_descriptors(self, data):
        pass

    def compute_gradients(self, data):
        pass
