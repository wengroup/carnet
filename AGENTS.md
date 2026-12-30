# AGENTS.md

This file provides guidance to AI coding agents when working with code in this repository.

CarNet supports nonmagnetic and magnetic interatomic potentials and physical
tensor prediction for individual atoms and whole structures. When changing
shared code, check the affected model families and their tests.

## Commands

Run from the repository root. Use the project environment's Python interpreter
for `python` below. Install dependencies only with permission.

- Editable development install: `python -m pip install -e ".[test,dev]"`.
  Include the `gpu` extra for NVIDIA ALCHEMI neighbor lists.
- Full suite: `python -m pytest tests`.
- Focused tests: `python -m pytest tests/model/test_ip.py` or
  `python -m pytest tests/model/test_phys_tensor.py`.
- Format and lint changed Python files with `python -m ruff format <files>`
  and `python -m ruff check --fix <files>`.
- Type check with `python -m mypy src/`.

## Changelog

- Record notable user-facing changes in `docs/changelog.md` under **Unreleased**.
  Follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Use only
  applicable headings from Added, Changed, Deprecated, Removed, Fixed, and Security.
- Explain the impact on users. Mark **Breaking change.** explicitly and show
  how to migrate. Skip routine maintenance and internal refactoring.
- Before creating a release tag, move pending entries in `docs/changelog.md`
  under a `X.Y.Z - YYYY-MM-DD` heading. Link the version to its GitHub tag,
  keep releases newest first, and leave **Unreleased** at the top. Follow
  [Semantic Versioning](https://semver.org/).
- Verify that the commit to be tagged contains the updated changelog before
  creating the tag.

## Documentation

- Write the user guide in MyST Markdown. Open each page with the task and
  what the reader can accomplish. Introduce terms before using them.
- Show a short, practical example. Link to the existing script, configuration,
  or dataset instead of explaining every YAML field or wrapping scripts in
  subprocess calls. Keep run artifacts outside the checkout.
- Use consistent names and short link text. Keep implementation details in
  developer documentation. Update affected examples when interfaces change.
- Register new pages in `docs/myst.yml`. See `docs/development.md` for preview
  and build instructions.

## Architecture Overview

CarNet implements **Cartesian Natural Tensor Networks** for atomistic ML. "Natural tensors" are Cartesian tensors that are fully symmetric and traceless — they form an irreducible representation of SO(3) without requiring spherical harmonics.

### Tensor representation

Compact atom features have shape `(Na, S, F, W)`, with one row per atom, `S` symmetry sectors, and `F` channels. Each channel stores `2*l + 1` independent Cartesian components of rank `l`. Ranks zero through `L` occupy `W = (L + 1)**2` components. In Python, the rank-`l` slice is `x[..., l**2 : (l + 1)**2]`.

At `L = 2`, the scalar, vector, and rank-2 blocks occupy `0:1`, `1:4`, and `4:9`. The legacy full-storage representation stores all nine Cartesian entries for rank 2, giving 13 entries across those same three ranks.

### Interatomic potential modes

`carnet.model.ip.build_potential` selects a concrete model from the public `model.mode` setting. Only the backbone and its operators use the internal symmetry representation. Both nonmagnetic modes use `Potential`, `Backbone`, and `Layer`. The vector-magnetic classes have the suffix `Magnetic`, and the signed-scalar classes have the suffix `Collinear`. The table gives the sector count before optional final-layer pruning.

| `model.mode` | Sectors | Physical input and symmetry |
|---|---|---|
| `"no_parity"` | 1 | Nonmagnetic, without a separate parity sector |
| `"parity"` | 2 | Nonmagnetic, with spatial inversion symmetry |
| `"collinear"` | 2 | Signed scalar magnetic moment per atom, with time-reversal symmetry |
| `"noncollinear"` | 2 | Three-component magnetic moment per atom, with time-reversal symmetry |

### Model building blocks

- `src/carnet/model/backbone.py` holds the three backbones and their common spatial geometry and layer loop. `src/carnet/module/layer.py` holds the interaction layers. Each layer uses an atomic moment for neighbor messages and a hypermoment for correlations between features on the same atom. The magnetic message implementations live in `src/carnet/module/magnetic.py`.
- `src/carnet/module/harmonics.py` computes compact edge harmonics. `src/carnet/module/product.py` implements compact tensor products. The full-storage reference contractions and their coefficient tables live in `src/carnet/legacy/core/`.
- `src/carnet/module/linear.py` supplies rank-aware channel maps, including shared and species-conditioned weights. Radial basis functions live in `src/carnet/module/radial.py`.

### Model entry points

- `Potential`, `PotentialMagnetic`, and `PotentialCollinear` each expose their own forward path. Their shared `PotentialBase` combines local scalar readout energies with optional ZBL repulsion across the full domain.
- `AtomicTensorModel` and `StructureTensorModel` in `carnet.model.phys_tensor` use the compact backbone for atomic and structure-level tensor predictions.

### Data pipeline (`src/carnet/data/`)

- Load structures and target columns from JSON, or load previously processed graphs from a `.pt` dataset. JSON inputs use `coords` and `atomic_number` for geometry and can include `cell`, `pbc`, and targets such as `energy`, `forces`, and `stress`.
- `DatasetIP` builds spatial IP graphs for no-parity and parity models. `DatasetIPMagnetic` adds atomic moments, magnetic-force labels, and magnetic statistics for collinear and noncollinear models. Both share neighbor construction and optional saving to `./processed/<stem>_processed_<path_hash>.pt` by default, keyed by the resolved JSON path.
- `data/dataset_phys_tensor.py` provides `DatasetAtomicScalar`, `DatasetAtomicTensor`, and `DatasetStructureTensor` for physical properties.
- `SpeciesMap` assigns compact atom types once during dataset setup in ascending atomic-number order.

### Training and prediction

Each script family has a `configs/` directory with example YAML files.

- `scripts/ip/` and `scripts/ip_magnetic/` provide `train.py`, `finetune.py`,
  and `predict.py`. Both use `training/run.py` and `PotentialLightningModule`.
  Magnetic models read `batch.magmom` and optional `batch.y["magnetic_forces"]`.
  Collinear data formats are `scalar`, `x`, `y`, or `z` for moments and
  magnetic forces.
- `scripts/physical_tensor/` pairs `train_atomic.py` with `predict_atomic.py`
  and `train_structure.py` with `predict_structure.py`. Both workflows use
  `training/run_phys_tensor.py` and `PhysicalTensorLightningModule`.
- The top-level YAML `backend` selects an implementation and its execution
  profile. `trainer.accelerator` and `trainer.devices` select the hardware.
  PyTorch (`torch`) supports CPU and GPU. Triton (`triton`) requires CUDA.
  Potentials also support TileLang (`tilelang`) on CUDA.

### Potential inference and simulation

- A checkpoint model (`.ckpt`) stores training state. The IP prediction scripts
  reuse its saved backend unless overridden. For production inference, use
  `python -m carnet.inference.export` to create an exported model (`.pt`).
  Load it with `carnet.inference.export.load_potential` on a compatible device.
  To change the exported backend, export again from the checkpoint.
- **ASE** (`ext/ase/calculator.py`). `CarnetCalculator` accepts a nonmagnetic
  checkpoint or exported model and requires a device. Optional arguments are
  keyword-only. For checkpoints, ASE defaults to Triton on CUDA and PyTorch
  on CPU. Neighbor lists default to NVIDIA ALCHEMI on CUDA and `matscipy`
  on CPU. The `neighbor_backend` setting is independent of the model backend.
- **LAMMPS** (`ext/lammps/mliap.py`). Use
  `examples/lammps_mliap/export_lammps_mliap.py` to convert a nonmagnetic
  checkpoint into a separate ML-IAP model (`*-lammps_mliap.pt`). See
  `docs/simulation/lammps.md` for element ordering and simulator setup.

### Legacy (`src/carnet/legacy/`)

The full-storage IP model and its tensor operations remain here for comparisons with the compact implementation.

### Global settings

`CarnetSettings` (pydantic-settings) in `src/carnet/settings.py`, accessible as `carnet.SETTINGS`. Currently only exposes `DEBUG`.
