# AGENTS.md

This file provides guidance to AI coding agents when working with code in this repository.

## Commands

**Install (editable):**
```bash
pip install -e ".[test]"
```

**Run all tests:**
```bash
/Users/mjwen/Packages/miniforge3/envs/carnet/bin/pytest tests/
```

**Run a single test file or test:**
```bash
/Users/mjwen/Packages/miniforge3/envs/carnet/bin/pytest tests/legacy/test_product.py
/Users/mjwen/Packages/miniforge3/envs/carnet/bin/pytest tests/legacy/test_product.py::test_TensorProduct
```

**Lint and format:**
```bash
ruff check src/ tests/
ruff format src/ tests/
```

**Type checking:**
```bash
mypy src/
```

## Branch scope: `universal_z2_sym`

On this branch we only care about **interatomic potentials**. When making
changes, touch only the IP code path and its configs:

- Code: `src/carnet/model/ip.py`, `src/carnet/module/magnetic.py`, `src/carnet/module/linear.py`, plus the
  shared modules they pull in.
- Each of `scripts/ip/` and `scripts/ip_magnetic/` provides `train.py`, `predict.py`, and `finetune.py`.
- Ordinary and parity configs live in `scripts/ip/configs/`. Collinear,
  vector-magnetic, and magnetic fine-tuning configs live in `scripts/ip_magnetic/configs/`.

Do **not** modify the materials-property prediction code or configs on this
branch — that means leave alone the atomic/structure tensor models
under `scripts/physical_tensor/` and their model implementations. Edit those only when a breaking change to a
shared module would otherwise leave them broken — make the smallest fix
needed to keep the test suite green, nothing more.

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
- `AtomicTensorModel` and `StructureTensorModel` in `carnet.model.tensor_model` use the compact backbone for atomic and structure-level tensor predictions.

### Data pipeline (`src/carnet/data/`)

- Load structures and target columns from JSON, or load previously processed graphs from a `.pt` dataset. JSON inputs use `coords` and `atomic_number` for geometry and can include `cell`, `pbc`, and targets such as `energy`, `forces`, and `stress`.
- `DatasetIP` builds spatial IP graphs for no-parity and parity models. `DatasetIPMagnetic` adds atomic moments, magnetic-force labels, and magnetic statistics for collinear and noncollinear models. Both share neighbor construction and optional saving to `./processed/<stem>_processed_<path_hash>.pt` by default, keyed by the resolved JSON path. `DatasetTensor` handles tensor-property graphs.
- `SpeciesMap` assigns compact atom types once during dataset setup in ascending atomic-number order.

### Training (`src/carnet/training/`)

All four modes use `PotentialLightningModule`. Magnetic potentials receive per-atom inputs from `batch.magmom` and optional magnetic-force labels from `batch.y["magnetic_forces"]`. Collinear datasets specify `data.magmom_format` and, when fitting magnetic forces, `data.magnetic_forces_format` as `scalar`, `x`, `y`, or `z`.

- The two IP training launchers accept an optional positional YAML path from the family’s `configs/` directory. Tensor scripts live in `scripts/physical_tensor/`. The archived multitask and custom PyTorch trainers live in `scripts/legacy/physical_tensor/`.

### External interfaces (`src/carnet/ext/`)

- **ASE calculator** (`ext/ase/calculator.py`): wraps the nonmagnetic `Potential` as an ASE `Calculator` for MD/relaxation.
- **LAMMPS MLIAP** (`ext/lammps/mliap.py`): exports the model for use with LAMMPS via the ML-IAP package. The shared backbone loop exchanges ghost features and keeps local outputs after each layer.

### Legacy (`src/carnet/legacy/`)

The full-storage model and tensor operations remain here for comparisons with the compact implementation.

### Global settings

`CarnetSettings` (pydantic-settings) in `src/carnet/settings.py`, accessible as `carnet.SETTINGS`. Currently only exposes `DEBUG` (env var `CARNET_DEBUG`).
