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
/Users/mjwen/Packages/miniforge3/envs/carnet/bin/pytest tests/module/test_product.py
/Users/mjwen/Packages/miniforge3/envs/carnet/bin/pytest tests/module/test_product.py::test_TensorProduct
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

- Code: `src/carnet/model/ip.py`, `src/carnet/model/backbone.py`,
  `src/carnet/module/layer.py`, `src/carnet/module/linear.py`, plus the
  shared modules they pull in.
- Scripts: `scripts/train_ip.py`, `scripts/predict_ip.py`,
  `scripts/finetune_ip.py`.
- Configs: `scripts/configs/config_ip.yaml`, `config_ip_collinear.yaml`,
  `config_ip_magnetic.yaml`, `config_ip_magnetic_finetune.yaml`.

Do **not** modify the materials-property prediction code or configs on this
branch — that means leave alone the atomic/structure tensor models
(`tensor_model.py`, `multitask_model.py`, `train_atomic_tensor*.py`,
`train_structure_tensor*.py`, `train_multitask.py`) and the property
configs (`config_dipole_moment_tensor.yaml`, `config_polarizability_tensor.yaml`,
`config_elastic_tensor.yaml`, `config_shielding_tensor.yaml`,
`config_multitask.yaml`). Edit those only when a breaking change to a
shared module would otherwise leave them broken — make the smallest fix
needed to keep the test suite green, nothing more.

## Architecture Overview

CarNet implements **Cartesian Natural Tensor Networks** for atomistic ML. "Natural tensors" are Cartesian tensors that are fully symmetric and traceless — they form an irreducible representation of SO(3) without requiring spherical harmonics.

### Tensor representation

Feature tensors have shape `(Na, Nz, F, T)`:
- `Na` — number of atoms
- `Nz` — Z2 symmetry sectors: 1 for no symmetry, 2 for parity or time-reversal
- `F` — channel dimension
- `T = (3^(L+1) − 1) / 2` — packed Cartesian components for max rank L (rank 0 through L concatenated)

For rank `l`, the component slice is indexed as `[..., (3^l−1)//2 : (3^(l+1)−1)//2]`.

### Z2 symmetry modes

| `z2_sym_mode` | `Nz` | Backbone/Layer class | Use case |
|---|---|---|---|
| `"none"` | 1 | `Backbone` / `Layer` | No symmetry |
| `"parity"` | 2 | `Backbone` / `Layer` | Spatial inversion (polar=sector 0, axial=sector 1) |
| `"time_reversal"` | 2 | `BackboneMagnetic` / `LayerMagnetic` | Noncollinear magnetic (3D magmom) |
| `"collinear"` | 2 | `BackboneCollinear` / `LayerCollinear` | Collinear magnetic (signed scalar magmom; time-even/odd sectors, gated by `1` and `m/m0`) |

### Core tensor product (`src/carnet/core/`)

`tp.py` implements `tp_even` / `tp_odd` — the fundamental contraction Z_{l3} = X_{l1} ⊗ Y_{l2}. The coupling coefficient tensor **H** is pre-computed by the external `natt` package and cached in `H_tensor_and_rule.json.gz`. The einsum rule stored alongside it drives `torch.einsum`. This is the performance-critical path.

The `natt` library (`github.com/mjwen/natt`) provides `get_H_numerical_even` / `get_H_numerical_odd`; carnet wraps them with an on-device cache in `H_TENSOR_AND_RULE_ON_DEVICE`.

### Module building blocks (`src/carnet/module/`)

| Module | Role |
|---|---|
| `AtomicMoment` | Message passing: contracts neighbor features × position polyadics (unit-vector outer products) with a radial-MLP weight, one weight per coupling path (l1, l2, l3) |
| `HyperMoment` | Higher-order correlation: iterative self-tensor-products of the atom features up to `max_degree` |
| `LayerBase` / `Layer` / `LayerMagnetic` / `LayerCollinear` | One interaction layer = pre-AM linear mix → AtomicMoment → channel linear → HyperMoment → residual |
| `RadialBasis` | Distance → Bessel/Chebyshev basis with envelope damping |
| `Polyadics` | Unit-vector outer products: r̂ ⊗ r̂ ⊗ … (even/odd split for Z2 modes) |
| `SlicedLinearMap` / `SlicedLinearMap2` / `SlicedLinearMap3` / `SlicedLinearMap4` | Rank-aware channel mixing (independent per-rank weights). Backs the four species-conditioning modes: `Map` → `species_none` (shared `W_FF'`), `Map2` → `species_full` (one `W_FF'z` per species), `Map3` → `species_scale` (`s_F'z * W_FF' * s_Fz`), `Map4` → `species_lowrank_<n>` (`W_FF' + U_F'nz * V_nFz`, LoRA-init). See `Layer.atomic_moment_weight_mode` / `residual_weight_mode`. |
| `TensorProductWeighted1` / `TensorProductWeighted2` | TP + per-path radial weights for Nz=1 / Nz=2 |

### Models (`src/carnet/model/`)

- **`InteratomicPotential`** — energy/force/stress model (most common). Wraps `Backbone` (max_out_L=0, scalar-only) + `StructureScalar` readout. Optionally adds `ZBLEnergy`.
- **`InteratomicPotentialMagnetic`** / **`InteratomicPotentialCollinear`** — variants for magnetic systems.
- **`TensorModel`** — predicts a tensorial property (e.g. polarizability). Uses `Backbone` with non-zero `max_out_L` + rank-appropriate readout.
- **`Backbone`** — stacks N `Layer` modules; pre-computes `RadialBasis` and `Polyadics` once per forward, then pipes through layers. Returns all layer outputs (`return_all=True`) for multi-layer readout.
- **Readout** (`readout.py`): `StructureScalar` takes scalar features from all layers, applies layer-wise linear + final MLP, sums atomically to structure energy.

### Data pipeline (`src/carnet/data/`)

- Input: a pandas DataFrame file (JSON/CSV) with columns `coords`, `atomic_number`, `energy`, and optionally `cell`, `pbc`, `forces`, `stress`.
- `BaseDataset` / `DatasetIP` / `DatasetTensor` — PyG `InMemoryDataset` subclasses; pre-process computes neighbor lists (matscipy) and caches to `_processed.pt`.
- `ConsecutiveAtomType` transform: maps atomic numbers to consecutive integers (0, 1, 2, …) as required by `nn.Embedding`.

### Training (`src/carnet/training/`)

Training uses PyTorch Lightning. Key classes:
- `InteratomicPotentialLitModule` (`pl_ip.py`) — LightningModule for IP training (energy, forces, stress losses).
- `InteratomicPotentialMagneticLitModule` — variant for magnetic models.
- Training scripts are in `scripts/` (e.g. `train_ip.py`) and accept YAML config + CLI overrides. Logging via Wandb.

### External interfaces (`src/carnet/ext/`)

- **ASE calculator** (`ext/ase/calculator.py`): wraps `InteratomicPotential` as an ASE `Calculator` for MD/relaxation.
- **LAMMPS MLIAP** (`ext/lammps/mliap.py`): exports the model for use with LAMMPS via the ML-IAP package. Ghost-atom handling is done inside each `Layer.forward` via `handle_lammps` / `truncate_ghosts`.

### Legacy (`src/carnet/legacy/`)

Older, unbatched implementations (`NaturalTensors` class, `TensorProduct` operating on `NaturalTensors` objects). Kept for reference and regression tests. New code should use the batched modules in `carnet.module`.

### Global settings

`CarnetSettings` (pydantic-settings) in `src/carnet/settings.py`, accessible as `carnet.SETTINGS`. Currently only exposes `DEBUG` (env var `CARNET_DEBUG`).
