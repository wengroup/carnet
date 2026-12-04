# Use a potential with ASE

To relax an atomic structure, an optimizer needs the forces after each change in position. The Atomic Simulation Environment (ASE) handles the optimization, while your trained CarNet potential supplies the energy and forces. The relaxation below lets the atoms move while keeping the cell fixed.

You need a trained nonmagnetic CarNet checkpoint (`.ckpt`) and a structure containing elements covered by the model. The example reads an extended XYZ file from the same directory as the checkpoint. If you need a model to try, the [SiC quickstart](../getting-started/quickstart.md) produces a checkpoint and shows how to create the ASE `atoms` object from the bundled silicon carbide dataset.

## Relax a structure at fixed cell

BFGS uses the forces from your potential to search for a nearby minimum in energy. Holding the cell fixed is useful when you want the relaxed atomic positions at a prescribed lattice spacing. This example runs on CPU. See [inference backends in ASE](../backends-and-devices.md#ase-gpu) for GPU options.


```python
from ase.io import read
from ase.optimize import BFGS
from carnet.ext.ase.calculator import CarnetCalculator

checkpoint = "best.ckpt"
atoms = read("structure.extxyz", index=0)
atoms.calc = CarnetCalculator(checkpoint, device="cpu", need_stress=False)
optimizer = BFGS(atoms)
converged = optimizer.run(fmax=0.05, steps=5)
print("Reached the force tolerance:", converged)
print("Final energy (eV):", atoms.get_potential_energy())
```

BFGS updates Cartesian positions. It stops when the largest atomic force norm falls below 0.05 eV/Å or the five demonstration steps are exhausted. For a stress calculation, use `need_stress=True`, supply a finite-volume cell, and call `atoms.get_stress(voigt=False)` for the full matrix in eV/Å³.

## Evaluate the model on reference structures

A relaxation reaching its force tolerance tells you about the optimizer. To check the accuracy of the potential, compare its predictions with reference energies and forces. Load your held-out [CarNet JSON dataset](../training/prepare-data.md) and compare each structure at its reference geometry. The example uses the standard energy and force column names.

```python
import numpy as np
import pandas as pd
from ase import Atoms
from carnet.ext.ase.calculator import CarnetCalculator

def errors(checkpoint, structures):
    calc = CarnetCalculator(checkpoint, device="cpu", need_stress=False)
    energy_errors, force_errors = [], []
    for _, row in structures.iterrows():
        row = row.dropna()
        atoms = Atoms(numbers=row.atomic_number, positions=row.coords,
                      cell=row.get("cell"), pbc=row.get("pbc", False))
        atoms.calc = calc
        energy_errors.append(abs(atoms.get_potential_energy() - row.energy) / len(atoms))
        force_errors.append(np.abs(atoms.get_forces() - row.forces).ravel())

    return np.mean(energy_errors), np.concatenate(force_errors).mean()

structures = pd.read_json("test.json", dtype={"pbc": object})
print("MAE (eV/atom, eV/Å):", errors("best.ckpt", structures))
```

If your reference columns are named `dft_total_energy` and `dft_forces`, give them their standard names before calling `errors`:

```python
structures = structures.rename(columns={"dft_total_energy": "energy", "dft_forces": "forces"})
```

To compare a pretrained model with its finetuned version, pass each model’s checkpoint to `errors` with the same dataset. The energy average gives each structure equal weight. The force average gives each Cartesian component equal weight.
