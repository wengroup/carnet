# Train your first SiC potential

Train an interatomic potential on ten silicon carbide (SiC) structures, then use it to calculate one structure’s energy and forces. This small fit lets you try the full path from reference calculations to a potential you can load in ASE. [Installation](installation.md) gives you the labeled structures (`examples/dataset/SiC.json`) and a working training configuration (`docs/examples/sic.yaml`).

## Train the model

From the CarNet directory you downloaded, make a folder for the results. The last command runs CarNet’s training script with the example settings:

```bash
mkdir sic-run
cd sic-run
python ../scripts/ip/train.py ../docs/examples/sic.yaml
```

The example trains for 20 epochs on CPU and saves the model with the lowest validation force error as `best.ckpt` in `sic-run/`. This **checkpoint** contains the model settings and learned weights needed to use the potential again. All three dataset paths in the example YAML point to the bundled file, so the reported errors describe the fit to those ten structures. To measure accuracy on new structures, supply independent validation and test data.

## Predict energy and forces

In a Python session started in `sic-run/`, load the first SiC structure with the Atomic Simulation Environment (ASE). An ASE calculator supplies energies and forces to an atoms object. Here the calculator uses your saved potential:

```python
import pandas as pd
from ase import Atoms
from carnet.ext.ase.calculator import CarnetCalculator

row = pd.read_json("../examples/dataset/SiC.json").iloc[0]
atoms = Atoms(numbers=row.atomic_number, positions=row.coords, cell=row.cell, pbc=row.pbc)
atoms.calc = CarnetCalculator("best.ckpt", device="cpu", need_stress=False)

print(f"Total energy: {atoms.get_potential_energy():.2f} eV")
print("First atom's force (eV/Å):", atoms.get_forces()[0])
```

For this 64-atom structure, the calculator returns one total energy in eV and a force array with 64 rows and three Cartesian components per row. Continue to [Use a potential with ASE](../simulation/ase.md) to relax the structure or compare predictions with reference calculations.
