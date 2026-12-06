# Magnetic potentials

Two configurations with identical atomic positions can have different energies when their magnetic moments differ. A magnetic CarNet potential takes one moment per atom as an additional input. The [nonmagnetic training workflow](training/train-and-evaluate.md) still applies, with two changes: supply the moments in your dataset and choose a model that matches their representation.

## 1. Add the magnetic moments

Add a `magmom` column to your [structure records](training/prepare-data.md). List the moments in the same atom order as the coordinates. Choose the representation that describes your reference calculations:

| Magnetic configuration | Example `magmom` for two atoms | Training template |
|---|---|---|
| Collinear: both moments lie along a common axis. The sign gives the orientation. | `[2.1, -2.1]` | `collinear.yaml` |
| Noncollinear: each moment has its own direction. | `[[0, 0, 2.1], [2.1, 0, 0]]` | `noncollinear.yaml` |

The templates map `data.column_names.magmom` to the sample dataset’s Bader column. If your column is named `magmom`, remove the template’s `column_names` block. If you use another name, set `data.column_names.magmom` to that name.

For collinear data, the sign of the moment matters. The `magmom_format` setting tells CarNet whether to read a signed scalar (`scalar`) or one component of a stored vector (`x`, `y`, or `z`).

## 2. Train the potential

The model learns an energy for each arrangement of atoms and magnetic moments. At fixed geometry, energies for different spin arrangements tell it which arrangements are favorable. Atomic forces tell it how the energy changes when an atom moves. **Magnetic forces** tell it how the energy changes when a moment changes. They are the negative derivatives of energy with respect to the moments.

You can train on energies and atomic forces alone. The moments still enter every prediction. If your reference calculations also provide magnetic forces, fitting them gives the model direct information about the slope of the energy with respect to each moment.

Choose the collinear or noncollinear template in `scripts/ip_magnetic/configs/` and set the dataset paths. Both templates fit energy, atomic forces, and stress by default. To fit only energy and atomic forces, change these entries in the existing sections of your template:

```yaml
data:
  target_names: [energy, forces]
loss:
  stress_ratio: 0.0
  magnetic_forces_ratio: 0.0
```

To include magnetic-force labels in the fit, add `magnetic_forces` to `data.target_names`, set `loss.magnetic_forces_ratio` to a positive weight (for example, `1.0`), and add `magnetic_forces: 0.01` to the existing `loss.delta` mapping for the template’s Huber loss. For signed scalar magnetic-force labels, also set `data.magnetic_forces_format: scalar` in the collinear template.

Save the edited template as `train.yaml` in a run directory directly inside the CarNet source directory and launch training there:

```bash
python ../scripts/ip_magnetic/train.py train.yaml
```

## 3. Calculate energies for new magnetic configurations

Supply the new geometries and moments in the same format used for training. From the run directory, use the checkpoint path printed at the end of training to calculate one total energy per structure:

```python
from pathlib import Path
from carnet.training.predict import predict

checkpoint = Path(input("Best checkpoint path: ").strip())
energies = predict(Path("new_structures.json"), checkpoint)
print(energies)
```

For example, to compare two spin arrangements at fixed geometry, write two records with the same coordinates and different moments. Their predicted energy difference gives the model’s preference between the arrangements. Use this prediction workflow for magnetic checkpoints. The ASE calculator and LAMMPS interface currently support nonmagnetic potentials.
