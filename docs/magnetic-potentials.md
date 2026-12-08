# Magnetic potentials

Two configurations with identical atomic positions can have different energies when their magnetic moments differ. A magnetic CarNet potential takes one moment per atom as an additional input. The [nonmagnetic training workflow](training/train-and-evaluate.md) still applies, with two changes: supply the moments in your dataset and choose a model that matches their representation.

## 1. Add the magnetic moments

Add a `magmom` column to your [structure records](training/prepare-data.md). List the moments in the same atom order as the coordinates. Choose the representation that describes your reference calculations:

| Magnetic configuration | Example `magmom` for two atoms | Training template |
|---|---|---|
| Collinear: both moments lie along a common axis. The sign gives the orientation. | `[2.1, -2.1]` | `collinear.yaml` |
| Noncollinear: each moment has its own direction. | `[[0, 0, 2.1], [2.1, 0, 0]]` | `noncollinear.yaml` |

The templates read moments from the sample dataset’s Bader columns. Set `data.column_names.magmom` to your moment column, or omit that mapping if the column is already named `magmom`.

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

To fit magnetic forces as well, enable the magnetic-force target and its loss settings together. Both templates include commented examples. For collinear data, choose the label format that matches your magnetic forces.

Save the edited template as `train.yaml` in a run directory directly inside the CarNet source directory and launch training there:

```bash
python ../scripts/ip_magnetic/train.py train.yaml
```

## 3. Predict energies, forces, and stress for new magnetic configurations

Supply the new geometries and moments in the same format used for training. From the CarNet source directory, use the paths to your dataset and checkpoint to calculate energies, forces, stress, and magnetic forces:

```python
from pathlib import Path
from scripts.ip_magnetic import predict

checkpoint = Path(input("Best checkpoint path: ").strip())
predictions = predict.main(Path("new_structures.json"), checkpoint, backend="torch")
print(predictions["energy"], predictions["magnetic_forces"])
```

The example runs on CPU with PyTorch. For GPU prediction or a custom checkpoint profile, see [prediction backend options and examples](backends-and-devices.md#batch-prediction-from-python).

You can also pass an exported `.pt` potential to `predict.main()`. A checkpoint uses EMA weights. An exported potential uses the weights and backend selected at export. Pass any custom dataset column mapping as `column_names` to `predict.main()`. For a collinear export, also pass `magmom_format` for the input dataset.

For example, to compare two spin arrangements at fixed geometry, write two records with the same coordinates and different moments. Their predicted energy difference gives the model’s preference between the arrangements. Use this prediction workflow for magnetic checkpoints. The ASE calculator and LAMMPS interface currently support nonmagnetic potentials.
