---
kernelspec:
  name: python3
  display_name: Python 3
---

# Prepare training data

Each structure in a training dataset represents one reference calculation. A 64-atom snapshot, for example, can have one total energy, 64 force vectors, and a stress tensor for the cell. CarNet keeps the geometry and its reference values together in one JSON record.

## Structure record fields

In the table below, `N` is the number of atoms in one structure.

| Field | One structure | Meaning |
|---|---|---|
| `atomic_number` | `(N,)` | Atomic numbers in the same order as the positions and forces. |
| `coords` | `(N, 3)` | Cartesian positions in Å. Convert fractional coordinates before export. |
| `cell` | `(3, 3)` | Lattice vectors in Å, one per row. Supply the cell for periodic structures. |
| `pbc` | Three booleans | Periodicity along each cell vector. For a slab periodic in its first two directions, use `[true, true, false]`. |
| `energy` | Scalar | Total reference energy of this structure in eV. |
| `forces` | `(N, 3)` | Cartesian forces in eV/Å, equal to the negative energy gradient. Include when fitting forces. |
| `stress` | `(3, 3)` | Optional Cartesian stress in eV/Å³. Positive diagonal stress denotes tension. A labeled structure needs a finite-volume cell. |

For example, inspect the fields and shapes in the first bundled silicon carbide (SiC) record. Start Python in `docs/training/` inside the CarNet repository:

```{code-cell} python
import numpy as np
import pandas as pd

row = pd.read_json("../../examples/dataset/SiC.json").iloc[0]
for field in row.index:
    print(field, np.shape(row[field]))
```

### If your dataset includes stress

When adding stress to a structure record, check three details:

- **Shape and units.** Store a full $3\times3$ matrix in eV/Å³. In ASE, use `atoms.get_stress(voigt=False)`.
- **Sign.** Positive diagonal stress denotes tension. If your source gives the virial under the convention $W=-V\sigma$, divide the negative virial by the cell volume.
- **Missing values.** Use JSON `null` when a structure has no stress label. A zero matrix represents a measured zero and contributes to the fit.

## Write your own dataset

If your reference calculations are in an extended XYZ trajectory, ASE can read the geometry, energy, and forces for each frame. Run this example in the directory containing `reference.extxyz`:

```python
from ase.io import iread
import pandas as pd

records = []
for atoms in iread("reference.extxyz", index=":"):
    records.append({
        "atomic_number": atoms.numbers.tolist(),
        "coords": atoms.positions.tolist(),
        "cell": atoms.cell.array.tolist(),
        "pbc": atoms.pbc.tolist(),
        "energy": atoms.get_potential_energy(),
        "forces": atoms.get_forces().tolist()
    })

pd.DataFrame(records).to_json("structures.json", double_precision=15)
```

This example expects each frame to carry reference energy and forces. For stress-labeled frames, also store `atoms.get_stress(voigt=False).tolist()` in the `stress` field.

## Use the dataset for training

With the standard column names above, CarNet can read `structures.json` directly. If your reference files already use different names, you can keep them. For example, this mapping in the training YAML identifies a total energy stored as `dft_total_energy` and forces stored as `dft_forces`:

```yaml
data:
  column_names:
    energy: dft_total_energy
    forces: dft_forces
```

The [training guide](train-and-evaluate.md) shows how to connect your files to a run and choose which quantities to fit.

## Reuse a dataset across training runs

CarNet can save the processed dataset as a `.pt` file for later training runs (`data.save_processed: true`). Regenerate it if the source data or preprocessing settings change, for example if you change the cutoff.
