# Run a potential in LAMMPS

Before starting molecular dynamics, evaluate a single configuration to check that LAMMPS reads the model, the simulation cell, and the chemical elements correctly. This example takes the nonmagnetic potential from the [SiC quickstart](../getting-started/quickstart.md) and evaluates the first structure in the bundled silicon carbide dataset. You need a GPU-enabled LAMMPS installation with Python support for machine-learned interatomic potentials (ML-IAP). [Build LAMMPS for CarNet](build-lammps.md)

## Export the trained potential

Start in the downloaded CarNet directory with the Python environment used for LAMMPS active. Copy the supplied export script into the directory containing the trained model:

```bash
cd sic-run
cp ../examples/lammps_mliap/export_lammps_mliap.py .
```

Open the copy and set `model_path = "best.ckpt"` at the bottom. Then run:

```bash
python export_lammps_mliap.py
```

The script writes `best-lammps_mliap.pt`, the model that LAMMPS will load. It exports the exponentially averaged model weights used by the ASE calculator by default.

## Prepare a LAMMPS structure file

LAMMPS uses numeric atom types. Write the first SiC structure to a LAMMPS data file and choose an explicit element order: type 1 is carbon and type 2 is silicon. Run this Python example in `sic-run/`:

```python
import pandas as pd
from ase import Atoms
from ase.io import write

row = pd.read_json("../examples/dataset/SiC.json").iloc[0]
atoms = Atoms(numbers=row.atomic_number, positions=row.coords, cell=row.cell, pbc=row.pbc)
write("sic.data", atoms, format="lammps-data", specorder=["C", "Si"], masses=True)
```

## Calculate the energy and forces

Save the following LAMMPS input as `single-point.in` beside the exported model and `sic.data`. The element order after `pair_coeff` matches the one used above. The last command, `run 0`, evaluates the starting configuration.

```text
units metal
atom_style atomic
atom_modify map yes
newton on
boundary p p p
read_data sic.data
pair_style mliap unified best-lammps_mliap.pt 0
pair_coeff * * C Si
thermo_style custom step pe
thermo_modify format float %.12g
dump forces all custom 1 dump.forces id type fx fy fz
dump_modify forces sort id
run 0
```

On a node with one allocated GPU, launch the calculation from `sic-run/`:

```bash
mpirun -np 1 lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in single-point.in
```

## Check the results against ASE

Compare with an [ASE single-point calculation](../getting-started/quickstart.md) on the same geometry, before any atoms move. Both calculations should give the same energy and forces to numerical precision when they use the same weights, atom types, and cell.

- **Energy (eV).** Compare the total potential energy in the LAMMPS thermodynamic output with ASE’s `get_potential_energy()`.
- **Forces (eV/Å).** Compare `fx`, `fy`, and `fz` in `dump.forces` with the rows from `get_forces()`. The dump is sorted by atom ID.
