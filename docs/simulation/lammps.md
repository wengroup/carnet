# Use CarNet with LAMMPS

CarNet provides an interatomic potential for LAMMPS through its machine-learned interatomic potential interface (ML-IAP). Once you select the exported model in your LAMMPS input, you can use it for energy minimization, molecular dynamics, or a single-point calculation.

You need a nonmagnetic CarNet checkpoint model and a GPU-enabled LAMMPS build with Python support for ML-IAP. [Build LAMMPS for CarNet](build-lammps.md)

## Export the trained potential

Start with the checkpoint model (`carnet_model.ckpt`). The export below creates the **LAMMPS ML-IAP model** that your LAMMPS input will load. For ASE, follow the [export instructions for ASE](../frozen-inference.md).

With the Python environment used for LAMMPS active, copy `examples/lammps_mliap/export_lammps_mliap.py` from the CarNet source tree into your run directory. Set `model_path` at the bottom of the copy to your checkpoint path, then run:

```bash
python export_lammps_mliap.py
```

The script exports exponentially averaged weights by default and writes `<checkpoint stem>-lammps_mliap.pt` in the working directory.

## Select CarNet in your input script

After defining the simulation box and reading your structure, load the exported model with `pair_style`. The elements in `pair_coeff` correspond to LAMMPS atom types in order. For a data file where type 1 is carbon and type 2 is silicon:

```text
pair_style mliap unified carnet_model-lammps_mliap.pt 0
pair_coeff * * C Si
```

Keep these lines in your input whether you use `minimize` for relaxation or `run` for dynamics.

## Try the SiC example

In the directory containing `carnet_model-lammps_mliap.pt`, build a cubic SiC crystal with ASE and write it to `sic.data`. The element order assigns carbon to LAMMPS type 1 and silicon to type 2.

```python
from ase.build import bulk
from ase.io import write

atoms = bulk("SiC", "zincblende", a=4.36, cubic=True)
write("sic.data", atoms, format="lammps-data", specorder=["C", "Si"], masses=True)
```

Save the following LAMMPS input as `single-point.in` beside the exported model and `sic.data`. The element order after `pair_coeff` matches the one used above. The last command, `run 0`, evaluates the starting configuration.

```text
units metal
atom_style atomic
atom_modify map yes
newton on
boundary p p p
read_data sic.data
pair_style mliap unified carnet_model-lammps_mliap.pt 0
pair_coeff * * C Si
thermo_style custom step pe
thermo_modify format float %.12g
dump forces all custom 1 dump.forces id type fx fy fz
dump_modify forces sort id
run 0
```

On a node with one allocated GPU, launch the calculation from that directory:

```bash
mpirun -np 1 lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in single-point.in
```

The thermodynamic output gives the total energy in eV, and `dump.forces` contains the forces in eV/Å ordered by atom ID. To check both outputs, attach the [CarNet ASE calculator](ase.md) to the same `atoms` object you wrote to `sic.data` above. Use the checkpoint from which you exported the LAMMPS model:

```python
from carnet.ext.ase.calculator import CarnetCalculator

atoms.calc = CarnetCalculator("carnet_model.ckpt", device="cpu", backend="torch")
print("Total energy (eV):", atoms.get_potential_energy())
print("Forces (eV/Å):", atoms.get_forces())
```
