# Use in ASE

CarNet provides a calculator for the Atomic Simulation Environment (ASE). Once attached to an ASE `Atoms` object, it supplies energy, forces, and stress from your trained potential.

## Calculate energy and forces with a frozen model

For this example, you need a [frozen model](frozen-inference.md) that supports Si and C. The code builds a silicon carbide (SiC) crystal with ASE and calculates its energy and forces on an NVIDIA GPU.

```python
from ase.build import bulk
from carnet.ext.ase.calculator import CarnetCalculator

atoms = bulk("SiC", "zincblende", a=4.36)
atoms.calc = CarnetCalculator("carnet_frozen.pt", device="cuda")

energy = atoms.get_potential_energy()
forces = atoms.get_forces()

print(f"Total energy: {energy:.6f} eV")
print("Forces (eV/Å), one row per atom:")
print(forces)
```

For this periodic crystal, `atoms.get_stress(voigt=False)` also returns the full stress tensor in eV/Å³.

You can also use a **checkpoint model** (`carnet_model.ckpt`) on CPU or GPU. On an NVIDIA GPU, inference is typically faster with the frozen model. To use a Triton or TileLang checkpoint on CPU, pass `device="cpu", execution_preset="torch"` to `CarnetCalculator`.
