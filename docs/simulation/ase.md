# Use in ASE

CarNet provides a calculator for the Atomic Simulation Environment (ASE). Once attached to an ASE `Atoms` object, it supplies energy, forces, and stress from your trained potential.

## Calculate energy and forces with an exported model

For this example, you need an [exported model](../frozen-inference.md) that supports Si and C. The code builds a silicon carbide (SiC) crystal with ASE and calculates its energy and forces on an NVIDIA GPU.

```python
from ase.build import bulk
from carnet.ext.ase.calculator import CarnetCalculator

atoms = bulk("SiC", "zincblende", a=4.36)
atoms.calc = CarnetCalculator("carnet_model_backend-triton_freeze-yes.pt", device="cuda")

energy = atoms.get_potential_energy()
forces = atoms.get_forces()

print(f"Total energy: {energy:.6f} eV")
print("Forces (eV/Å), one row per atom:")
print(forces)
```

For this periodic crystal, `atoms.get_stress(voigt=False)` also returns the full stress tensor in eV/Å³.

You can also use a **checkpoint model** (`carnet_model.ckpt`) on either CPU or GPU. This example selects Triton on an NVIDIA GPU:

```python
atoms.calc = CarnetCalculator("carnet_model.ckpt", device="cuda", backend="triton")
```

For production runs, we strongly recommend an [exported model](../frozen-inference.md). It can run substantially faster and use less memory.
