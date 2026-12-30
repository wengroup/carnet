# Use CarNet with ASE

`CarnetCalculator` requires only **the model path** and **the device**. Attach it to an ASE `Atoms` object to calculate energy,
forces, and stress with a nonmagnetic CarNet potential.

```python
from carnet.ext.ase.calculator import CarnetCalculator

# Choose "cuda" for an NVIDIA GPU or "cpu" for the CPU.
atoms.calc = CarnetCalculator("carnet_model.ckpt", "cuda")
```

For a training checkpoint (`.ckpt`), CarNet selects Triton on CUDA and PyTorch
on CPU. For production runs, we recommend an [exported model](../frozen-inference.md)
(`.pt`), which can run faster and use less memory. Choose a device compatible
with the backend selected at export.

## Calculate energy and forces with an exported model

For this example, you need an [exported model](../frozen-inference.md) that supports Si and C. The code builds a silicon carbide (SiC) crystal with ASE and calculates its energy and forces on an NVIDIA GPU.

```python
from ase.build import bulk
from carnet.ext.ase.calculator import CarnetCalculator

atoms = bulk("SiC", "zincblende", a=4.36)
atoms.calc = CarnetCalculator("carnet_model_backend-triton_freeze-yes.pt", "cuda")

energy = atoms.get_potential_energy()
forces = atoms.get_forces()

print(f"Total energy: {energy:.6f} eV")
print("Forces (eV/Å), one row per atom:")
print(forces)
```

For this periodic crystal, `atoms.get_stress(voigt=False)` also returns the full stress tensor in eV/Å³.

## Optional settings

Most users can keep the defaults. If you only need energy and forces, pass
`need_stress=False` to skip the stress calculation. You can also override the
checkpoint backend with `backend` or adjust neighbor lists with
`neighbor_backend` and `skin`.

Pass these options by keyword. For the full list of options and their defaults,
run `help(CarnetCalculator)` in Python to read the class docstring.
