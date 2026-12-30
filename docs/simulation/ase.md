# Use CarNet with ASE

You can use a trained CarNet potential in the Atomic Simulation Environment (ASE) to calculate energies, forces, and stress, relax structures, or run molecular dynamics simulations.

`CarnetCalculator` connects the potential to ASE. Assign it to an `Atoms` object and use the usual ASE methods to request each quantity.

For production runs, we recommend an [exported model](../frozen-inference.md) (`.pt`), such as `carnet_model_backend-triton_freeze-yes.pt`. An exported model can run faster and use less memory than a checkpoint model (`.ckpt`).

## Calculate energy, forces, and stress

This example builds a silicon carbide (SiC) crystal and evaluates it on an NVIDIA GPU. The model must support Si and C.

```python
from ase.build import bulk
from carnet.ext.ase.calculator import CarnetCalculator

atoms = bulk("SiC", "zincblende", a=4.36)
atoms.calc = CarnetCalculator("carnet_model_backend-triton_freeze-yes.pt", device="cuda")

energy = atoms.get_potential_energy()
forces = atoms.get_forces()
stress = atoms.get_stress(voigt=False)

print("Energy (eV):", energy)
print("Forces (eV/Å):", forces)
print("Stress (eV/Å³):", stress)
```

For CPU calculations, use an [exported model](../frozen-inference.md) with the PyTorch backend and set `device="cpu"` in ASE:

```python
atoms.calc = CarnetCalculator("carnet_model_backend-torch_freeze-yes.pt", device="cpu")
```

## Use a checkpoint model

You can also load a checkpoint model directly. CarNet selects Triton for `device="cuda"` and PyTorch for `device="cpu"` by default.

```python
atoms.calc = CarnetCalculator("carnet_model.ckpt", device="cuda")
```

## Optional settings

Most users can keep the defaults. If you only need energy and forces, pass
`need_stress=False` to skip the stress calculation. You can also override the
checkpoint backend with `backend` or adjust neighbor lists with
`neighbor_backend` and `skin`.

Pass these options by keyword. For the full list of options and their defaults,
run `help(CarnetCalculator)` in Python to read the class docstring.
