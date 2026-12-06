# Faster inference with a frozen model

A trained CarNet model is typically saved as a **checkpoint model** with the `.ckpt` extension, for example `carnet_model.ckpt`. For faster inference on an NVIDIA GPU, it can be exported as a **frozen model** with the `.pt` extension, for example `carnet_frozen.pt`.

The frozen model uses cubic splines to evaluate the learned interactions between neighbors more efficiently. This can speed up molecular dynamics simulations, where forces are evaluated at every time step.

## Export the model

Run this command in the directory containing `carnet_model.ckpt`:

```bash
python -m carnet.model.frozen carnet_model.ckpt carnet_frozen.pt --weights ema
```

This creates `carnet_frozen.pt` using the checkpoint’s exponentially averaged weights. You can export on a CPU before moving the file to your GPU machine.

## Use the model

- **ASE:** Use `carnet_frozen.pt` with the [CarNet ASE calculator](ase.md) for a nonmagnetic potential.
- **LAMMPS:** Start from `carnet_model.ckpt` and [export a LAMMPS ML-IAP model](lammps.md).

If your calculation calls the CarNet model itself, load the frozen model on the GPU:

```python
from carnet.model.frozen import load_potential_frozen

model = load_potential_frozen("carnet_frozen.pt", device="cuda")
```
