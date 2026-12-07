# Frequently asked questions

## 1. How do I train on a GPU?

The `trainer` section of your training YAML selects the device. For one GPU:

```yaml
trainer:
  accelerator: gpu
  devices: 1
```

PyTorch can run the potential on the GPU, so a configuration with `backend: torch` can keep that setting. For Triton or TileLang options, see [Using PyTorch, Triton, or TileLang](backends-and-devices.md).

## 2. Do I need stress labels to train a potential?

No. You can fit a potential to energies and forces alone. Include stress when you also want to fit the response to strain and have reference stresses for that purpose. [Prepare your data](training/prepare-data.md) · [Configure a training run](training/train-and-evaluate.md#configure-a-training-run)

## 3. Which model can I use with ASE or LAMMPS?

For a nonmagnetic potential, choose the file for your simulator:

- **ASE:** Use an [exported model](frozen-inference.md) (`.pt`) with a backend that supports your device. For example, choose PyTorch for a CPU or Triton for an NVIDIA GPU. You can also load a checkpoint model (`.ckpt`) directly. [ASE guide](simulation/ase.md)
- **LAMMPS:** Export `carnet_model.ckpt` as a LAMMPS ML-IAP model and load the resulting `carnet_model-lammps_mliap.pt`. [LAMMPS guide](simulation/lammps.md)

For structures with magnetic moments, use the [magnetic prediction workflow](magnetic-potentials.md).

## 4. Can I train an elastic tensor model on energies and forces?

Direct elastic tensor prediction requires a reference stiffness tensor for each training structure. The elasticity guide shows how to prepare the labels from a stiffness matrix in Voigt notation. [Predict an elastic tensor](properties/elastic-tensors.md)
