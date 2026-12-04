# Frequently asked questions

## 1. How do I train on a GPU?

The `trainer` section of your training YAML selects the device. For one GPU:

```yaml
trainer:
  accelerator: gpu
  devices: 1
```

PyTorch can run the potential on the GPU, so a configuration with `execution_preset: torch` can keep that setting. For Triton or TileLang options, see [Using PyTorch, Triton, or TileLang](backends-and-devices.md).

## 2. Do I need stress labels to train a potential?

No. You can fit a potential to energies and forces alone. Include stress when you also want to fit the response to strain and have reference stresses for that purpose. [Prepare your data](training/prepare-data.md) · [Choose what to fit](training/train-and-evaluate.md#choose-what-to-fit)

## 3. Which model can I use with ASE or LAMMPS?

Both interfaces support nonmagnetic potentials. [ASE](simulation/ase.md) loads the checkpoint (`.ckpt`) saved during training. For [LAMMPS](simulation/lammps.md), first export that checkpoint to a machine-learned interatomic potential (ML-IAP) file. To calculate energies from atomic positions and magnetic moments, use the [magnetic prediction workflow](magnetic-potentials.md).

## 4. Can I train an elastic tensor model on energies and forces?

Direct elastic tensor prediction requires a reference stiffness tensor for each training structure. The elasticity guide shows how to prepare the labels from a stiffness matrix in Voigt notation. [Predict an elastic tensor](properties/elastic-tensors.md)
