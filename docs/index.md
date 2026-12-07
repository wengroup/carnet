# CarNet Documentation

CarNet (Cartesian Natural Tensor Networks) learns interatomic potentials and material properties from atomic structures. See [Installation](installation.md) for setup.

## Models

- **Interatomic potentials** predict energies and derived quantities such as forces and stress. [Train and evaluate a model](training/train-and-evaluate.md)
- **Magnetic interatomic potentials** take atomic positions and magnetic moments as inputs. Use collinear or noncollinear moments to compare the energies of different spin arrangements. [Train and use a magnetic potential](magnetic-potentials.md)
- **Structure–property models** predict scalar or tensor properties directly from a structure. The elastic tensor example predicts how a crystal responds to strain. [Predict an elastic tensor](properties/elastic-tensors.md)

## Simulators

Use a trained potential as an ASE calculator or load it in LAMMPS through ML-IAP. [Use in ASE](simulation/ase.md) · [Use in LAMMPS](simulation/lammps.md)

## Backends and devices

For training and inference, PyTorch runs on CPUs and GPUs. On NVIDIA GPUs, you can also use Triton or TileLang for specialized tensor operations. [Choose a backend and device](backends-and-devices.md)
