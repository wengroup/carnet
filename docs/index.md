# CarNet user guide

CarNet (Cartesian Natural Tensor Networks) learns interatomic potentials and material properties from atomic structures. For a first calculation, [install CarNet](getting-started/installation.md) and train a potential on the bundled silicon carbide dataset in the [SiC quickstart](getting-started/quickstart.md).

## Models

- **Interatomic potentials** predict energies and derived quantities such as forces and stress. [Train and evaluate a potential](training/train-and-evaluate.md)
- **Magnetic interatomic potentials** take atomic positions and magnetic moments as inputs. Use collinear or noncollinear moments to compare the energies of different spin arrangements. [Train and use a magnetic potential](magnetic-potentials.md)
- **Structure–property models** predict scalar or tensor properties directly from a structure. The elastic tensor example predicts how a crystal responds to strain. [Predict an elastic tensor](properties/elastic-tensors.md)

## Simulators

Use ASE to relax a structure with a trained potential, or export the potential to LAMMPS for molecular dynamics. [Use a potential with ASE](simulation/ase.md) · [Run a potential in LAMMPS](simulation/lammps.md)

## Backends and devices

For training and inference, PyTorch runs on CPUs and GPUs. On NVIDIA GPUs, you can also use Triton or TileLang for specialized tensor operations. [Choose a backend and device](backends-and-devices.md)
