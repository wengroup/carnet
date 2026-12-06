# CarNet

CarNet (Cartesian Natural Tensor Networks) learns interatomic potentials and material properties from atomic structures.

[Documentation](docs/)

## Features

**Models**

- **Interatomic potentials** learn energies from atomic structures and provide derived quantities such as forces and stress.
- **Magnetic potentials** also take atomic moments as inputs, so they can distinguish spin arrangements at the same geometry. Both collinear and noncollinear moments are supported.
- **Structure–property models** predict scalar and tensor properties directly from a structure, including polarizability and elastic stiffness tensors.

**Simulators.** Load a trained potential into ASE to calculate energies and relax structures, or use it in LAMMPS through ML-IAP for energy minimization and molecular dynamics.

**Backends.** Run training and inference with PyTorch on a CPU or GPU. On NVIDIA GPUs, Triton and TileLang provide specialized kernels for CarNet’s tensor operations.

## Get started

[Installation](docs/installation.md) · [Train and evaluate a model](docs/training/train-and-evaluate.md)

## Citation

If you use CarNet in your work, please cite the CarNet paper.

> [**Atomistic machine learning with irreducible Cartesian natural tensors**](https://doi.org/10.1038/s41467-026-77263-z). Qun Chen, A. S. L. Subrahmanyam Pattamatta, Boyu Wang, David J. Srolovitz, and Mingjian Wen. *Nature Communications*, 17, 10282, 2026.

If you use the dedicated Triton or TileLang kernels, please also cite the following paper.

> [**Reusable operators for irreducible Cartesian tensor decomposition and coupling**](https://doi.org/10.1063/5.0359423). Mingjian Wen. *The Journal of Chemical Physics*, 165, 194109, 2026.
