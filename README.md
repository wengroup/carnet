# CarNet

Cartesian Natural Tensor Networks - atomistic machine learning for interatomic
potentials, scalar properties, tensorial properties and beyond.

## Installation

**1. Create a conda environment** (recommended)

```bash
conda create -n carnet python=3.11
conda activate carnet
```

**2. Install PyTorch**

Follow the [official PyTorch installation guide](https://pytorch.org/get-started/locally)
to install PyTorch for your platform and CUDA version.

**3. Clone and install CarNet**

Installing CarNet also installs Natto with its tensor operations (`natto[ops]`).

```bash
git clone https://github.com/mjwen/carnet.git
cd carnet
pip install -e .
```

To include optional dependencies for testing:

```bash
pip install -e ".[test]"
```

The legacy full-storage comparison tests and the historical natural tensor product
example also require `natt`:

```bash
pip install git+https://github.com/mjwen/natt.git
```

## Features

- **Interatomic potentials**: train machine learning interatomic potentials with interfaces for:
  - [ASE](https://wiki.fysik.dtu.dk/ase) via a calculator
  - [LAMMPS](https://www.lammps.org) via the [MLIAP](https://docs.lammps.org/Build_extras.html#ml-iap) package
- **Tensorial properties**: predict tensorial properties (e.g. polarizability, dielectric tensors, elastic tensors) of molecules and materials

## Citation

If you use CarNet in your work, please cite:

```bibtex
@article{chen2026carnet,
  title   = {Atomistic machine learning with irreducible {Cartesian} natural tensors},
  author  = {Qun Chen and A. S. L. Subrahmanyam Pattamatta and Boyu Wang and David J. Srolovitz and Mingjian Wen},
  journal = {Nature Communications},
  year    = {2026},
  volume  = {17},
  pages   = {10282},
  doi     = {10.1038/s41467-026-77263-z},
}
```
