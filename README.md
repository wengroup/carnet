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

**3. Install `natt`**

```bash
pip install git+https://github.com/mjwen/natt.git
```

**4. Clone and install CarNet**

```bash
git clone https://github.com/mjwen/carnet.git
cd carnet
pip install -e .
```

To include optional dependencies for testing:

```bash
pip install -e ".[test]"
```

## Features

- **Interatomic potentials**: train machine learning interatomic potentials with interfaces for:
  - [ASE](https://wiki.fysik.dtu.dk/ase) via a calculator
  - [LAMMPS](https://www.lammps.org) via the [MLIAP](https://docs.lammps.org/Build_extras.html#ml-iap) package
- **Tensorial properties**: predict tensorial properties (e.g. polarizability, dielectric tensors, elastic tensors) of molecules and materials

## Citation

If you use CarNet in your work, please cite:

```bibtex
@article{chen2025carnet,
  title   = {Atomistic Machine Learning with Cartesian Natural Tensors},
  author  = {Qun Chen and A. S. L. Subrahmanyam Pattamatta and David J. Srolovitz and Mingjian Wen},
  year    = {2025},
  eprint  = {2510.04015},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.mtrl-sci},
  doi     = {10.48550/arXiv.2510.04015},
}
```
