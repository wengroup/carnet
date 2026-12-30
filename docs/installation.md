# Installation

Install CarNet from source to get the Python package, training scripts, and examples together.

## 1. Create an environment

Create and activate a Conda environment for CarNet:

```bash
conda create -n carnet_env 'python>=3.10'
conda activate carnet_env
```

## 2. Install PyTorch and CarNet

Install PyTorch in the active environment first. Choose the CPU build for CPU use or the CUDA build for your NVIDIA GPU. Follow the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

Clone the CarNet repository:

```bash
git clone https://github.com/mjwen/carnet.git
cd carnet
```

For NVIDIA GPUs, the `gpu` extra installs additional packages for GPU acceleration.
It requires Python 3.11 or newer and a CUDA build of PyTorch 2.10 or newer.

```bash
python -m pip install -e '.[gpu]'
```

For CPU use, install CarNet with

```bash
python -m pip install -e .
```

The `carnet/` directory you just entered is the **repository root**. Later examples use it as the starting directory for shell commands.

## 3. Verify the installation

Import CarNet and print its installed version:

```bash
python -c "import carnet; print(carnet.__version__)"
```

For LAMMPS simulations, see [Build LAMMPS for CarNet](simulation/build-lammps.md).
