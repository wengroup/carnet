# Installation

Install CarNet from source to get the Python package, training scripts, and examples together.

## 1. Create an environment

Create and activate a Conda environment for CarNet:

```bash
conda create -n carnet_env 'python>=3.11'
conda activate carnet_env
```

## 2. Install PyTorch

Install PyTorch in the active environment first. Choose the CPU build for CPU use or the CUDA build for your NVIDIA GPU. Follow the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

## 3. Install natto and CarNet

CarNet uses natto for Cartesian tensor operations. Install it from GitHub.
The package named `natto` on PyPI is unrelated.

```bash
git clone https://github.com/wengroup/natto.git
pip install -e ./natto
```

Clone the CarNet repository:

```bash
git clone https://github.com/wengroup/carnet.git
```

For NVIDIA GPUs, the `gpu` extra installs additional packages for GPU acceleration.
It requires Python 3.11 or newer and a CUDA build of PyTorch 2.10 or newer.

```bash
pip install -e './carnet[gpu]'
```

For CPU use, install CarNet with

```bash
pip install -e ./carnet
```

## 4. Verify the installation

Run both commands in the active Conda environment.

```bash
python -c "import natto; print('natto', natto.__version__)"
python -c "import carnet; print('CarNet', carnet.__version__)"
```

Each command should print the package name and version without errors.
For example, you might see

```text
natto 0.1.0
CarNet 0.3.0
```

Your version numbers may differ.

For LAMMPS simulations, see [Build LAMMPS for CarNet](simulation/build-lammps.md).
