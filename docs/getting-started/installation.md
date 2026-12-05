# Install CarNet

The tutorials use both the CarNet Python package and files supplied with it, including a small silicon carbide (SiC) dataset. Install from source to get the package, data, and examples together.

## 1. Create an environment and download CarNet

In a terminal with Conda and Git available, create a Python environment and download CarNet:

```bash
conda create -n carnet 'python>=3.10'
conda activate carnet
git clone https://github.com/mjwen/carnet.git
cd carnet
```

The `carnet/` directory you just entered is the **repository root**. Later examples use it as the starting directory for shell commands.

## 2. Install PyTorch and CarNet

Install PyTorch in the active environment first. Choose the CPU build for CPU use or the CUDA build for your NVIDIA GPU. Follow the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

Then install CarNet from the repository root:

```bash
python -m pip install -e .
```

## 3. Verify the installation

Import CarNet and print its installed version:

```bash
python -c "import carnet; print(carnet.__version__)"
```

You can now [train your first potential](quickstart.md). If you plan to run simulations in LAMMPS, its installation has an [additional build step](../simulation/build-lammps.md).
