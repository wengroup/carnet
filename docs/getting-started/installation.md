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

Install [PyTorch](https://pytorch.org/get-started/locally/) in the active environment, then install CarNet from this directory:

```bash
python -m pip install -e .
```

This command installs Natto with its operator dependencies from the [Wen Group repository](https://github.com/wengroup/natto).

## 3. Verify the installation

Check that Python can load the CarNet calculator and that the example files are present:

```bash
python -c "from carnet.ext.ase.calculator import CarnetCalculator; print('CarNet calculator ready')"
ls examples/dataset/SiC.json docs/examples/sic.yaml
```

You can now [train your first potential](quickstart.md). If you plan to run simulations in LAMMPS, its installation has an [additional build step](../simulation/build-lammps.md).
