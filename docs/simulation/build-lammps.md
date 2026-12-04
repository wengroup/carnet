# Build LAMMPS for CarNet

LAMMPS calls CarNet through its machine-learned interatomic potential interface (ML-IAP). If your cluster provides a LAMMPS installation with Python-enabled ML-IAP and GPU acceleration through Kokkos, go directly to [Run a potential in LAMMPS](lammps.md). Use this page to build those features when you need your own executable.

## Prepare the build environment

You will need a C++ compiler, CMake, a CUDA toolkit and driver compatible with your GPU, and an MPI installation for launching LAMMPS. Keep the same Python environment active while compiling and running the simulation.

```bash
conda create -n carnet-lammps python
conda activate carnet-lammps
```

## Install the Python dependencies

### PyTorch
Install the version matching your CUDA driver following the [official PyTorch guide](https://pytorch.org/get-started/locally/).

### Python packages for ML-IAP
Install `cython`, `numpy`, and `cupy`. For `cupy`, ensure you install the version corresponding to your CUDA toolkit (e.g., `cupy-cuda12x` for CUDA 12.x). Refer to the [official CuPy installation guide](https://docs.cupy.dev/en/stable/install.html) for more details.

```bash
pip install cython numpy cupy-cuda12x
```

## Compile LAMMPS

On a cluster, load the compiler, CUDA, and MPI modules you will use for the simulation. Start a separate build directory in the LAMMPS source tree:

```bash
git clone -b stable https://github.com/lammps/lammps.git
cd lammps
mkdir build && cd build
cp ../cmake/presets/kokkos-cuda.cmake .
```

The CUDA preset enables Kokkos to run on the GPU. The additional options below build the ML-IAP interface and let it load the exported CarNet model through Python. On a build node with the target GPU, Kokkos can detect the architecture:

```bash
cmake -C kokkos-cuda.cmake \
  -D CMAKE_BUILD_TYPE=Release \
  -D CMAKE_INSTALL_PREFIX=$(pwd)/../install \
  -D BUILD_MPI=ON \
  -D PKG_ML-IAP=ON \
  -D PKG_ML-SNAP=ON \
  -D PKG_PYTHON=ON \
  -D MLIAP_ENABLE_PYTHON=ON \
  -D BUILD_SHARED_LIBS=ON \
  ../cmake
```

If you compile on a login node without a GPU, specify the architecture of the GPU where you will run. For example, for an A100 add `-D Kokkos_ARCH_AMPERE80=ON` to the CMake command. [LAMMPS Kokkos build options](https://docs.lammps.org/Build_extras.html#kokkos)

### Install the executable and Python packages

From the configured build directory, install both LAMMPS and its Python package:

```bash
cmake --build . --parallel
cmake --install .
make install-python
```

LAMMPS also needs to import CarNet when it loads the model. In the same Python environment, run `python -m pip install -e .` from the CarNet source directory you downloaded during [installation](../getting-started/installation.md).

## Check the installation

The build commands install the executable in the LAMMPS source tree under `install/bin/lmp`. Add that directory to your shell’s `PATH`, or use the full executable path in the launch command. Then [calculate the energy and forces of one SiC structure](lammps.md) to check the complete setup.
