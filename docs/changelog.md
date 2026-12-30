# Changelog

## Unreleased

### Changed

- **Breaking change.** [Install Natto from GitHub](installation.md) before installing
  CarNet. CarNet no longer installs a pinned version of Natto automatically.

## [0.3.0](https://github.com/wengroup/carnet/releases/tag/v0.3.0) - 2026-12-30

### Added

- CarNet now builds ASE neighbor lists directly on NVIDIA GPUs using
  **NVIDIA ALCHEMI** by default. [Install the GPU extra](installation.md)
  to use ALCHEMI. On CPUs, CarNet continues to use `matscipy`.

  In an ASE benchmark with 16,384 silicon atoms on one RTX 5090, switching
  from CPU neighbor lists (`matscipy`) to GPU neighbor lists (ALCHEMI)
  reduced the average time to calculate energy and forces from 242 ms to
  33 ms per structure, a speedup of **more than 5×**. Both runs evaluated the model
  on the GPU.

### Changed

- **Breaking change.** [`CarnetCalculator`](simulation/ase.md) now requires
  a device. Use `device="cuda"` for an NVIDIA GPU or `device="cpu"` for a CPU.
  Pass optional arguments by keyword, for example `need_stress=False`.
- When loading a checkpoint, `CarnetCalculator` now defaults to Triton on CUDA
  and PyTorch on CPU. Use `backend` to override this choice.

## [0.2.0](https://github.com/wengroup/carnet/releases/tag/v0.2.0) - 2026-12-25

### Added

- Select inversion parity for each output rank with `output_signature`.
- Train and predict with PyTorch or Triton. Atomic selectors accept Boolean
  masks and integer masks containing zeros and ones.

### Changed

- Atomic and structure tensor models now use full Cartesian tensors as training
  targets. CarNet computes the natural tensor decomposition internally.

See the [elastic tensor example](physical_tensor/elastic-tensors.md) for a complete
training and prediction workflow.
