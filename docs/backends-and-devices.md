# Using PyTorch, Triton, or TileLang

Whether you are training a CarNet potential or using it to calculate energies and derived quantities, you choose a device and a backend.

- **Device — CPU or GPU.** This is the hardware that runs the calculation.
- **Backend — PyTorch, Triton, or TileLang.** This is the software CarNet uses for tensor operations such as combining information from neighboring atoms.

| Backend | Supported hardware |
|---|---|
| PyTorch | CPU or GPU supported by your PyTorch installation |
| Triton | NVIDIA GPU with CUDA |
| TileLang | NVIDIA GPU with CUDA |

Choose the device in your training settings when fitting a potential. To use a trained potential, [select the backend and device when loading it in ASE](#ase-gpu).

## Train with PyTorch on one GPU

Moving a PyTorch training run from CPU to GPU only requires changing where the trainer runs. For one GPU, these are the relevant entries in the training YAML:

```yaml
execution_preset: torch
trainer:
  accelerator: gpu
  devices: 1
```

Use the same dataset, model settings, and [training command](training/train-and-evaluate.md) as before.

## When to change the backend

Start with PyTorch for a CPU or GPU run. If you are tuning performance on an RTX 5090, you can also try CarNet’s Triton or TileLang implementation. These backends can combine several tensor operations into a single GPU kernel. Compare training time and peak GPU memory on the same model, structures, and batch size to see which works best for your calculation.

CarNet provides named **execution presets** that select a backend together with the tensor operations it should use. To try one, set the top-level `execution_preset` entry in the training YAML:

| Training setup | `execution_preset` | `accelerator` in the trainer section |
|---|---|---|
| PyTorch on CPU | `torch` | `cpu` |
| PyTorch on one GPU | `torch` | `gpu` |
| Triton on an RTX 5090 | `rtx5090-triton` | `gpu` |
| TileLang on an RTX 5090 | `rtx5090-tilelang` | `gpu` |

The RTX 5090 training presets use FP32. For an FP64 accuracy baseline, use the `torch` preset with `default_dtype: float64` and `trainer.accelerator: cpu`. On resume, Lightning takes device placement from the current trainer settings.

For the single-GPU configurations, set `devices: 1`. Both specialized backends require CUDA and their respective compiler packages. For TileLang, install the `tilelang` package in your CarNet environment before selecting its preset. You can check that the compiler is available with `python -c "import tilelang"`.

### Configure operators manually

If you want to choose individual operator settings, omit `execution_preset`. The `backend` field in the `model` section then selects their implementation. Its default is `torch`. When a preset is present, its operator settings take precedence over the corresponding fields in `model`.

(ase-gpu)=
## Choose an inference backend in ASE

Pass the preset to `CarnetCalculator` when loading a trained nonmagnetic potential. Use the calculator’s `device` argument to choose the hardware. For example, if `atoms` is your ASE structure and `best.ckpt` is your checkpoint, this calculates its energy with Triton on an RTX 5090. For a complete calculation, see [Use a potential with ASE](simulation/ase.md).

```python
from carnet.ext.ase.calculator import CarnetCalculator

atoms.calc = CarnetCalculator("best.ckpt", device="cuda", execution_preset="rtx5090-triton")
energy = atoms.get_potential_energy()
```
