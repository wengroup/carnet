# Using PyTorch, Triton, or TileLang

When training a CarNet potential or using it to calculate energies and derived quantities, you choose a **device** (the CPU or GPU that runs the calculation) and a **backend** (the software that evaluates tensor operations such as combining information from neighboring atoms).

| Backend | Where to use it |
|---|---|
| PyTorch (`torch`) | CPU or a GPU supported by your PyTorch installation. |
| Triton (`triton`) | Recommended for training on NVIDIA GPUs with CUDA. |
| TileLang (`tilelang`) | NVIDIA GPU with CUDA. Install the `tilelang` package to use this backend. |

Choosing a backend by name loads its bundled **execution profile**, the settings CarNet uses to run tensor operations for your model.

:::{warning}
The Triton and TileLang execution profiles currently bundled with CarNet are tuned for speed and memory efficiency on the RTX 5090. On another NVIDIA GPU, different settings may work better. Benchmark the bundled profile with your own model and structures, and use runtime and peak GPU memory to guide any tuning.
:::

## Choose a backend for training

Set `backend` at the top of the training YAML. The trainer settings choose the hardware independently. For example, to train with Triton on one NVIDIA GPU:

```yaml
backend: triton
trainer:
  accelerator: gpu
  devices: 1
```

To use PyTorch on the same GPU, change only `backend` to `torch`. For CPU training, use `backend: torch` and `accelerator: cpu`. The [training command](training/train-and-evaluate.md) is the same in each case.

(ase-gpu)=
## Choose a backend for inference

Choose the backend when you [export a model](frozen-inference.md). When you [load a checkpoint in ASE](simulation/ase.md), CarNet defaults to Triton on CUDA and PyTorch on CPU. Use `backend` to override this choice.

### Batch prediction from Python

Use the same device and backend arguments in both prediction scripts. From the CarNet source directory, import `predict` from `scripts.ip` for nonmagnetic structures or from `scripts.ip_magnetic` for magnetic structures.

| Model file | When you omit `backend` | What you can pass explicitly |
|---|---|---|
| Training checkpoint (`.ckpt`) | Reuse the checkpoint's saved execution settings. | `"torch"`, `"triton"`, `"tilelang"`, or the path to a custom execution profile ending in `.yaml` or `.yml`. |
| Exported potential (`.pt`) | Use the backend and profile selected at export. | The recorded backend name, to check that the file uses the backend you expect. |

`map_location` defaults to `"cpu"`. To evaluate a checkpoint on CPU, select `backend="torch"` explicitly if it was trained with a CUDA backend. For Triton or TileLang, set `map_location="cuda"` or a device index such as `"cuda:1"`.

```python
from pathlib import Path
from scripts.ip import predict

structures = Path("structures.json")
cpu = predict.main(structures, Path("best.ckpt"), map_location="cpu", backend="torch")
gpu = predict.main(structures, Path("best.ckpt"), map_location="cuda", backend="triton")

# For a potential exported with Triton, select the device and use the embedded profile.
exported = predict.main(structures, Path("best_backend-triton_freeze-yes.pt"), map_location="cuda")
```
