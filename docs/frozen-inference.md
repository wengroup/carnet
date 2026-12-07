# Faster and memory-efficient inference

A trained CarNet potential is typically saved as a **checkpoint model**, such as `carnet_model.ckpt`. For production calculations, convert the checkpoint to an **exported model** (`.pt`). The exported model can run substantially faster and use less memory.

## Export the model

To export a checkpoint for inference on an NVIDIA GPU, run:

```bash
python -m carnet.inference.export carnet_model.ckpt --backend triton --freeze yes --weights ema
```

- **`--backend`** selects the implementation used for inference. Choose it for the machine that will run the model. For example, use `triton` for an NVIDIA GPU or `torch` for a CPU. You can also pass the path to a custom execution profile. See [Using PyTorch, Triton, or TileLang](backends-and-devices.md).
- **`--freeze`** controls how the model evaluates distance-dependent interactions. The default, `yes`, uses float32 checkpoint weights to build cubic spline tables. Looking up values in these tables can be faster and use less peak memory than evaluating the radial networks for every neighbor. Use `--freeze no` to keep the original networks.
- **`--weights ema`** selects the checkpoint’s exponentially averaged weights. Omit this option to use the checkpoint’s running weights.

The command prints the output path, here `carnet_model_backend-triton_freeze-yes.pt`. You can export on CPU and transfer the file to your GPU machine.

## Use the exported model

To load the exported model in Python, pass the file and device to `load_potential`. The loader reads the backend from the file.

```python
from carnet.inference.export import load_potential

model = load_potential("carnet_model_backend-triton_freeze-yes.pt", device="cuda")
```

To enable PyTorch compilation on the first evaluation, pass `compile=True` to `load_potential`.

For simulations, see [Use in ASE](simulation/ase.md) to attach the exported model to a structure, or [Use in LAMMPS](simulation/lammps.md) to export an ML-IAP model from the checkpoint.
