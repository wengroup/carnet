# Elastic tensors

CarNet can predict tensors for individual atoms or for a structure as a whole. For example, an atomic model can predict an NMR shielding tensor for each atom, while a structure model can predict one elastic stiffness tensor for an entire crystal.

Here, we use elastic stiffness to illustrate how to train a structure model and make predictions. The stiffness tensor describes how a crystal responds to small strains. CarNet predicts it from the atomic species, positions, and cell vectors.

The [examples for other tensors](#train-on-other-tensors) cover dipole moments, polarizability, NMR shielding, and atomic scalars.

## Train a structure model

We use 100 cubic crystals to demonstrate the training workflow. The example uses the same crystals for training, validation, and testing. For an estimate of accuracy on new crystals, use independent validation and test sets.

The links below show each file’s path from the CarNet repository root. Save all four files in one working directory using just the filenames.

- [`examples/dataset/elastic_tensor.json`](../../examples/dataset/elastic_tensor.json) pairs each crystal structure with its reference stiffness tensor.
- [`scripts/physical_tensor/configs/elastic.yaml`](../../scripts/physical_tensor/configs/elastic.yaml) configures the model to compare predicted and reference stiffness matrices in Voigt notation.
- [`scripts/physical_tensor/train_structure.py`](../../scripts/physical_tensor/train_structure.py) trains the model and selects the best checkpoint.
- [`scripts/physical_tensor/predict_structure.py`](../../scripts/physical_tensor/predict_structure.py) uses the trained model to predict elastic tensors.

The example trains for five epochs on CPU using PyTorch (`backend: torch`). To train with Triton on one NVIDIA GPU with CUDA, update the following settings in `elastic.yaml`. Keep the other settings under `trainer` unchanged.

```yaml
backend: triton
trainer:
  accelerator: gpu
  devices: 1
```

To use PyTorch on the same GPU, keep `backend: torch`. These settings apply to both atomic and structure models.

From your working directory, run

```bash
python train_structure.py elastic.yaml
```

In the prediction example below, replace `path/to/your/checkpoint.ckpt` with the path printed after `Best checkpoint path`. It identifies the model with the lowest validation mean absolute error.

## Predict elastic tensors

We can now use `predict_structure.py` to predict a stiffness tensor for each crystal in the dataset. For new crystals, supply the same [structure fields](../training/prepare-data.md) and use a model that covers their elements. Prediction requires no reference tensors.

The script returns tensor components grouped by rank. Here, we convert them to Cartesian tensors and print the first crystal’s 6 × 6 stiffness matrix in Voigt notation. Start Python in the same working directory.

```python
from pathlib import Path

from pymatgen.core.elasticity.elastic import ElasticTensor

from carnet.data.dataset_phys_tensor import TensorConverter
from predict_structure import predict

structures = Path("elastic_tensor.json")
checkpoint = Path("path/to/your/checkpoint.ckpt")
blocks = predict(structures, checkpoint)
stiffness = TensorConverter("ijkl=jikl=klij").to_cartesian_tensor(blocks)
print(ElasticTensor(stiffness[0].numpy()).voigt.round(2))
```

The rows and columns correspond to $xx, yy, zz, yz, xz, xy$, in that order. The first column gives the stress response to a strain along $x$ with all other strain components held fixed. For example, if $C_{11}=200$ GPa, a 1% strain along $x$ increases the axial stress by 2 GPa.

### Choose a backend for inference

By default, `predict` uses PyTorch on CPU, even if you trained with Triton. You can use the same checkpoint with either backend. To run inference with Triton on an NVIDIA GPU, replace the `predict` call above with

```python
blocks = predict(structures, checkpoint, map_location="cuda", backend="triton")
```

For PyTorch on the same GPU, use `map_location="cuda"` and `backend="torch"`.

## Train on your own crystals

Add an `elastic_tensor` field to each structure record. CarNet reads a Cartesian tensor of shape `(3, 3, 3, 3)` and converts it to Voigt notation for the example loss. If your reference values are already in a 6 × 6 Voigt matrix, use pymatgen to prepare the JSON field.

```python
from pymatgen.core.elasticity.elastic import ElasticTensor

record["elastic_tensor"] = ElasticTensor.from_voigt(matrix).tolist()
```

Keep each tensor in the same Cartesian frame as its crystal structure. Use consistent units and relaxation conditions across the dataset.

Set the training, validation, and test paths in `elastic.yaml` to your own files and run the same training command.

## Train on other tensors

Choose the training script according to what each reference label describes. Use [`train_structure.py`](../../scripts/physical_tensor/train_structure.py) for a property of the whole structure and [`train_atomic.py`](../../scripts/physical_tensor/train_atomic.py) for a property of individual atoms.

The CarNet source directory contains example configurations under `scripts/physical_tensor/configs/`.

| Property | Type | Tensor rank | Configuration |
|---|---|---|---|
| Dipole moment | Structure | 1 (vector) | [`dipole_moment.yaml`](../../scripts/physical_tensor/configs/dipole_moment.yaml) |
| Polarizability | Structure | 2 (symmetric) | [`polarizability.yaml`](../../scripts/physical_tensor/configs/polarizability.yaml) |
| NMR shielding | Atomic | 2 | [`nmr_shielding.yaml`](../../scripts/physical_tensor/configs/nmr_shielding.yaml) |
| Atomic scalar | Atomic | 0 (scalar) | [`atomic_scalar.yaml`](../../scripts/physical_tensor/configs/atomic_scalar.yaml) |

Each configuration specifies the expected label shape and symmetry. Set the dataset paths and target column to match your data. For example, to train an NMR shielding model, run the following command from the directory containing the script and your edited configuration.

```bash
python train_atomic.py nmr_shielding.yaml
```
