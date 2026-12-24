---
kernelspec:
  name: python3
  display_name: Python 3
---

# Predict an elastic tensor

How much stress develops when you stretch or shear a crystal? At small strains, the elastic stiffness tensor relates the imposed strain to the change in stress, $\Delta\sigma_{ij}=C_{ijkl}\,\varepsilon_{kl}$.

This example shows how to read that response from a matrix, supply one Cartesian stiffness tensor per crystal, and train a model that predicts the matrix from atomic species, positions, and cell vectors. You can run the first example without a dataset. Training requires your own labeled crystals.

## Read a stiffness matrix

Each pair of Cartesian indices can be written as a single matrix index. This is called Voigt notation. Use a symmetric $6\times6$ stiffness matrix in the order $xx,yy,zz,yz,xz,xy$. With engineering shear strains, the last three strain entries are $2\varepsilon_{yz},2\varepsilon_{xz},2\varepsilon_{xy}$. Keep the stiffness matrix and crystal geometry in the same Cartesian frame.

For example, take a hypothetical cubic crystal with $C_{11}=200$, $C_{12}=120$, and $C_{44}=80$ GPa. Stretch it by 1% along $x$ with all other strain components fixed. The first column of the stiffness matrix determines the stress response.

```{code-cell} python
import numpy as np

C = np.diag([200., 200., 200., 80., 80., 80.])
C[:3, :3] = 120.
np.fill_diagonal(C[:3, :3], 200.)
strain = np.array([0.01, 0., 0., 0., 0., 0.])
print("Stress change (GPa):", C @ strain)
```
The crystal develops 2 GPa of axial stress and 1.2 GPa along each transverse direction. The transverse stresses arise from $C_{12}$. Lower-symmetry crystals can have additional off-diagonal couplings.

## Prepare reference labels

Each [structure record](../training/prepare-data.md) needs one full Cartesian
stiffness tensor of shape `(3, 3, 3, 3)` in the column named by `data.target_name`.
The example uses `elastic_tensor`. The loader rejects a `(6, 6)` matrix.
Keep the tensor and the crystal geometry in the same Cartesian frame and use
consistent units and relaxation conditions across crystals.

CarNet derives the natural components from `data.target_symmetry` using Natto
and prepares the Voigt matrix during preprocessing. Choose which components
contribute to the loss with `loss.representation`. This choice leaves the input
shape unchanged.

Set `data.save_processed` to `true` to save graphs and labels under
`./processed/` in the working directory. To reuse them, set the corresponding
split filenames to the generated `.pt` paths and set `save_processed` to `false`.
The same processed file supports all three losses. Natural blocks store
only $2\ell+1$ independent components per rank-$\ell$ channel. For elasticity,
the rank 0, 2 and 4 blocks contain 2, 10 and 9 values per structure, respectively.

The three losses weight errors differently. Voigt counts 36 entries, full Cartesian
counts 81 entries including symmetry copies, and natural uses the rank weights in
`loss.ratio`. Omit it for unit weights or supply all three ranks, for example
`ratio: {0: 1.0, 2: 1.0, 4: 2.0}`. The Cartesian validation metric uses Voigt entries for Voigt loss
and full Cartesian components for the other two modes.

Save the labeled structures as `train.json`, `val.json` and `test.json`.

## Train the structure model

The following commands let Python find the example training and prediction scripts while you work in the directory with your prepared JSON files. Start in the downloaded CarNet directory and replace `/path/to/your/elastic-run` with that dataset directory:

```bash
export CARNET_ROOT="$PWD"
export PYTHONPATH="$CARNET_ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd /path/to/your/elastic-run
```

The elastic model learns from whole crystals, with one stiffness tensor per structure. This example uses the supplied elasticity settings with your three JSON files and logs the errors locally. The template runs five epochs as a trial. For a fit you intend to use, follow the validation error as training progresses. The template drops incomplete training batches, so choose a batch size no larger than your training set.

```python
from pathlib import Path
import os
import yaml
from scripts.physical_tensor.train_structure import main

template = Path(os.environ["CARNET_ROOT"]) / "scripts/physical_tensor/configs/elastic.yaml"
config = yaml.safe_load(template.read_text())
for split in ("train", "val", "test"):
    config["data"][f"{split}set_filename"] = f"{split}.json"
config["trainer"]["logger"] = {
    "class_path": "lightning.pytorch.loggers.CSVLogger",
    "init_args": {"save_dir": "logs"}
}
main(config)
```

## Predict and inspect the matrix

Load the checkpoint model from the path printed after `Best checkpoint path` to predict the first test crystal’s stiffness matrix. Prediction only requires geometry and atomic numbers. The trained model must cover all elements in that file.

```python
from pathlib import Path
from pymatgen.core.elasticity.elastic import ElasticTensor
from carnet.data.dataset_phys_tensor import TensorConverter
from scripts.physical_tensor.predict_structure import predict

checkpoint = Path(input("Best checkpoint path: ").strip())
blocks = predict(Path("test.json"), checkpoint)
cartesian = TensorConverter("ijkl=jikl=klij").to_cartesian_tensor(blocks)
first_crystal = ElasticTensor(cartesian[0].cpu().numpy())
print(first_crystal.voigt.round(2))
```
Compare the predicted Cartesian tensor `cartesian[0]` with `elastic_tensor` for the same structure. For labels in GPa, both the predictions and the component errors are in GPa. Inspect longitudinal, transverse, and shear components as well as the overall MAE. A single average can hide a large error in a particular deformation mode.
