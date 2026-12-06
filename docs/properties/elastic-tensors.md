---
kernelspec:
  name: python3
  display_name: Python 3
---

# Predict an elastic tensor

How much stress develops when you stretch or shear a crystal? At small strains, the elastic stiffness tensor relates the imposed strain to the change in stress, $\Delta\sigma_{ij}=C_{ijkl}\,\varepsilon_{kl}$.

This example shows how to read that response from a matrix, prepare one reference matrix per crystal, and train a model that predicts the matrix from atomic species, positions, and cell vectors. You can run the first two examples without a dataset. Training requires your own labeled crystals.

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
The crystal develops 2 GPa of axial stress and 1.2 GPa along each transverse direction. The transverse stresses arise from $C_{12}$. For a lower-symmetry crystal, supply the full reference matrix, including its off-diagonal couplings.

## Prepare reference labels

Pair each crystal geometry with a reference stiffness matrix in the same Cartesian frame. Use consistent units and relaxation conditions across crystals. Allowing atoms to relax after each strain can give a different stiffness from holding their internal coordinates fixed.

Each [structure record](../training/prepare-data.md) stores that one measurement in two forms. The Voigt matrix (`elastic_tensor_voigt`) is the training target. CarNet also uses components grouped by tensor rank (`elastic_tensor_natural`) to report errors. The example derives both from the same matrix and checks that the conversion recovers it.


```{code-cell} python
import numpy as np
import torch
from pymatgen.core.elasticity.elastic import ElasticTensor
from carnet.data.convert import Converter

converter = Converter("ijkl=jikl=klij")

def natural_label(voigt):
    stiffness = ElasticTensor.from_voigt(np.asarray(voigt))
    cartesian = torch.tensor(np.array(stiffness), dtype=torch.float64).unsqueeze(0)
    blocks = converter.to_natural_tensor(cartesian)
    torch.testing.assert_close(converter.to_ordinary_tensor(blocks), cartesian)

    return {rank: block.tolist() for rank, block in blocks.items()}

print({rank: np.shape(block) for rank, block in natural_label(C).items()})
```
The three blocks contain two scalar channels, two rank-two channels, and one rank-four channel. Together they encode the 21 independent components of a general elastic stiffness tensor with the usual minor and major symmetries.

To prepare your own dataset, save the `natural_label` definition and its imports in a Python script, followed by the loop below. Place your reference structures in three files named `train-raw.json`, `val-raw.json`, and `test-raw.json`. Run the script in that directory to write the corresponding training, validation, and test files.

```python
import pandas as pd

for split in ("train", "val", "test"):
    rows = pd.read_json(f"{split}-raw.json")
    rows["elastic_tensor_natural"] = rows["elastic_tensor_voigt"].map(natural_label)
    rows.to_json(f"{split}.json", double_precision=15)
```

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

Load the checkpoint model from the path printed after `Best checkpoint path` to predict the first test crystal’s stiffness matrix. The prediction helper reads a labeled file containing `elastic_tensor_natural`. The trained model must cover all elements in that file.

```python
from pathlib import Path
from pymatgen.core.elasticity.elastic import ElasticTensor
from carnet.data.convert import Converter
from scripts.physical_tensor.predict_structure import predict

checkpoint = Path(input("Best checkpoint path: ").strip())
blocks = predict("elastic_tensor_natural", Path("test.json"), checkpoint)
cartesian = Converter("ijkl=jikl=klij").to_ordinary_tensor(blocks)
first_crystal = ElasticTensor(cartesian[0].cpu().numpy())
print(first_crystal.voigt.round(2))
```
Compare the resulting matrix with `elastic_tensor_voigt` for the same structure. For labels in GPa, both the predictions and the component errors are in GPa. Inspect longitudinal, transverse, and shear components as well as the overall MAE. A single average can hide a large error in a particular deformation mode.
