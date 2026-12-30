# NMR shielding tensors

CarNet predicts a separate Cartesian shielding tensor for each labeled atom.
Each tensor is a 3 × 3 matrix and can be nonsymmetric.

## Prepare the labels

In each structure record, store the matrices in `shielding_tensor_full` in atom order.
For a structure with N atoms, the array has shape `(N, 3, 3)`.

If only some atoms have labels, add an `atomic_selector` mask with one entry per atom.
For example, `[1, 0, 1]` selects the first and third atoms. Supply just those two
matrices in that order, giving an array of shape `(2, 3, 3)`. Boolean masks work too.

## Train an atomic model

Save [`train_atomic.py`](../../scripts/physical_tensor/train_atomic.py) and
[`nmr_shielding.yaml`](../../scripts/physical_tensor/configs/nmr_shielding.yaml)
in the same directory. In the YAML file, set `data.trainset_filename`,
`data.valset_filename`, and `data.testset_filename` to your dataset paths.
If your label column has a different name, set `data.target_name` to match it.

Run the following command from that directory.

```bash
python train_atomic.py nmr_shielding.yaml
```
