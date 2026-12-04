# Finetune a pretrained model

If you already have a CarNet potential for your elements, you can adapt it to new reference calculations. For example, you might have additional structures near a defect that was poorly represented in the original training data. Finetuning starts with the learned weights and produces a new potential that you can compare with the original.

You need the pretrained model’s checkpoint (`.ckpt`) and [labeled structures](prepare-data.md) containing elements it covers. The example below uses the [SiC quickstart](../getting-started/quickstart.md) files so you can try the procedure before bringing your own data.

## Set up a new run

From the repository root, make a separate directory for the new checkpoint and copy the example settings into it:

```bash
mkdir sic-finetune
cd sic-finetune
cp ../docs/examples/sic.yaml finetune.yaml
```

### What carries over from the pretrained model?

The checkpoint supplies the learned weights, architecture, element mapping, and neighborhood cutoff. Your new reference calculations determine what the potential learns next. For example, to improve predictions near a defect, use structures that sample the defect and its surroundings.

In the copied SiC settings, the following entries reuse the pretrained model. They are an excerpt from `finetune.yaml`. Keep the dataset and training settings, omit the explicit `atomic_number` list, and use an empty `model` section so the architecture comes from the checkpoint.

```yaml
checkpoint_path: ../sic-run/best.ckpt
model: {}
data:
  r_cut: null
```

For your own fit, point the dataset paths to your labeled structures. A smaller learning rate lets you adjust the pretrained weights gradually. For this example, use `0.0001` as the optimizer learning rate.

## Fit and compare the models

From `sic-finetune/`, run:

```bash
python ../scripts/ip/finetune.py finetune.yaml
```

Training starts a new optimizer and learning-rate schedule. The script writes `best.ckpt` in this directory and prints the path to the checkpoint selected on validation data. Keep the pretrained checkpoint in its original directory so you can compare the two models.

To measure the effect of finetuning, evaluate both models on the same held-out structures. Compare the energy error per atom and the force error per component. If you need the model to retain its performance under the original conditions, evaluate both there as well. [Evaluate a model with ASE](../simulation/ase.md)
