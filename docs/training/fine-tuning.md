# Finetune a pretrained model

If you already have a CarNet potential for your elements, you can adapt it to new reference calculations. For example, you might have additional structures near a defect that was poorly represented in the original training data. Finetuning starts from the model’s learned weights and updates them using your new structures.

You need a pretrained checkpoint model (`.ckpt`) and [labeled structures](prepare-data.md) containing elements it covers.

## Configure finetuning

Start from a training YAML and set `checkpoint_path` to the pretrained checkpoint. It supplies the learned weights, architecture, element mapping, and neighborhood cutoff. Use `model: {}`, omit `data.atomic_number`, and set `data.r_cut: null` to inherit those settings.

Point the dataset paths to your new labeled structures and choose a separate output directory for the finetuned checkpoint. A smaller optimizer learning rate lets you adjust the pretrained weights gradually. Run `scripts/ip/finetune.py` with the edited YAML.

## Example: finetune a SiC checkpoint

This example uses a SiC checkpoint at `sic-run/carnet_model.ckpt` and the bundled training YAML. From the repository root, make a separate directory for the new checkpoint and copy the example settings into it:

```bash
mkdir sic-finetune
cd sic-finetune
cp ../docs/examples/sic.yaml finetune.yaml
```

In `finetune.yaml`, remove the explicit `atomic_number` list, set the learning rate to `0.0001`, and change the following entries, keeping the other data settings:

```yaml
checkpoint_path: ../sic-run/carnet_model.ckpt
model: {}
data:
  r_cut: null
```

From `sic-finetune/`, run:

```bash
python ../scripts/ip/finetune.py finetune.yaml
```

With these settings, the finetuned checkpoint selected on validation data is saved as `sic-finetune/carnet_model.ckpt`.
