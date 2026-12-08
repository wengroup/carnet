# Train and evaluate a model

Training fits a potential to reference energies and, where available, reference values for derived quantities. Validation structures help you choose which training epoch to keep. A separate test set lets you measure how accurately that model predicts structures it has never seen.

## Example: fit energies and forces for SiC

The [example training configuration (sic.yaml)](../examples/sic.yaml) fits ten silicon carbide structures from `examples/dataset/SiC.json`. It covers carbon and silicon (`atomic_number: [6, 14]`) and uses a 5 Å cutoff. From the CarNet repository root, run:

```bash
mkdir sic-run
cd sic-run
python ../scripts/ip/train.py ../docs/examples/sic.yaml
```

The example runs for 20 epochs on CPU and saves the checkpoint with the lowest validation force error as `carnet_model.ckpt` in the run directory. All three splits use the same ten structures to demonstrate the workflow. Use independent validation and test structures to measure accuracy on new data.

## Configure a training run

For your own fit, copy `docs/examples/sic.yaml` and edit its training settings. In the `data` section, set `trainset_filename`, `valset_filename`, and `testset_filename` to your [prepared datasets](prepare-data.md). Relative paths are resolved from the directory where you launch training. List the atomic numbers of your elements under `atomic_number`.

- **Training targets.** Select the available reference quantities with `target_names`. The weights in `loss` control how much energies, forces, and stress contribute to the fit. For an energy-only fit, select `[energy]`, set the force and stress weights to zero, and monitor a validation energy metric such as `val_ema/mae_e` when selecting a checkpoint.
- **Atomic neighborhood.** The cutoff (`r_cut`, in Å) determines which neighbors contribute within each interaction layer. A larger cutoff includes more neighbors and increases memory use.
- **Batch size.** Smaller training batches (`train_batch_size`) use less memory.
- **Training duration.** Set `max_epochs` in the trainer. If you want a cosine learning-rate schedule to span the whole run, set its `T_max` to the same number of epochs.

Launch `scripts/ip/train.py` with your YAML file as its argument. After training, CarNet evaluates the checkpoint with the best validation score on your test structures. Look for `Best model test results` for the errors and `Best checkpoint path` for the corresponding model.

## Choose a training backend

The SiC example uses PyTorch on CPU. For training on NVIDIA GPUs, we recommend Triton, which uses specialized GPU kernels for CarNet’s tensor operations. Set `backend: triton` at the top of your training YAML and select `accelerator: gpu` and `devices: 1` under `trainer`. For other hardware and backend options, see [Using PyTorch, Triton, or TileLang](../backends-and-devices.md).

## Which checkpoint model should I use?

| Goal | What to use |
|---|---|
| [Export a model for inference](../frozen-inference.md) or [finetune the model](fine-tuning.md) | The file printed after `Best checkpoint path` contains the model selected on validation data. |
| Resume training | Set the top-level `checkpoint_path` to the saved checkpoint from which you want to resume, then run the same training command. |

To evaluate new structures with the selected checkpoint, see [batch prediction from Python](../backends-and-devices.md#batch-prediction-from-python).
