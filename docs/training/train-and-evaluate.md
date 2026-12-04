# Train and evaluate a potential

Training fits a potential to reference energies and, where available, reference values for derived quantities. Validation structures help you choose which training epoch to keep. A separate test set lets you measure how accurately that model predicts structures it has never seen.

Start with your [prepared dataset](prepare-data.md). CarNet reads its training settings from a YAML file, a text file in which indentation groups related settings. The example supplied with CarNet already contains a working model and optimizer. You can copy it and edit the parts that describe your calculation.

## Connect your data

Start in the CarNet source directory you downloaded during [installation](../getting-started/installation.md). Make a directory for this run and copy the silicon carbide (SiC) example settings into it:

```bash
mkdir my-fit
cd my-fit
cp ../docs/examples/sic.yaml train.yaml
```

Two things tie the template to silicon carbide: the dataset paths and the elements. In the `data` section, filenames are relative to the directory where you launch training. The `atomic_number` list describes the elements your potential covers, for example `[6, 14]` for SiC or `[26]` for iron.

## Choose what to fit

- **Training targets.** Energies distinguish more favorable structures from less favorable ones. Forces constrain how energy changes with atomic positions, and stress constrains how it changes with strain. Choose the reference quantities available in your dataset (`data.target_names`). The weights in `loss` control how much each quantity contributes to the fit.
- **Atomic neighborhood.** The cutoff (`r_cut`, in Å) determines which neighbors an atom receives information from in each interaction layer. A larger cutoff includes more neighbors and increases memory use. The SiC example uses 3.5 Å.
- **Batch size.** The trainer groups structures for each update. Smaller batches (`train_batch_size`) use less memory. See [Using PyTorch, Triton, or TileLang](../backends-and-devices.md) for device and backend choices.
- **Training duration.** One epoch is one pass over the training set. The example reduces the learning rate over 20 epochs. To stretch that schedule over a longer run, increase both the number of epochs (`max_epochs`) and the duration of the cosine schedule (`T_max`).

For an **energy-only fit**, select `target_names: [energy]` and set `forces_ratio: 0.0` in the SiC template. Choose the best epoch by validation energy error: in the `ModelCheckpoint` callback, use `monitor: val_ema/mae_e`. A dataset without force labels cannot provide the template’s usual force error.

## Run training and read the errors

From `my-fit/`, run:

```bash
python ../scripts/ip/train.py train.yaml
```

The trainer writes metrics to a CSV file under `logs/lightning_logs/`. The example selects the epoch with the smallest validation error in the forces. Look for these quantities in the output:

| Metric | How to read it with the example settings |
|---|---|
| `val_ema/mae_f` | Mean absolute error per Cartesian force component, in eV/Å, on the validation structures. The `ema` in the metric name identifies the model with exponentially averaged weights. |
| `test_ema/mae_e` | Mean absolute error in energy per atom, in eV/atom, for the selected model on the test structures. |
| `test_ema/mae_f` | Mean absolute force-component error on those same test structures. |

## Which checkpoint should I use?

| Goal | What to use |
|---|---|
| Run an [ASE calculation](../simulation/ase.md) or [finetune the model](fine-tuning.md) | The file printed after `Best checkpoint path` contains the model selected on validation data. |
| Resume training | Set the top-level `checkpoint_path` to the saved checkpoint from which you want to resume, then run the same training command. |
