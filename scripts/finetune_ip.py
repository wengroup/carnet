"""Finetune an interatomic potential from a pretrained checkpoint.

Unlike training from scratch, finetuning reuses the pretrained architecture and
weights. Dataset-derived quantities default to their checkpoint values, while
``atomic_energy_shift``, ``atomic_energy_scale``, ``num_average_neigh``, and magnetic
cutoffs may be explicitly recomputed from the finetuning dataset. The positional
cutoff may also be explicitly overridden. In all cases, ``null`` reuses the pretrained
value; ``atomic_energy_shift`` additionally accepts a path to a file.

The optional ``freeze`` config section keeps part of the pretrained model fixed (e.g. the
embedding and the early interaction layers), so only the remaining parameters are
optimized. Omit the section to finetune all parameters. Its ``element_bias`` entry also
decides whether the readout gains per-element energy biases: ``false`` adds them when the
pretrained model has none and trains them, while ``null`` and ``true`` leave the
architecture as the checkpoint had it.

For datasets with incompatible energy references, ``model.num_prediction_heads`` can
add heads cloned from head 0 after strict checkpoint loading. Route primary, replay,
validation, and test structures with the corresponding ``*_prediction_head`` data
settings. All heads share the same backbone.

The checkpoint selects the compact model symmetry and dataset conventions.
"""

import os
from pathlib import Path
from pprint import pprint

import lightning as L
import torch

from carnet.model.ip import InteratomicPotential
from carnet.training.config import read_config
from carnet.training.finetune import freeze_parameters, load_warm_started_model
from carnet.training.run import (
    get_dataloaders,
    ip_config_resolver,
    run_phase,
    training_preset_settings,
)
from carnet.utils import timer


def main(config: dict):
    L.seed_everything(config["seed_everything"])

    # Set default dtype
    dtype = config.get("default_dtype", "float32")
    torch.set_default_dtype(getattr(torch, dtype))

    # Get config from the pretrained model
    checkpoint = config.pop("restore_checkpoint", None)
    if checkpoint is None:
        raise ValueError("`restore_checkpoint` must be provided for finetuning.")
    config_ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)[
        "hyper_parameters"
    ]["other_hparams"]
    if config_ckpt.get("model_storage") != "compact":
        raise ValueError(
            "Fine-tuning requires a compact interatomic-potential checkpoint"
        )
    saved_model = config_ckpt["model"]
    mode = saved_model.get("z2_sym_mode", "none")
    resolver = ip_config_resolver(mode)
    settings = {}
    if preset := config.get("execution_preset"):
        settings = training_preset_settings(preset, mode, config["trainer"])
    config["model_storage"] = "compact"
    sharing = (config["model"] | settings).get(
        "radial_sharing", saved_model.get("radial_sharing", "reciprocal")
    )
    config["data"].setdefault("reciprocal", None if sharing == "reciprocal" else False)
    config = resolver.process_config(config, base_config=config_ckpt)

    # Load data
    with timer("data loading"):
        train_loader, val_loader, test_loader = get_dataloaders(**config["data"])

    # Update model config
    config = resolver.resolve_model_config(
        config, train_loader.dataset, base_config=config_ckpt
    )

    config["model"].update(settings)

    # Warm-start from the checkpoint, overriding all hyperparameters from the config
    freeze_config = config.get("freeze")
    model = load_warm_started_model(
        checkpoint, config, InteratomicPotential, reset_ema=True
    )

    # Freeze the selected pretrained parameters (must come before `run_phase`, which
    # builds the optimizer over the trainable parameters only)
    freeze_parameters(model, freeze_config)

    # Train, then test/validate the best model. ckpt_path is None: finetuning starts a
    # fresh phase rather than resuming the pretrained optimizer/scheduler state.
    return run_phase(
        model,
        train_loader,
        val_loader,
        test_loader,
        config["trainer"],
        ckpt_path=None,
    )


if __name__ == "__main__":
    config_file = Path(__file__).parent / "configs" / "config_ip_magnetic_finetune.yaml"

    config = read_config(config_file)
    pprint(config)

    # Set wandb proxy
    os.environ["WANDB_BASE_URL"] = config.pop("wandb_base_url")

    main(config)
