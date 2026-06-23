import os
import shutil
from pathlib import Path
from pprint import pprint

import lightning as L
import torch

from carnet.model.ip import (
    InteratomicPotentialMagnetic,
)
from carnet.model.pl.config import read_config

# from carnet.model.pl.config_ip import process_config, resolve_model_config
# from carnet.model.pl.config_ip_collinear import process_config, resolve_model_config
from carnet.model.pl.config_ip_magnetic import process_config, resolve_model_config
from carnet.model.pl.pl_ip import InteratomicPotentialLitModule
from carnet.model.pl.run import get_dataloaders, get_model, run_phase
from carnet.model.pl.utils import load_model
from carnet.utils import timer


def main(config: dict, model_class):
    L.seed_everything(config["seed_everything"])

    # Set default dtype
    dtype = config.get("default_dtype", "float32")
    torch.set_default_dtype(getattr(torch, dtype))

    # Preprocess config
    config = process_config(config)

    # Load data
    with timer("data loading"):
        train_loader, val_loader, test_loader = get_dataloaders(**config["data"])

    # Update model config
    config = resolve_model_config(config, train_loader.dataset)

    # Get model
    restore_checkpoint = config.pop("restore_checkpoint", None)

    # Training from scratch
    if restore_checkpoint is None:
        print("Training from scratch")

        model = get_model(
            model_class,
            config["model"],  # do not pop to pass to other_hparams to track with WandB
            loss_hparams=config.pop("loss"),
            metrics_hparams=config.pop("metrics"),
            ema_hparams=config.pop("ema"),
            optimizer_hparams=config.pop("optimizer"),
            lr_scheduler_hparams=config.pop("lr_scheduler"),
            other_hparams=config,
        )

    # Resume training, restore model parameters and training state
    else:
        print(f"Resuming training from checkpoint: {restore_checkpoint}")

        model = load_model(
            InteratomicPotentialLitModule,
            model_class,
            restore_checkpoint,
            map_location="cpu",
            params_load_mode="separate",
        )

    # Train, then test/validate the best model
    run_phase(
        model,
        train_loader,
        val_loader,
        test_loader,
        config["trainer"],
        ckpt_path=restore_checkpoint,
    )


if __name__ == "__main__":
    # model_class = InteratomicPotential
    # config_file = Path(__file__).parent / "configs" / "config_ip.yaml"

    # model_class = InteratomicPotentialCollinear
    # config_file = Path(__file__).parent / "configs" / "config_ip_collinear.yaml"

    model_class = InteratomicPotentialMagnetic
    config_file = Path(__file__).parent / "configs" / "config_ip_magnetic.yaml"

    config = read_config(config_file)
    pprint(config)

    # Set wandb proxy
    os.environ["WANDB_BASE_URL"] = config.pop("wandb_base_url")

    ## If the above does not work, use the below
    # import swanlab
    #
    # # Hijack WandB to use SwanLab
    # # This makes WandB to run in `offline` mode
    # swanlab.sync_wandb(wandb_run=False)

    main(config, model_class)

    # Remove the processed data directory to save space
    shutil.rmtree("./processed", ignore_errors=True)
