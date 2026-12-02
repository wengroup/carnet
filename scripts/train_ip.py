import os
from pathlib import Path
from pprint import pprint

import lightning as L

from carnet.training.config import read_config
from carnet.training.run import (
    build_compact_ip,
    get_dataloaders,
    prepare_compact_run,
    run_phase,
)
from carnet.utils import timer


def main(config: dict):
    L.seed_everything(config["seed_everything"])
    resolver, saved = prepare_compact_run(config)
    with timer("data loading"):
        train_loader, val_loader, test_loader = get_dataloaders(**config["data"])

    model = build_compact_ip(config, train_loader.dataset, resolver, saved)
    restore_checkpoint = config.get("restore_checkpoint")

    # Train, then test/validate the best model
    return run_phase(
        model,
        train_loader,
        val_loader,
        test_loader,
        config["trainer"],
        ckpt_path=restore_checkpoint,
    )


if __name__ == "__main__":
    # Choose the ordinary, parity, collinear or vector-magnetic physics YAML.
    config_file = Path(__file__).parent / "configs" / "config_ip_magnetic.yaml"
    config = read_config(config_file)
    pprint(config)

    # Set wandb proxy
    if url := config.pop("wandb_base_url", None):
        os.environ["WANDB_BASE_URL"] = url

    ## If the above does not work, use the below
    # import swanlab
    #
    # # Hijack WandB to use SwanLab
    # # This makes WandB to run in `offline` mode
    # swanlab.sync_wandb(wandb_run=False)

    main(config)
