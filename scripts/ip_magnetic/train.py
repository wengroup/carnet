from pathlib import Path

from lightning import seed_everything

from carnet.training.run import (
    build_ip,
    get_dataloaders,
    prepare_ip_run,
    read_ip_cli_config,
    run_phase,
)
from carnet.utils import timer


def main(config: dict):
    """Train an interatomic potential with the physics selected by the configuration.

    Args:
        config: Training configuration containing data, model, and trainer settings.

    Returns:
        The Lightning trainer after training and evaluation.
    """
    seed_everything(config["seed_everything"])
    resolver, saved = prepare_ip_run(config)
    with timer("data loading"):
        train_loader, val_loader, test_loader = get_dataloaders(**config["data"])

    model = build_ip(config, train_loader.dataset, resolver, saved)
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
    config = read_ip_cli_config(
        Path(__file__).with_name("configs") / "noncollinear.yaml",
        "Train a CarNet interatomic potential.",
    )
    main(config)
