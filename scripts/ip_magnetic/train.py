from pathlib import Path

from lightning import seed_everything

from carnet.training.run import (
    build_ip,
    build_trainer,
    evaluate_best_checkpoint,
    get_dataloaders,
    load_checkpoint_settings,
    model_settings_from_data,
    read_ip_cli_config,
    resolve_training_settings,
)
from carnet.utils import timer


def main(config: dict):
    """Train an interatomic potential in the configured symmetry mode.

    Args:
        config: Training configuration containing data, model, and trainer settings.

    Returns:
        The Lightning trainer after training and evaluation.
    """
    seed_everything(config["seed_everything"])

    checkpoint_path = config.get("checkpoint_path")
    checkpoint_settings = (
        load_checkpoint_settings(checkpoint_path) if checkpoint_path else None
    )
    training_settings = resolve_training_settings(
        config, checkpoint_settings=checkpoint_settings
    )

    with timer("data loading"):
        train_loader, val_loader, test_loader = get_dataloaders(
            mode=training_settings["model"].get("mode", "no_parity"),
            radial_sharing=training_settings["model"]["radial_sharing"],
            **training_settings["data"],
        )

    if checkpoint_path:
        model_settings = training_settings["model"]
    else:
        model_settings = model_settings_from_data(
            training_settings, train_loader.dataset
        )
    model = build_ip(training_settings, model_settings)

    trainer = build_trainer(training_settings["trainer"])
    with timer("model training"):
        trainer.fit(
            model,
            train_dataloaders=train_loader,
            val_dataloaders=val_loader,
            ckpt_path=checkpoint_path,
        )

    trainer.save_checkpoint("./last_epoch.ckpt")
    evaluate_best_checkpoint(trainer, test_loader, val_loader)

    return trainer


if __name__ == "__main__":
    config = read_ip_cli_config(
        Path(__file__).with_name("configs") / "noncollinear.yaml",
        "Train a CarNet interatomic potential.",
    )
    main(config)
