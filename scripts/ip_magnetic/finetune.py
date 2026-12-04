from pathlib import Path

from lightning import seed_everything

from carnet.training.finetune import (
    build_warm_started_ip,
    freeze_parameters,
)
from carnet.training.run import (
    build_trainer,
    evaluate_best_checkpoint,
    get_dataloaders,
    load_checkpoint_settings,
    model_settings_from_data,
    read_ip_cli_config,
    resolve_finetune_settings,
)
from carnet.utils import timer


def main(config: dict):
    """Fine-tune an IP using the pretrained checkpoint's symmetry and species.

    Args:
        config: Fine-tuning configuration including a restore checkpoint.

    Returns:
        The Lightning trainer after fine-tuning and evaluation.
    """
    seed_everything(config["seed_everything"])

    checkpoint_path = config.get("checkpoint_path")
    if not checkpoint_path:
        raise ValueError("`checkpoint_path` must be provided for finetuning.")
    checkpoint_settings = load_checkpoint_settings(checkpoint_path)
    training_settings, backend_options = resolve_finetune_settings(
        config, checkpoint_settings
    )

    with timer("data loading"):
        train_loader, val_loader, test_loader = get_dataloaders(
            mode=checkpoint_settings["model"].get("mode", "no_parity"),
            radial_sharing=backend_options["radial_sharing"],
            **training_settings["data"],
        )

    model_settings = model_settings_from_data(
        training_settings, train_loader.dataset, checkpoint_settings=checkpoint_settings
    )
    model = build_warm_started_ip(
        checkpoint_path, training_settings, model_settings | backend_options
    )
    freeze_parameters(model, training_settings.get("freeze"))

    # Fine-tuning starts a new optimizer and scheduler from the warm-started weights.
    trainer = build_trainer(training_settings["trainer"])
    with timer("model training"):
        trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)

    trainer.save_checkpoint("./last_epoch.ckpt")
    evaluate_best_checkpoint(trainer, test_loader, val_loader)

    return trainer


if __name__ == "__main__":
    config = read_ip_cli_config(
        Path(__file__).with_name("configs") / "finetune.yaml",
        "Fine-tune a CarNet interatomic potential.",
    )
    main(config)
