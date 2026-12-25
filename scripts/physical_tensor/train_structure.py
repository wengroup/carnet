"""Train a structure tensor model from a YAML configuration."""

from pathlib import Path

import torch
from lightning import seed_everything

from carnet.training.config import read_cli_config
from carnet.training.config_phys_tensor import resolve_model_config
from carnet.training.run_phys_tensor import (
    build_tensor_model,
    get_dataloaders,
    load_tensor_checkpoint,
)
from carnet.training.utils import (
    build_trainer,
    check_training_backend,
    evaluate_best_checkpoint,
)


def main(config: dict):
    """Train or resume a structure tensor model and evaluate its best checkpoint.

    Args:
        config: Training settings from the physical tensor YAML.

    Returns:
        The Lightning trainer after training and evaluation.
    """
    seed_everything(config["seed_everything"])

    backend = config.get("backend", "torch")
    check_training_backend(backend, config["trainer"])
    checkpoint_path = config.get("checkpoint_path")
    data = config["data"]
    if checkpoint_path:
        model, saved_data = load_tensor_checkpoint(
            checkpoint_path, atomic=False, backend=backend
        )
        # Keep the original embedding rows and cutoff when resuming on a new split.
        data = dict(
            data, atomic_number=saved_data["atomic_number"], r_cut=saved_data["r_cut"]
        )
    else:
        torch.set_default_dtype(getattr(torch, config.get("default_dtype", "float32")))

    train_loader, val_loader, test_loader = get_dataloaders(data, atomic=False)

    if not checkpoint_path:
        settings = resolve_model_config(config, train_loader.dataset)
        model = build_tensor_model(settings, atomic=False)

    trainer = build_trainer(config["trainer"])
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
    config = read_cli_config(
        Path(__file__).with_name("configs") / "elastic.yaml",
        "Train a structure tensor model.",
    )
    main(config)
