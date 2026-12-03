from pathlib import Path

from lightning import seed_everything

from carnet.model.ip import InteratomicPotential
from carnet.training.finetune import (
    freeze_parameters,
    load_warm_started_model,
    prepare_finetune_config,
)
from carnet.training.run import get_dataloaders, read_ip_cli_config, run_phase
from carnet.utils import timer


def main(config: dict):
    """Fine-tune an IP using the pretrained checkpoint's symmetry and species.

    Args:
        config: Fine-tuning configuration including a restore checkpoint.

    Returns:
        The Lightning trainer after fine-tuning and evaluation.
    """
    seed_everything(config["seed_everything"])

    checkpoint = config.pop("restore_checkpoint", None)
    if checkpoint is None:
        raise ValueError("`restore_checkpoint` must be provided for finetuning.")
    resolver, config_ckpt, settings = prepare_finetune_config(config, checkpoint)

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
    config = read_ip_cli_config(
        Path(__file__).with_name("configs") / "finetune.yaml",
        "Fine-tune a CarNet interatomic potential.",
    )
    main(config)
