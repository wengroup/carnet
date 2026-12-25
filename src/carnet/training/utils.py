"""Shared Lightning trainer setup, evaluation and checkpoint restoration."""

import subprocess
from pathlib import Path

import torch
from lightning import Trainer
from lightning.pytorch.cli import instantiate_class as lit_instantiate_class

from carnet.utils import timer


def check_training_backend(backend: str, trainer: dict) -> None:
    """Check that the trainer can run the selected kernels.

    Args:
        backend: Backend used by the model.
        trainer: Lightning trainer settings.

    Raises:
        ValueError: A CUDA backend was selected without a CUDA accelerator.
    """
    if backend in ("triton", "tilelang"):
        accelerator = trainer.get("accelerator", "auto")
        if (
            accelerator not in ("auto", "gpu", "cuda")
            or not torch.cuda.is_available()
            or torch.version.hip
        ):
            raise ValueError(
                f"The {backend!r} backend requires CUDA. "
                f"Check trainer.accelerator ({accelerator!r}) and CUDA availability."
            )


def build_trainer(trainer_config: dict) -> Trainer:
    """Build a Lightning trainer with its configured callbacks and logger.

    Args:
        trainer_config: Options from the trainer section of the physics YAML.

    Returns:
        The trainer for fitting and checkpoint evaluation.
    """
    options = trainer_config.copy()
    for key in ("callbacks", "logger"):
        if isinstance(options.get(key), (dict, list)):
            options[key] = instantiate_class(options[key])

    return Trainer(**options)


def evaluate_best_checkpoint(trainer: Trainer, test_loader, val_loader):
    """Report test and validation results for the best checkpoint.

    Args:
        trainer: Fitted trainer with a checkpoint callback.
        test_loader: Test dataloader.
        val_loader: Validation dataloader.
    """
    with timer("testing the best model"):
        out = trainer.test(ckpt_path="best", dataloaders=test_loader)
    print("Best model test results:", out)
    print(f"Best checkpoint path: {trainer.checkpoint_callback.best_model_path}")

    # Validation results on the best model
    with timer("validating the best model"):
        out = trainer.validate(ckpt_path="best", dataloaders=val_loader)
    print("Best model val results:", out)


def instantiate_class(d: dict | list[dict]):
    """Instantiate callbacks or loggers from one configuration or a list."""
    args = tuple()  # no positional args
    if isinstance(d, dict):
        return lit_instantiate_class(args, d)
    elif isinstance(d, list):
        return [lit_instantiate_class(args, x) for x in d]
    else:
        raise ValueError(f"Cannot instantiate class from {d}")


def load_potential_checkpoint(
    checkpoint: Path,
    map_location=None,
    *,
    backend: str | None = None,
    dtype: torch.dtype | None = None,
    overrides: dict | None = None,
    params_load_mode: str = "separate",
    reset_ema: bool = False,
):
    """Restore a potential and its Lightning module.

    Args:
        checkpoint: Path to the saved training checkpoint.
        map_location: Device for the restored weights.
        backend: Execution profile override. Defaults to the saved settings.
        dtype: Construction dtype for fine-tuning. Defaults to the embedding dtype.
        overrides: Lightning settings for fine-tuning. Entries in
            ``other_hparams.model`` override individual saved model settings.
        params_load_mode: Keep online and EMA weights separate (``"separate"``) or
            use the online (``"running"``) or EMA (``"ema"``) weights for both.
        reset_ema: Restart the EMA schedule without discarding the loaded weights.

    Returns:
        Lightning module for the checkpoint's symmetry mode.
    """
    from carnet.backends.profiles import (
        inference_settings,
        read_execution_profile,
        warn_if_checkpoint_untuned,
    )
    from carnet.model.ip import build_potential

    from .pl_ip import PotentialLightningModule

    saved = torch.load(checkpoint, map_location=map_location, weights_only=True)

    def make_potential(**settings):
        if backend is not None:
            settings.update(
                inference_settings(
                    read_execution_profile(backend), settings.get("mode", "no_parity")
                )
            )
        warn_if_checkpoint_untuned(
            settings, saved["hyper_parameters"]["other_hparams"], backend, map_location
        )

        return build_potential(**settings)

    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(
            dtype or saved["state_dict"]["model.backbone.atom_embedding.weight"].dtype
        )
        module = restore_model(
            PotentialLightningModule,
            make_potential,
            saved,
            overrides=overrides,
            params_load_mode=params_load_mode,
            reset_ema=reset_ema,
        )
    finally:
        torch.set_default_dtype(previous_dtype)

    return module


def restore_model(
    lit_model_cls,
    model_cls,
    checkpoint: dict,
    *,
    overrides: dict | None = None,
    params_load_mode: str = "separate",
    reset_ema: bool = False,
):
    """Restore a CarNet Lightning module from an already loaded checkpoint.

    Use Trainer.fit with ckpt_path to resume optimizer, scheduler and epoch state.
    Dataset-derived buffers that can change during fine-tuning must be registered
    with persistent=False so loading the weights preserves their new values.

    Args:
        lit_model_cls: Lightning module class.
        model_cls: Constructor for the underlying PyTorch model.
        checkpoint: Dictionary returned by torch.load.
        overrides: Replacement Lightning hyperparameters for fine-tuning.
        params_load_mode: Use separate, running or EMA weights.
        reset_ema: Restart the EMA schedule.

    Returns:
        The module with online and EMA weights restored.
    """
    hparams = checkpoint["hyper_parameters"]
    settings = hparams["other_hparams"]["model"]
    if overrides:
        other = overrides.get("other_hparams", {})
        if other.get("model"):
            settings = settings | other["model"]
            overrides = overrides | {"other_hparams": other | {"model": settings}}
        hparams = hparams | overrides

    model = model_cls(**settings)
    lit_model = lit_model_cls(model=model, **hparams)
    state = checkpoint["state_dict"]
    lit_model.load_state_dict(state)
    lit_model.to(next(iter(state.values())).device)

    # How model params and ema params are loaded
    if params_load_mode == "separate":
        # By default, lit_model_cls.load_from_checkpoint loads separately
        pass
    elif params_load_mode == "running":
        lit_model.ema.copy_params_from_model_to_ema()
    elif params_load_mode == "ema":
        lit_model.ema.copy_params_from_ema_to_model()
    else:
        supported = ["separate", "running", "ema"]
        raise ValueError(
            f"Unsupported params_load_mode: {params_load_mode}. Options: {supported}."
        )

    if reset_ema:
        # Reset both checkpointed EMA state buffers so the averaging schedule starts
        # from scratch while retaining the loaded EMA parameters.
        lit_model.ema.step.zero_()
        lit_model.ema.initted.fill_(False)

    return lit_model


def get_git_commit(
    repo_path: Path = None, filename: str | None = "git_commit.txt"
) -> str:
    """
    Get the latest git commit info of a git repository.

    Args:
        repo_path: path to the repo
        filename: if not None, write the commit info to this file

    Returns:
        Latest commit information, or an explicit unavailable marker.
    """
    if repo_path is None:
        import carnet

        repo_path = Path(carnet.__file__).parents[1]

    try:
        latest_commit = subprocess.check_output(
            ["git", "log", "-1"],
            cwd=repo_path,
            stderr=subprocess.DEVNULL,
            text=True,
            errors="replace",
        ).rstrip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        latest_commit = "Git revision unavailable"

    if filename is not None:
        with open(filename, "w") as f:
            f.write(latest_commit)

    return latest_commit


def update_checkpoint(
    ckpt_path: Path, config: dict, output_path: Path = None, map_location: str = None
):
    """
    Update the checkpoint file to modify callback states etc.

    Args:
        ckpt_path: path to the checkpoint file
        config: the config dictionary
        output_path: path to save the updated checkpoint file
        map_location: device to load the model to
    """
    d = torch.load(ckpt_path, map_location=map_location)

    def update_dict(d: dict, config: dict, indent=""):
        """Update the dictionary with the config."""
        for k, v in config.items():
            if isinstance(v, dict):
                print(indent, k)
                indent += "  "
                d[k] = update_dict(d.get(k, {}), v, indent)
            else:
                print(f"{indent}{k}: {v} (Updated from {d[k]})")
                d[k] = v
        return d

    # update the hyper_parameters
    d = update_dict(d, config)

    output_path = output_path or ckpt_path
    torch.save(d, output_path)


if __name__ == "__main__":
    update_checkpoint(
        "/Users/mjwen/Packages/carnet/scripts/last_epoch.ckpt",
        {
            "callbacks": {
                "EarlyStopping{'monitor': 'val_ema/mae_e', 'mode': 'min'}": {
                    "patience": 500
                }
            }
        },
    )
