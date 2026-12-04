"""Shared dataset, dataloader, model, and training-phase helpers."""

import argparse
import os
from copy import deepcopy
from pathlib import Path
from pprint import pprint

import torch
from lightning import Trainer
from torch.utils.data import DataLoader
from torch_geometric.data import Batch

from carnet.data.dataset import (
    ConcatDatasetIP,
    ConcatDatasetIPMagnetic,
    DatasetIP,
    DatasetIPMagnetic,
)
from carnet.data.routing import PredictionHeadDataset
from carnet.data.sampler import (
    LengthlessDynamicBatchSampler,
    ReplayDynamicBatchSampler,
    ReplaySampler,
)
from carnet.data.species import SpeciesMap
from carnet.model.ip import build_potential
from carnet.utils import timer

from . import config_ip, config_ip_collinear, config_ip_magnetic
from .config import read_config
from .pl_ip import PotentialLightningModule
from .presets import execution_settings
from .utils import instantiate_class


def read_ip_cli_config(default_config: Path, description: str) -> dict:
    """Read the selected IP configuration and apply its logging settings.

    Args:
        default_config: Physics YAML used when no path is supplied.
        description: Description shown in the command-line help.

    Returns:
        The configuration passed to training or fine-tuning.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("config", nargs="?", type=Path, default=default_config)
    config = read_config(parser.parse_args().config)
    pprint(config)
    if url := config.pop("wandb_base_url", None):
        os.environ["WANDB_BASE_URL"] = url

    return config


_TRAINING_SECTIONS = ("loss", "metrics", "ema", "optimizer", "lr_scheduler")


def load_checkpoint_settings(checkpoint_path: str) -> dict:
    """Read the saved Lightning configuration on CPU.

    Args:
        checkpoint_path: Path to a training checkpoint.

    Returns:
        Saved settings in the same section layout as a training YAML.
    """
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)[
        "hyper_parameters"
    ]

    return saved["other_hparams"] | {
        key: saved[f"{key}_hparams"] for key in _TRAINING_SECTIONS
    }


def resolve_training_settings(
    config: dict, *, checkpoint_settings: dict | None = None
) -> dict:
    """Resolve graph, trainer and execution settings before loading the data.

    Args:
        config: User-supplied training YAML. Resolution works on a private copy.
        checkpoint_settings: Saved run settings when continuing an existing training run.

    Returns:
        Run settings with the species mapping, cutoff and requested backend resolved.
        On resume the model and training sections come from the saved run.
    """
    training_settings = deepcopy(config)
    mode = training_settings["model"].get("mode", "no_parity")
    preset = training_settings.get("execution_preset")
    if checkpoint_settings is not None:
        training_settings.update(
            {key: deepcopy(checkpoint_settings[key]) for key in _TRAINING_SECTIONS}
        )
        saved_mode = checkpoint_settings["model"].get("mode", "no_parity")
        if mode != saved_mode:
            raise ValueError(f"Requested mode {mode!r}, checkpoint uses {saved_mode!r}")
        training_settings["model"] = deepcopy(checkpoint_settings["model"])
        # Resume graphs must use the checkpoint's compact rows and neighbor cutoff.
        for key, value in (
            ("atomic_number", training_settings["model"]["atomic_numbers"]),
            ("r_cut", training_settings["model"]["r_cut"]),
        ):
            requested = training_settings["data"].get(key)
            if key == "atomic_number" and requested is not None:
                requested = sorted(requested)
            if requested is not None and requested != value:
                raise ValueError(
                    f"Cannot resume with data.{key}={requested}; checkpoint uses {value}."
                )
            training_settings["data"][key] = value
        if not preset:
            # Keep the resolved settings even if the bundled preset has changed.
            training_settings["execution_preset"] = checkpoint_settings.get(
                "execution_preset"
            )
            for key in ("accelerator", "devices"):
                if key in checkpoint_settings["trainer"]:
                    training_settings["trainer"].setdefault(
                        key, checkpoint_settings["trainer"][key]
                    )

    if preset:
        training_settings["model"].update(
            _apply_training_preset(preset, mode, training_settings["trainer"])
        )
    _check_training_backend(training_settings["model"], training_settings["trainer"])
    torch.set_default_dtype(
        getattr(torch, training_settings.get("default_dtype", "float32"))
    )
    training_settings["model_storage"] = "compact"
    sharing = training_settings["model"].get("radial_sharing", "reciprocal")
    training_settings["data"].setdefault(
        "reciprocal", None if sharing == "reciprocal" else False
    )

    return _config_for_mode(mode).process_config(training_settings)


def resolve_finetune_settings(
    config: dict, checkpoint_settings: dict
) -> tuple[dict, dict]:
    """Prepare fine-tuning data and trainer settings on a private copy of the YAML.

    Args:
        config: User-supplied fine-tuning settings.
        checkpoint_settings: Run settings recorded with the pretrained weights.

    Returns:
        Resolved training settings and the backend options to apply to the resolved model.
    """
    training_settings = deepcopy(config)
    torch.set_default_dtype(
        getattr(torch, training_settings.get("default_dtype", "float32"))
    )
    if checkpoint_settings.get("model_storage") != "compact":
        raise ValueError(
            "Fine-tuning requires a compact interatomic-potential checkpoint"
        )
    saved_model = checkpoint_settings["model"]
    mode = saved_model.get("mode", "no_parity")
    backend_options = {}
    if preset := training_settings.get("execution_preset"):
        backend_options = _apply_training_preset(
            preset, mode, training_settings["trainer"]
        )
    _check_training_backend(
        saved_model | training_settings["model"] | backend_options,
        training_settings["trainer"],
    )
    training_settings["model_storage"] = "compact"
    sharing = (training_settings["model"] | backend_options).get(
        "radial_sharing", saved_model.get("radial_sharing", "reciprocal")
    )
    training_settings["data"].setdefault(
        "reciprocal", None if sharing == "reciprocal" else False
    )

    return _config_for_mode(mode).process_config(
        training_settings, base_config=checkpoint_settings
    ), backend_options


def _apply_training_preset(preset: str, mode: str, trainer: dict) -> dict:
    """Apply preset defaults for omitted trainer settings and return operator settings.

    Args:
        preset: Execution preset name.
        mode: Model symmetry mode.
        trainer: Trainer configuration to update in place.

    Returns:
        Operator settings for the selected mode.
    """
    device, settings = execution_settings(preset, mode)
    trainer.setdefault("accelerator", "gpu" if device == "cuda" else "cpu")
    trainer.setdefault("devices", 1)

    return settings


def _check_training_backend(model: dict, trainer: dict) -> None:
    backend = model.get("backend", "torch")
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


def _config_for_mode(mode: str):
    """Select the dataset and model configuration rules for an IP symmetry mode.

    Args:
        mode: The checkpoint or training configuration's symmetry mode.

    Returns:
        The configuration module for ordinary, collinear, or vector-magnetic data.

    Raises:
        ValueError: If the mode is unknown.
    """
    if mode in ("no_parity", "parity"):
        return config_ip
    if mode == "collinear":
        return config_ip_collinear
    if mode == "noncollinear":
        return config_ip_magnetic
    raise ValueError(f"Unknown interatomic-potential symmetry mode {mode!r}")


def get_dataset(
    filename: Path,
    target_names: list[str],
    atomic_number: list[int],
    r_cut: float,
    mode: str = "no_parity",
    column_names: dict[str, str] | None = None,
    save_processed: bool = False,
    reciprocal: bool | None = True,
    magmom_format=None,
    magnetic_forces_format=None,
):
    graph_options = dict(
        r_cut=r_cut,
        species_map=SpeciesMap(atomic_number),
        log=False,
        column_names=column_names,
        save_processed=save_processed,
        reciprocal=reciprocal,
    )
    if mode in ("collinear", "noncollinear"):
        return DatasetIPMagnetic(
            filename,
            target_names,
            collinear=mode == "collinear",
            magmom_format=magmom_format,
            magnetic_forces_format=magnetic_forces_format,
            **graph_options,
        )
    if magmom_format is not None or magnetic_forces_format is not None:
        raise ValueError("Moment formats are only used for collinear data.")

    return DatasetIP(filename, target_names, **graph_options)


def collate_graphs(graphs):
    """Batch atomic graphs and assemble their optional reciprocal-edge maps."""
    batch = Batch.from_data_list(graphs)
    if "reciprocal_index" in batch:
        from natto.ops import WeightRows

        from carnet.module.reciprocal import ReciprocalEdges

        representatives, reverse = batch.pop("reciprocal_index").unbind()
        rows = batch.pop("radial_row")
        batch.reciprocal = ReciprocalEdges(
            representatives, WeightRows(rows, representatives.numel()), reverse
        )

    return batch


def build_dataloader(
    dataset,
    batch_size: int,
    batch_size_mode: str = "graph",
    shuffle: bool = False,
    drop_last: bool = False,
    sampler=None,
):
    """Build a graph-, edge-, or node-budgeted PyG DataLoader.

    Args:
        dataset: PyG dataset of graph structures.
        batch_size: Number of graphs, edges, or nodes per batch depending on
            ``batch_size_mode``.
        batch_size_mode: ``"graph"`` for fixed-size graph batches, ``"edge"`` for
            edge-budgeted dynamic batches, or ``"node"`` for node-budgeted dynamic
            batches. Defaults to ``"graph"``.
        shuffle: Whether to shuffle structures before batching.
        drop_last: Whether to drop the last incomplete fixed-size batch. Ignored for
            dynamic batching, which never drops structures.
        sampler: Optional replay sampler. Fixed-size graph batching consumes its
            indices directly; dynamic batching packs them under the requested budget.

    Returns:
        A PyG DataLoader that yields fixed-size or dynamic graph batches. The
        dynamic modes use a length-less batch sampler (see
        :class:`~carnet.data.sampler.LengthlessDynamicBatchSampler`); under
        Lightning they require ``Trainer(val_check_interval=1.0)`` (the default).

    Raises:
        ValueError: If ``batch_size_mode`` is unsupported or incompatible with the
            requested sampler.
    """

    if batch_size_mode == "graph":
        if sampler is not None and shuffle:
            raise ValueError("A sampler cannot be combined with `shuffle=True`.")

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
            collate_fn=collate_graphs,
            sampler=sampler,
        )
    elif batch_size_mode in ("edge", "node"):
        if sampler is None:
            batch_sampler = LengthlessDynamicBatchSampler(
                dataset, max_num=batch_size, mode=batch_size_mode, shuffle=shuffle
            )
        else:
            if shuffle:
                raise ValueError("A sampler cannot be combined with `shuffle=True`.")
            batch_sampler = ReplayDynamicBatchSampler(
                dataset, sampler=sampler, max_num=batch_size, mode=batch_size_mode
            )

        return DataLoader(
            dataset, batch_sampler=batch_sampler, collate_fn=collate_graphs
        )
    else:
        raise ValueError(
            "`batch_size_mode` should be 'graph', 'edge', or 'node' "
            f"(got '{batch_size_mode}')."
        )


def get_dataloaders(
    atomic_number,
    r_cut,
    trainset_filename,
    valset_filename,
    testset_filename,
    train_batch_size=None,
    val_batch_size=None,
    test_batch_size=None,
    batch_size_mode="graph",
    eval_batch_size_mode=None,
    magmom_format=None,
    magnetic_forces_format=None,
    mode="no_parity",
    target_names=("energy", "forces"),
    column_names=None,
    sampling=None,
    train_prediction_head=None,
    val_prediction_head=None,
    test_prediction_head=None,
    save_processed=False,
    reciprocal=True,
):
    sampling_mode = "standard" if sampling is None else sampling.get("mode", "standard")
    datasets = {}

    def load_dataset(filename):
        source = Path(filename).expanduser().resolve()
        if source in datasets:
            return datasets[source]
        dataset = get_dataset(
            filename,
            target_names,
            atomic_number,
            r_cut,
            mode,
            column_names,
            magmom_format=magmom_format,
            magnetic_forces_format=magnetic_forces_format,
            save_processed=save_processed,
            reciprocal=reciprocal,
        )
        datasets[source] = dataset

        return dataset

    primary_trainset = load_dataset(trainset_filename)
    primary_trainset = _with_prediction_head(primary_trainset, train_prediction_head)
    if sampling_mode == "standard":
        train_loader = build_dataloader(
            primary_trainset,
            batch_size=train_batch_size,
            batch_size_mode=batch_size_mode,
            shuffle=True,
            drop_last=True,
        )
    elif sampling_mode == "replay":
        replay_trainset_filename = sampling.get("replay_trainset_filename")
        if replay_trainset_filename is None:
            raise ValueError(
                "Replay sampling requires `sampling.replay_trainset_filename`."
            )
        replay_trainset = load_dataset(replay_trainset_filename)
        replay_trainset = _with_prediction_head(
            replay_trainset, sampling.get("replay_prediction_head")
        )
        concat = (
            ConcatDatasetIPMagnetic
            if mode in ("collinear", "noncollinear")
            else ConcatDatasetIP
        )
        trainset = concat([primary_trainset, replay_trainset])
        sampler = ReplaySampler(
            primary_size=len(primary_trainset),
            replay_size=len(replay_trainset),
            primary_samples_per_epoch=sampling.get("primary_samples_per_epoch"),
            replay_samples_per_epoch=sampling.get("replay_samples_per_epoch"),
            seed=sampling.get("seed", 0),
        )
        train_loader = build_dataloader(
            trainset,
            batch_size=train_batch_size,
            batch_size_mode=batch_size_mode,
            sampler=sampler,
        )
    else:
        raise ValueError(
            "`sampling.mode` should be either 'standard' or 'replay'; got "
            f"{sampling_mode!r}."
        )

    if eval_batch_size_mode is None:
        eval_batch_size_mode = batch_size_mode

    valset = load_dataset(valset_filename)
    valset = _with_prediction_head(valset, val_prediction_head)
    val_loader = build_dataloader(
        valset,
        batch_size=val_batch_size,
        batch_size_mode=eval_batch_size_mode,
        shuffle=False,
    )

    testset = load_dataset(testset_filename)
    testset = _with_prediction_head(testset, test_prediction_head)
    test_loader = build_dataloader(
        testset,
        batch_size=test_batch_size,
        batch_size_mode=eval_batch_size_mode,
        shuffle=False,
    )

    return train_loader, val_loader, test_loader


def _with_prediction_head(dataset, prediction_head: int | None):
    """Wrap a dataset with a prediction-head route when one is configured."""
    if prediction_head is None:
        return dataset

    return PredictionHeadDataset(dataset, prediction_head)


def model_settings_from_data(
    training_settings: dict,
    dataset: DatasetIP,
    *,
    checkpoint_settings: dict | None = None,
) -> dict:
    """Resolve the model constructor settings using the training dataset.

    Args:
        training_settings: Prepared run with the requested model options.
        dataset: Training structures used for shifts, scales and neighbor statistics.
        checkpoint_settings: Saved run providing defaults for fine-tuning.

    Returns:
        Resolved model options. The input settings are preserved.
    """
    mode = (
        checkpoint_settings if checkpoint_settings is not None else training_settings
    )["model"].get("mode", "no_parity")
    resolved = _config_for_mode(mode).resolve_model_config(
        training_settings, dataset, base_config=checkpoint_settings
    )

    return resolved["model"]


def lightning_settings(training_settings: dict, model_settings: dict) -> dict:
    """Translate named run sections into the Lightning checkpoint layout.

    Args:
        training_settings: Resolved run with loss, metrics, EMA, optimizer and scheduler sections.
        model_settings: Model constructor settings to record in the checkpoint.

    Returns:
        Keyword arguments for the IP Lightning module or a warm-start override.
    """
    metadata = {
        key: value
        for key, value in training_settings.items()
        if key not in _TRAINING_SECTIONS
    }
    metadata["model"] = model_settings

    return {"other_hparams": metadata} | {
        f"{key}_hparams": training_settings[key] for key in _TRAINING_SECTIONS
    }


def build_ip(training_settings: dict, model_settings: dict):
    """Build a potential using the selected model and training settings.

    Args:
        training_settings: Resolved settings for the training run.
        model_settings: Model constructor arguments fitted or restored for this run.

    Returns:
        The IP Lightning module.
    """
    potential = build_potential(**model_settings)

    return PotentialLightningModule(
        potential, **lightning_settings(training_settings, model_settings)
    )


def build_trainer(trainer_config: dict) -> Trainer:
    """Build a Lightning trainer with its configured callbacks and logger.

    Args:
        trainer_config: Options from the trainer section of the physics YAML.

    Returns:
        The trainer for fitting and checkpoint evaluation.
    """
    options = trainer_config.copy()
    callbacks = (
        instantiate_class(options.pop("callbacks")) if "callbacks" in options else None
    )
    logger = instantiate_class(options.pop("logger")) if "logger" in options else None

    return Trainer(callbacks=callbacks, logger=logger, **options)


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
