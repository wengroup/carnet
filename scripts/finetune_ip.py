"""Finetune an interatomic potential from a pretrained checkpoint.

Unlike training from scratch, finetuning reuses the pretrained architecture and
weights. Dataset-derived quantities default to their checkpoint values, while
``atomic_energy_shift``, ``atomic_energy_scale``, ``num_average_neigh``, and magnetic
cutoffs may be explicitly recomputed from the finetuning dataset. The positional
cutoff may also be explicitly overridden. In all cases, ``null`` reuses the pretrained
value; ``atomic_energy_shift`` additionally accepts a path to a file.

Select the model variant and matching config file at the bottom of the file,
mirroring ``train_ip.py``.
"""

import copy
import itertools
import os
import shutil
from pathlib import Path
from pprint import pprint

import lightning as L
import pandas as pd
import torch
from lightning import Trainer
from torch_geometric.loader.dataloader import DataLoader

from carnet import warnings
from carnet.data.dataset import DatasetIP
from carnet.data.transform import ConsecutiveAtomType
from carnet.model.ip import InteratomicPotentialMagnetic
from carnet.model.pl.pl_ip import InteratomicPotentialLitModule
from carnet.model.pl.utils import (
    get_args,
    get_git_commit,
    instantiate_class,
    load_model,
)
from carnet.utils import timer


def get_dataset(
    filename: Path,
    target_names: list[str],
    atomic_number: list[int],
    r_cut: float,
    collinear: bool = False,
):
    dataset = DatasetIP(
        filename=filename,
        target_names=target_names,
        r_cut=r_cut,
        transform=ConsecutiveAtomType(atomic_number),
        log=False,
        collinear=collinear,
    )

    return dataset


def get_dataloaders(
    atomic_number,
    r_cut,
    trainset_filename,
    valset_filename,
    testset_filename,
    train_batch_size,
    val_batch_size,
    test_batch_size,
    collinear=False,
    target_names=("energy", "forces"),
):

    trainset = get_dataset(
        trainset_filename, target_names, atomic_number, r_cut, collinear
    )
    train_loader = DataLoader(
        trainset, batch_size=train_batch_size, shuffle=True, drop_last=True
    )

    valset = get_dataset(valset_filename, target_names, atomic_number, r_cut, collinear)
    val_loader = DataLoader(valset, batch_size=val_batch_size, shuffle=False)

    testset = get_dataset(
        testset_filename, target_names, atomic_number, r_cut, collinear
    )
    test_loader = DataLoader(testset, batch_size=test_batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


def update_data_configs(config_ckpt: dict, config: dict) -> dict:
    """Pull data settings that must match the pretrained model from the checkpoint.

    Architecture-dependent data settings default to the checkpoint. In particular:
    - r_cut: ``null`` reuses the checkpoint value; a number explicitly overrides it.
    - atomic_number: taken from the checkpoint; must not be set in the config. The
      finetuning dataset's atomic numbers must be a subset of the pretrained model's.
    - collinear: derived from the checkpoint's model (scalar-magmom models).
    """
    # r_cut: null inherits the checkpoint; an explicit value overrides it.
    k = "r_cut"
    ckpt_val = config_ckpt["data"][k]
    value = config["data"].get(k)
    if value is None:
        value = ckpt_val
    elif value != ckpt_val:
        warnings.warn(
            f"Inconsistent `{k}`. Value in the pretrained model is {ckpt_val}, "
            f"whereas value from the config is {value}."
        )
    config["data"][k] = value
    print(f"Updated data configs - `{k}`: {value}")

    # atomic_number: must come from the checkpoint, not the config.
    k = "atomic_number"
    ckpt_val = config_ckpt["data"][k]
    if k in config["data"]:
        raise ValueError(
            f"`{k}` should not be provided. Its value will be determined from the "
            f"pretrained model. Please remove it from the `data` section of the "
            f"config file."
        )

    # Ensure the dataset's atomic numbers are a subset of the pretrained model's; if
    # not, the checkpoint is not pretrained on the dataset's species and finetuning
    # may not work well.
    filename = config["data"]["trainset_filename"]
    df = pd.read_json(filename)
    dataset_atomic_number = set(itertools.chain.from_iterable(df[k].to_list()))
    if not dataset_atomic_number.issubset(set(ckpt_val)):
        raise ValueError(
            "The pretrained model supports the following atomic numbers: "
            f"{ckpt_val}; while the atomic numbers in the dataset "
            f"are {sorted(dataset_atomic_number)}."
        )
    config["data"][k] = ckpt_val
    print(f"Updated data configs - `{k}`: {ckpt_val}")

    # collinear: scalar-magmom models store `m_max` in the model config.
    collinear = "m_max" in config_ckpt["model"]
    if "collinear" in config["data"] and config["data"]["collinear"] != collinear:
        raise ValueError(
            "`data.collinear` is inconsistent with the pretrained model: expected "
            f"{collinear}."
        )
    config["data"]["collinear"] = collinear

    return config


def update_model_configs(config_ckpt: dict, config: dict, dataset: DatasetIP) -> dict:
    """Update the model configs for finetuning.

    The below params can be the same as or different from the pretrained model:
    - atomic_energy_shift
    - atomic_energy_scale
    - num_average_neigh
    - m_cut, or m_min and m_max for collinear models

    All other model params are taken from the checkpoint (in :func:`load_model`), so
    they must not appear in the `model` section of the finetuning config file. For
    each allowed dataset-derived param, ``null`` reuses the pretrained value and
    ``auto`` recomputes it from the finetuning dataset (``atomic_energy_shift`` also
    accepts a path to a file).

    Args:
        config_ckpt: Config dict (`other_hparams`) from the checkpoint file.
        config: The entire finetuning config.
        dataset: The finetuning training dataset.

    Returns:
        Updated config dict.
    """
    allowed = [
        "atomic_energy_shift",
        "atomic_energy_scale",
        "num_average_neigh",
        "m_cut",
        "m_min",
        "m_max",
    ]
    for k in config["model"]:
        if k not in allowed:
            raise ValueError(
                f"When finetuning, `{k}` should not be provided, since it needs to be "
                f"the same as (and will be set to) the corresponding value in the "
                "pretrained model. Please remove it from the `model` section of the "
                f"config file. The allowed keys in the `model` section are: {allowed}."
            )

    ckpt_model = config_ckpt["model"]
    ckpt_atomic_number = config["data"]["atomic_number"]
    r_cut = config["data"]["r_cut"]

    # Magnetic cutoffs: null reuses the checkpoint and auto recomputes with the same
    # shared/per-species shape as the pretrained value.
    cutoff_values = {}
    for name in ["m_cut", "m_min", "m_max"]:
        if name in config["model"] and name not in ckpt_model:
            raise ValueError(
                f"`model.{name}` is not supported by this pretrained model."
            )
        if name in ckpt_model:
            raw = config["model"].pop(name, None)
            cutoff_values[name] = _resolve_finetune_cutoff(
                name, raw, ckpt_model[name], dataset, ckpt_atomic_number
            )

    # Magnitude cutoff for the magnetic/collinear one-body energy fit.
    #   - full magnetic model → `m_cut`
    #   - collinear model     → max(|m_min|, |m_max|)
    one_body_m_cut = None
    if "m_cut" in cutoff_values:
        one_body_m_cut = cutoff_values["m_cut"]
    elif "m_max" in cutoff_values:
        one_body_m_cut = torch.maximum(
            cutoff_values["m_min"].abs(), cutoff_values["m_max"].abs()
        )
    shift_degree = ckpt_model.get("atomic_energy_shift_basis_degree", 0)

    # Atomic energy shift
    # null: use values from the pretrained model
    # auto: recompute from the dataset (Chebyshev fit for magnetic/collinear models)
    # path to file: read atomic energy from file
    k = "atomic_energy_shift"
    shift_ckpt = ckpt_model[k]
    shift = config["model"].pop(k, None)

    if shift is None:
        shift_final = shift_ckpt
    elif isinstance(shift, str):
        if shift.lower() == "auto":
            if one_body_m_cut is not None:
                dataset_shift, _ = dataset.get_linear_fit_atomic_energy_magnetic(
                    shift_degree, one_body_m_cut
                )
            else:
                dataset_shift, _ = dataset.get_linear_fit_atomic_energy()

            # Build a shift sized like the pretrained model's: for species present in
            # the dataset use the dataset value, otherwise keep the pretrained value
            # (or zero if the pretrained model had no shift). Indexing by leading dim
            # works for both the 1-D (scalar) and 2-D (magnetic, per-degree) cases.
            dataset_atomic_number = dataset.get_atomic_number()
            if shift_ckpt is None:
                size = (max(ckpt_atomic_number) + 1,) + tuple(dataset_shift.shape[1:])
                shift_final = torch.zeros(size, dtype=dataset_shift.dtype)
                for i in dataset_atomic_number:
                    shift_final[i] = dataset_shift[i]
                consistent = False
            else:
                shift_final = copy.deepcopy(shift_ckpt)
                consistent = True
                for i in dataset_atomic_number:
                    if not torch.equal(shift_final[i], dataset_shift[i]):
                        shift_final[i] = dataset_shift[i]
                        consistent = False

            if not consistent:
                warnings.warn(
                    f"Inconsistent `{k}`. Value in the pretrained model is "
                    f"{shift_ckpt}, whereas value from `{shift}` is {dataset_shift}."
                )
        else:
            # Read constant atomic energies from file. Preserve checkpoint values for
            # species absent from the file and set higher magnetic coefficients to zero
            # for species whose constant is replaced.
            if Path(shift).is_file():
                df = pd.read_json(shift)
                file_atomic_numbers = set(df["atomic_number"])
                unsupported = file_atomic_numbers.difference(ckpt_atomic_number)
                if unsupported:
                    raise ValueError(
                        "Atomic-energy shift file contains species not supported by "
                        f"the pretrained model: {sorted(unsupported)}."
                    )

                if shift_ckpt is not None:
                    shift_final = copy.deepcopy(shift_ckpt)
                elif one_body_m_cut is not None:
                    shift_final = torch.zeros(
                        max(ckpt_atomic_number) + 1, shift_degree + 1
                    )
                else:
                    shift_final = torch.zeros(max(ckpt_atomic_number) + 1)

                for _, row in df.iterrows():
                    atomic_number = int(row["atomic_number"])
                    if one_body_m_cut is not None:
                        shift_final[atomic_number].zero_()
                        shift_final[atomic_number, 0] = row["energy"]
                    else:
                        shift_final[atomic_number] = row["energy"]
            else:
                raise ValueError(f"File does not exist: {shift}")
    else:
        raise ValueError(f"`{k}` should be either 'null', 'auto', or path to a file.")

    # Atomic energy scale
    # null: use value from the pretrained model
    # auto: recompute (root-mean-square force) from the dataset
    k = "atomic_energy_scale"
    scale_ckpt = ckpt_model[k]
    scale = config["model"].pop(k, None)

    if scale is None:
        scale_final = scale_ckpt
    elif isinstance(scale, str):
        if scale.lower() == "auto":
            scale_final = dataset.get_root_mean_square_force()
        else:
            raise ValueError(f"`{k}` should be either 'null' or 'auto'; got {scale}")

        consistent = scale_ckpt is not None and bool(scale_final == scale_ckpt)
        if not consistent:
            warnings.warn(
                f"Inconsistent `{k}`. Value in the pretrained model is {scale_ckpt}, "
                f"whereas value from `{scale}` is {scale_final}."
            )
    else:
        raise ValueError(f"`{k}` should be either 'null' or 'auto'.")

    # Number of average neighbors
    # null: use value from the pretrained model
    # auto: recompute from the dataset
    k = "num_average_neigh"
    avg_neigh_ckpt = ckpt_model[k]
    avg_neigh = config["model"].pop(k, None)

    if avg_neigh is None:
        avg_neigh_final = avg_neigh_ckpt
    elif isinstance(avg_neigh, str):
        if avg_neigh.lower() == "auto":
            avg_neigh_final = dataset.get_num_average_neigh()
        else:
            raise ValueError(f"`{k}` should be either 'null' or 'auto'.")

        consistent = avg_neigh_ckpt is not None and bool(
            avg_neigh_final == avg_neigh_ckpt
        )
        if not consistent:
            warnings.warn(
                f"Inconsistent `{k}`. Value in the pretrained model is "
                f"{avg_neigh_ckpt}, whereas value from `{avg_neigh}` is "
                f"{avg_neigh_final}."
            )
    else:
        raise ValueError(f"`{k}` should be either 'null' or 'auto'.")

    # Update the model config with inherited or explicitly overridden values.
    config["model"]["num_atom_types"] = len(ckpt_atomic_number)
    config["model"]["r_cut"] = r_cut
    config["model"]["atomic_energy_shift"] = shift_final
    config["model"]["atomic_energy_scale"] = scale_final
    config["model"]["num_average_neigh"] = avg_neigh_final
    config["model"].update(cutoff_values)

    print(f"Updated model configs - `num_atom_types`: {len(ckpt_atomic_number)}")
    print(f"Updated model configs - `r_cut`: {r_cut}")
    print(f"Updated model configs - `atomic_energy_shift`: {shift_final}")
    print(f"Updated model configs - `atomic_energy_scale`: {scale_final}")
    print(f"Updated model configs - `num_average_neigh`: {avg_neigh_final}")
    for name, value in cutoff_values.items():
        print(f"Updated model configs - `{name}`: {value}")

    return config


def _resolve_finetune_cutoff(name, value, checkpoint_value, dataset, atomic_numbers):
    """Resolve a magnetic cutoff while preserving its pretrained scalar/vector form."""
    if value is None:
        return checkpoint_value

    if isinstance(value, str):
        if value.lower() != "auto":
            raise ValueError(
                f"`model.{name}` should be either 'null', 'auto', or numeric."
            )
        stats = dataset.get_magmom_value_range(
            atomic_numbers, fill_absent_with_global=True
        )
        upper = name in ["m_cut", "m_max"]
        if checkpoint_value.ndim == 0:
            key = "global_max" if upper else "global_min"
            resolved = torch.tensor(stats[key])
        else:
            key = "per_species_max" if upper else "per_species_min"
            resolved = stats[key]
        resolved = 1.1 * resolved + (0.1 if upper else -0.1)
    else:
        resolved = torch.as_tensor(value, dtype=checkpoint_value.dtype)

    if not torch.equal(resolved, checkpoint_value):
        warnings.warn(
            f"Inconsistent `{name}`. Value in the pretrained model is "
            f"{checkpoint_value}, whereas the finetuning value is {resolved}."
        )

    return resolved


def check_configs(config: dict):
    if (
        config["loss"].get("forces_ratio", 0.0) > 1e-8
        and "forces" not in config["data"]["target_names"]
    ):
        raise ValueError(
            "Config inconsistence: `forces_ratio` is set in `loss`, but `forces` not "
            "provided in `data.target_names`."
        )

    if (
        config["loss"].get("stress_ratio", 0.0) > 1e-8
        and "stress" not in config["data"]["target_names"]
    ):
        raise ValueError(
            "Config inconsistence: `stress_ratio` is set in `loss`, but `stress` not "
            "provided in `data.target_names`."
        )

    if (
        config["loss"].get("magnetic_forces_ratio", 0.0) > 1e-8
        and "magnetic_forces" not in config["data"]["target_names"]
    ):
        raise ValueError(
            "Config inconsistence: `magnetic_forces_ratio` is set in `loss`, but "
            "`magnetic_forces` not provided in `data.target_names`."
        )


def main(config: dict, model_class):
    L.seed_everything(config["seed_everything"])

    # Set default dtype
    dtype = config.get("default_dtype", "float32")
    torch.set_default_dtype(getattr(torch, dtype))

    # Get config from the pretrained model
    checkpoint = config.pop("restore_checkpoint", None)
    if checkpoint is None:
        raise ValueError("`restore_checkpoint` must be provided for finetuning.")
    d = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config_ckpt = d["hyper_parameters"]["other_hparams"]

    # Load data
    config = update_data_configs(config_ckpt, config)
    with timer("loading data"):
        train_loader, val_loader, test_loader = get_dataloaders(**config["data"])

    # Update model
    config = update_model_configs(config_ckpt, config, train_loader.dataset)

    # Add additional info to the config for record-keeping
    config["git_commit"] = get_git_commit()

    # Consistence checking
    check_configs(config)

    # Override ALL non-model hyperparameters from the config file
    names = {
        "loss": "loss_hparams",
        "metrics": "metrics_hparams",
        "ema": "ema_hparams",
        "optimizer": "optimizer_hparams",
        "lr_scheduler": "lr_scheduler_hparams",
    }
    overrides = {v: config.pop(k) for k, v in names.items()}
    overrides["other_hparams"] = config

    model = load_model(
        InteratomicPotentialLitModule,
        model_class,
        checkpoint,
        map_location="cpu",
        overrides=overrides,
        params_load_mode="ema",
        reset_ema_step=True,
    )

    # Train
    try:
        callbacks = instantiate_class(config["trainer"].pop("callbacks"))
    except KeyError:
        callbacks = None

    try:
        logger = instantiate_class(config["trainer"].pop("logger"))
    except KeyError:
        logger = None

    trainer = Trainer(callbacks=callbacks, logger=logger, **config["trainer"])

    # Train model
    with timer("model training"):
        trainer.fit(
            model,
            train_dataloaders=train_loader,
            val_dataloaders=val_loader,
            ckpt_path=None,
        )

    # Save the last epoch model
    # The behavior of `save_last` in ModelCheckpoint callback is buggy; save manually
    trainer.save_checkpoint("./last_epoch.ckpt")

    # Test results on the best model determined by the validation set
    with timer("testing the best model"):
        out = trainer.test(ckpt_path="best", dataloaders=test_loader)
    print("Best model test results:", out)
    print(f"Best checkpoint path: {trainer.checkpoint_callback.best_model_path}")

    # Validation results on the best model
    with timer("validating the best model"):
        out = trainer.validate(ckpt_path="best", dataloaders=val_loader)
    print("Best model val results:", out)


if __name__ == "__main__":
    model_class = InteratomicPotentialMagnetic
    config_file = Path(__file__).parent / "configs" / "config_ip_magnetic_finetune.yaml"

    config = get_args(config_file)
    pprint(config)

    # Set wandb proxy
    os.environ["WANDB_BASE_URL"] = config.pop("wandb_base_url")

    main(config, model_class)

    # Remove the processed data directory to save space
    shutil.rmtree("./processed", ignore_errors=True)
