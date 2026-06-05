import itertools
import os
import shutil
from pathlib import Path
from pprint import pprint

import lightning as L
import pandas as pd
import torch
from ase.data import atomic_numbers as ASE_ATOMIC_NUMBERS
from lightning import Trainer
from torch_geometric.loader.dataloader import DataLoader

from carnet.data.dataset import DatasetIP
from carnet.data.transform import ConsecutiveAtomType
from carnet.model.ip import (
    InteratomicPotentialMagnetic,
)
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


def update_data_configs(config: dict) -> dict:
    """Get atomic number from the train set, so we do not need to provide it in the
    config file"""

    atomic_number = config["data"].get("atomic_number", None)
    if atomic_number is None:
        filename = config["data"]["trainset_filename"]
        df = pd.read_json(filename)
        atomic_number = df["atomic_number"].to_list()
        # Should be sorted, the lammps interfaces uses this
        unique_atomic_number = sorted(set(itertools.chain.from_iterable(atomic_number)))

        config["data"]["atomic_number"] = unique_atomic_number

        print(f"Updated data configs - `atomic_number`: {unique_atomic_number}")

    return config


def resolve_magmom_cut(
    value: float | dict | str,
    bound: str,
    stats: dict,
    atomic_numbers: list[int],
) -> torch.Tensor:
    """Resolve a magnetic-cutoff config value into a tensor.

    The shape of the returned tensor reflects whether the input is shared across
    species or per-species — downstream code (``ChebyshevBasis``) dispatches on
    that shape:

      - ``float`` — one value shared by all species → returns a **0-D** tensor.
      - ``"auto_global"`` — one value from the whole dataset
        (``1.1 * max + 0.1`` upper, ``1.1 * min - 0.1`` lower) → returns **0-D**.
      - ``dict`` — ``{element: value}``, keyed by element symbol (e.g. ``Fe``) or
        atomic number → returns **1-D** of shape ``(max_Z+1,)`` indexed by atomic
        number.
      - ``"auto_per_species"`` — same auto formula computed per species → returns
        **1-D** of shape ``(max_Z+1,)``.

    Args:
        value: The config value.
        bound: ``"upper"`` (m_cut / m_max) or ``"lower"`` (m_min); selects the auto
            formula and which dataset statistic to use.
        stats: Output of :meth:`DatasetIP.get_magmom_value_range`.
        atomic_numbers: Ordered unique atomic numbers (used only by the per-species
            modes to size and validate the 1-D output).

    Returns:
        0-D tensor for shared modes, 1-D ``(max_Z+1,)`` tensor for per-species modes.
        Slots for atomic numbers absent from the dataset are filled with a valid
        fallback (they are never indexed at runtime).
    """

    def auto(x: float) -> float:
        return 1.1 * x + 0.1 if bound == "upper" else 1.1 * x - 0.1

    # Use exact types because bool is a subclass of int in Python.
    if type(value) in (int, float):
        return torch.tensor(float(value))
    if value == "auto_global":
        key = "global_max" if bound == "upper" else "global_min"
        return torch.tensor(float(auto(stats[key])))

    # Per-species modes: produce a (max_Z+1,) tensor indexed by atomic number.
    max_z = max(atomic_numbers)
    if isinstance(value, dict):
        resolved = {
            (ASE_ATOMIC_NUMBERS[k] if isinstance(k, str) else int(k)): float(v)
            for k, v in value.items()
        }
        missing = [z for z in atomic_numbers if z not in resolved]
        if missing:
            raise ValueError(
                f"Per-species magnetic cutoff dict is missing species {missing} "
                f"(atomic numbers) present in the dataset."
            )
        out = torch.ones(max_z + 1)  # fallback for absent species (never indexed)
        for z, v in resolved.items():
            out[z] = v

        return out
    if value == "auto_per_species":
        pkey = "per_species_max" if bound == "upper" else "per_species_min"
        # Element-wise auto formula. get_magmom_value_range fills absent species'
        # slots with the global value, so no inf-substitution is needed here.
        per_species = stats[pkey]
        return 1.1 * per_species + (0.1 if bound == "upper" else -0.1)

    raise ValueError(
        f"Magnetic cutoff must be a float, a dict, 'auto_global', or "
        f"'auto_per_species'; got {value!r}"
    )


def update_model_configs(config: dict, dataset: DatasetIP) -> dict:
    """Update the model configs in the config file.

    A couple of internally determined parameters are added to the `model` section of
    the config file.

    Args:
        config: The entire config file.
        dataset: The dataset object.

    Returns:
        Update config dict.
    """
    # params already provided in the `data` section of the config file
    num_atom_types = len(config["data"]["atomic_number"])
    r_cut = config["data"]["r_cut"]
    model_config = config["model"]

    for name in ["num_atom_types", "r_cut"]:
        if name in model_config:
            raise ValueError(
                f"Parameter {name} already provided in the `data` section of the "
                "config file. Please remove it from the `model` section."
            )

    # Magnetic-moment cutoffs: resolve the config (float / dict / "auto_global" /
    # "auto_per_species") into per-atomic-number tensors. Done before the atomic-energy
    # shift fit so the fit normalization uses the same per-species cutoff as the model.
    #   - full magnetic model  → `m_cut`           (magnitude ‖m‖ ∈ [0, m_cut])
    #   - collinear model      → `m_min` / `m_max` (signed moment ∈ [m_min, m_max])
    atomic_numbers = config["data"]["atomic_number"]
    # Magnitude cutoff passed to the one-body energy fit: m_cut for full magnetic,
    # max(|m_min|, |m_max|) for collinear (the shift depends on |m|).
    one_body_m_cut = None
    is_magnetic = "m_cut" in model_config
    is_collinear = "m_max" in model_config
    if is_magnetic or is_collinear:
        # Fill absent-species slots with the global value: the resolved cutoff lands
        # in model buffers (state_dict, wandb logs, etc.) and should be finite even
        # at slots that are never indexed at runtime.
        stats = dataset.get_magmom_value_range(
            atomic_numbers, fill_absent_with_global=True
        )
        if is_magnetic:
            m_cut = resolve_magmom_cut(
                model_config["m_cut"], "upper", stats, atomic_numbers
            )
            one_body_m_cut = m_cut
            model_config["m_cut"] = m_cut
            print(f"Updated model configs - `m_cut`: {m_cut}")
        else:
            m_min = resolve_magmom_cut(
                model_config["m_min"], "lower", stats, atomic_numbers
            )
            m_max = resolve_magmom_cut(
                model_config["m_max"], "upper", stats, atomic_numbers
            )
            # ChebyshevBasis requires r_min and r_max to share rank/shape. Catch the
            # mixed-mode config (e.g. m_min='3.0', m_max='auto_per_species') early with
            # a clear message instead of letting the model construction raise.
            if m_min.ndim != m_max.ndim:
                raise ValueError(
                    "`m_min` and `m_max` must resolve to the same rank: both shared "
                    "(float / 'auto_global') or both per-species (dict / "
                    f"'auto_per_species'). Got m_min ndim={m_min.ndim}, "
                    f"m_max ndim={m_max.ndim}."
                )
            one_body_m_cut = torch.maximum(m_min.abs(), m_max.abs())

            model_config["m_min"] = m_min
            model_config["m_max"] = m_max
            print(f"Updated model configs - `m_min`: {m_min}")
            print(f"Updated model configs - `m_max`: {m_max}")

    # Atomic energy shift values
    # None: no shift applied.
    # "auto": fit from data via Chebyshev regression
    #         E_{0,z}(|m|) = Σ_n W[z,n] T_n(|m|/m_cut), n = 0…degree, where
    #         degree = atomic_energy_shift_basis_degree (default 0).
    #         degree=0 reduces to a per-element constant (element-count egression).
    #         For non-magnetic models without m_cut, degree is forced to 0 automatically.
    # path to file: read atomic energy from file
    # float/int: fixed value applied uniformly
    shift_raw = config["model"].pop("atomic_energy_shift", None)
    fitted_energies = None  # per-config fitted energies from the linear fit (if "auto")
    if shift_raw is None:
        shift = None
    elif isinstance(shift_raw, (float, int)):
        shift = torch.tensor(shift_raw)
    elif isinstance(shift_raw, str):
        if shift_raw.lower() == "auto":
            if one_body_m_cut is not None:
                # Magnetic/collinear model: Chebyshev expansion of degree `degree`,
                # normalized with the same per-species cutoff resolved above.
                degree = config["model"].get("atomic_energy_shift_basis_degree", 0)
                shift, fitted_energies = dataset.get_linear_fit_atomic_energy_magnetic(
                    degree, one_body_m_cut
                )
            else:
                # Non-magnetic model: no moment data; element-count regression (degree=0)
                shift, fitted_energies = dataset.get_linear_fit_atomic_energy()
        else:
            # Read atomic energy from file; set to zero for atomic numbers not present
            if Path(shift_raw).is_file():
                df = pd.read_json(shift_raw)
                max_atomic_number = max(df["atomic_number"])
                shift = torch.zeros(max_atomic_number + 1)
                for _, row in df.iterrows():
                    shift[row["atomic_number"]] = row["energy"]
            else:
                raise ValueError(
                    f"File providing atomic energy does not exist: {shift_raw}"
                )
    else:
        raise ValueError(
            "`atomic_energy_shift` should be either a float/int, 'auto', "
            "or a path to a file providing atomic energies."
        )

    scale = config["model"].pop("atomic_energy_scale", None)
    if scale is None:
        pass
    elif isinstance(scale, str):
        if scale.lower() == "auto":
            if "forces" in config["data"].get("target_names", []):
                scale = dataset.get_root_mean_square_force()
            else:
                # No forces in dataset: use std of per-atom residual energies.
                # fitted_energies is only available when shift is "auto"; for
                # file/scalar shifts the user must set scale explicitly.
                if fitted_energies is None:
                    raise ValueError(
                        "`atomic_energy_scale: auto` without forces requires "
                        "`atomic_energy_shift: auto` so that fitted energies are "
                        "available to compute residuals."
                    )
                scale = dataset.get_std_residual_atomic_energy(fitted_energies)
        else:
            raise ValueError(
                f"`atomic_energy_scale` should be either `None` or `'auto'`; got {scale}"
            )

    num_average_neigh = config["model"].pop("num_average_neigh", None)
    if num_average_neigh is None:
        num_average_neigh = "auto"
    if num_average_neigh.lower() == "auto":
        num_average_neigh = dataset.get_num_average_neigh()

    # magmom_scale: only relevant for magnetic models using "by_dataset" or "by_species" mode.
    mode = config["model"].get("magmom_polyadics_mode", None)
    if mode == "by_dataset":
        magmom_scale = dataset.get_magmom_rms()
        config["model"]["magmom_scale"] = magmom_scale
        print(f"Updated model configs - `magmom_scale`: {magmom_scale}")
    elif mode == "by_species":
        magmom_scale = dataset.get_magmom_rms_per_species(
            config["data"]["atomic_number"]
        )
        config["model"]["magmom_scale"] = magmom_scale
        print(f"Updated model configs - `magmom_scale`: {magmom_scale}")

    # update config file
    config["model"]["num_atom_types"] = num_atom_types
    config["model"]["r_cut"] = r_cut
    config["model"]["atomic_energy_shift"] = shift
    config["model"]["atomic_energy_scale"] = scale
    config["model"]["num_average_neigh"] = num_average_neigh

    print(f"Updated model configs - `num_atom_types`: {num_atom_types}")
    print(f"Updated model configs - `r_cut`: {r_cut}")
    print(f"Updated model configs - `atomic_energy_shift`: {shift}")
    print(f"Updated model configs - `atomic_energy_scale`: {scale}")
    print(f"Updated model configs - `num_average_neigh`: {num_average_neigh}")

    return config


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


def create_model(
    model_class,
    model_hparams: dict,
    loss_hparams=None,
    metrics_hparams=None,
    ema_hparams=None,
    optimizer_hparams=None,
    lr_scheduler_hparams=None,
    other_hparams: dict = None,
):
    m = model_class(**model_hparams)

    # TODO, enable jit
    # m = torch.jit.script(m)

    # torch.compile cannot work up to pytorch v2.4.0, because we need double gradients
    # to compute forces. Below is the error:
    # torch.compile with autograd does not support double backwards
    # Check the issue: https://github.com/pytorch/pytorch/issues/91469
    #
    # m = torch.compile(m)
    # TODO, It should work for tensor predictions

    model = InteratomicPotentialLitModule(
        m,
        loss_hparams=loss_hparams,
        metrics_hparams=metrics_hparams,
        ema_hparams=ema_hparams,
        optimizer_hparams=optimizer_hparams,
        lr_scheduler_hparams=lr_scheduler_hparams,
        other_hparams=other_hparams,
    )

    return model


def main(config: dict, model_class):
    L.seed_everything(config["seed_everything"])

    # Set default dtype
    dtype = config.get("default_dtype", "float32")
    torch.set_default_dtype(getattr(torch, dtype))

    # Load data
    config = update_data_configs(config)
    with timer("loading data"):
        train_loader, val_loader, test_loader = get_dataloaders(**config["data"])

    # Update model
    config = update_model_configs(config, train_loader.dataset)

    # Add Additional info to the config for record-keeping
    config["git_commit"] = get_git_commit()

    # Consistence checking
    check_configs(config)

    # Get model
    execution_mode = config.pop("execution_mode", "train")
    restore_checkpoint = config.pop("restore_checkpoint", None)

    # Training from scratch
    if execution_mode == "train" and restore_checkpoint is None:
        print("Training from scratch")

        model = create_model(
            model_class,
            config["model"],  # do not pop to pass to other_hparams to track with WandB
            loss_hparams=config.pop("loss"),
            metrics_hparams=config.pop("metrics"),
            ema_hparams=config.pop("ema"),
            optimizer_hparams=config.pop("optimizer"),
            lr_scheduler_hparams=config.pop("lr_scheduler"),
            other_hparams=config,
        )
        fit_ckpt_path = None

    # Resume training, restore model parameters and training state
    elif execution_mode == "train" and restore_checkpoint is not None:
        print(f"Resuming model from checkpoint: {restore_checkpoint}")

        model = load_model(
            InteratomicPotentialLitModule,
            model_class,
            restore_checkpoint,
            params_load_mode="separate",
        )
        fit_ckpt_path = restore_checkpoint

    # Finetuning, only restore model params
    elif execution_mode == "finetune":
        if restore_checkpoint is None:
            raise ValueError(
                "`restore_checkpoint` must be provided for `finetune` mode."
            )

        print(f"Finetuning model from checkpoint: {restore_checkpoint}")

        # Override ALL hyperparameters from the config file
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
            restore_checkpoint,
            overrides=overrides,
            params_load_mode="ema",
        )
        fit_ckpt_path = None

    else:
        raise ValueError(f"Unknown execution_mode: {execution_mode}")

    # Train
    try:
        callbacks = instantiate_class(config["trainer"].pop("callbacks"))
    except KeyError:
        callbacks = None

    try:
        logger = instantiate_class(config["trainer"].pop("logger"))

        ## For DEBUG only, should be commented out
        ## log gradients, parameter histogram and model topology
        ## For test run with small max_epoch, you might need to set `log_freq` to a
        ## smaller value (default is 100) so that this is executed at least once.
        # logger.watch(model, log="all", log_graph=False, log_freq=1)
    except KeyError:
        logger = None

    trainer = Trainer(callbacks=callbacks, logger=logger, **config["trainer"])

    # Train model
    with timer("model training"):
        trainer.fit(
            model,
            train_dataloaders=train_loader,
            val_dataloaders=val_loader,
            ckpt_path=fit_ckpt_path,
        )

    # Save the last epoch model
    # The behavior of  `save_last` in ModelCheckpoint callback is buggy; save manually
    trainer.save_checkpoint("./last_epoch.ckpt")

    # Test results on the best model determined by the validation set
    with timer("testing the best model"):
        out = trainer.test(ckpt_path="best", dataloaders=test_loader)
    print("Best model test results:", out)
    print(f"Best checkpoint path: {trainer.checkpoint_callback.best_model_path}")

    # Validation results on best model
    with timer("validating the best model"):
        out = trainer.validate(ckpt_path="best", dataloaders=val_loader)
    print("Best model val results:", out)


if __name__ == "__main__":
    # model_class = InteratomicPotential
    # config_file = Path(__file__).parent / "configs" / "config_ip.yaml"

    # model_class = InteratomicPotentialCollinear
    # config_file = Path(__file__).parent / "configs" / "config_ip_collinear.yaml"

    model_class = InteratomicPotentialMagnetic
    config_file = Path(__file__).parent / "configs" / "config_ip_magnetic.yaml"

    config = get_args(config_file)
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
