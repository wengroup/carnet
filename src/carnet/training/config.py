"""Training configuration loading and interatomic potential settings.

The scripts read a plain ``dict`` config (see :func:`read_config`) and then resolve the
dataset-dependent fields of the ``data`` and ``model`` sections before building the
model. Two situations are supported:

- **From scratch** (``base_config=None``): derive ``atomic_number`` and common model values
  from the training set.
- **From a base config** (``base_config`` given): reconcile those same fields against
  an existing config and warn on inconsistency. The base config comes from a
  checkpoint's saved hparams (fine-tuning).

:func:`process_config_common` handles shared data resolution; the ``config_ip*`` modules
provide model-family-specific ``resolve_model_config`` functions.

The functions are grouped by audience: those used by all ``config_ip*`` modules come
first, then those used only by the magnetic families, then private helpers, with the
finetuning-consistency warning registry (`consistency_warning` and its tables) at the
end.
"""

import argparse
import itertools
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from pprint import pprint

import pandas as pd
import torch
import yaml
from ase.data import atomic_numbers as ASE_ATOMIC_NUMBERS

from carnet import warnings
from carnet.data.dataset import DatasetIP

from .utils import get_git_commit

# --------------------------------------------------------------------------------------
# common: shared by all interatomic-potential families
# --------------------------------------------------------------------------------------


def process_config_common(config: dict, base_config: dict | None = None) -> dict:
    """Resolve the ``data`` config, record the git commit, and validate.

    This covers the config steps that do not need the dataset. After calling it, build
    the dataloaders from ``config["data"]`` and then call the selected model family's
    ``resolve_model_config`` with the training dataset to finalize the model section.

    Args:
        config: Input configuration. Resolved data settings are returned in a new section.
        base_config: The base config to update, for example the config of a pretrained
            model. If ``None``, no base config is used.

    Returns:
        The updated config.
    """
    config = config | {"data": config["data"].copy()}
    if base_config is None:
        config = _resolve_data_from_scratch(config)
    else:
        config = _resolve_data_with_base(config, base_config)
    config["git_commit"] = get_git_commit()
    check_config(config)

    return config


def resolve_model_from_scratch_common(
    config: dict,
    dataset: DatasetIP,
    resolved_values: dict | None = None,
    one_body_m_cut: torch.Tensor | None = None,
) -> dict:
    """Fill the ``model`` config with the dataset-derived fields common to all families.

    Adds ``atomic_numbers`` and ``r_cut`` (copied from the ``data`` section) and the
    dataset-fit ``atomic_energy_shift``, ``atomic_energy_scale``, and
    ``num_average_neigh``, then merges in any family-specific values.

    Args:
        config: The entire config file.
        dataset: The training dataset, used to fit the energy shift/scale and count
            average neighbors.
        resolved_values: Family-specific values already resolved by the caller.
        one_body_m_cut: Magnetic magnitude cutoff used by the one-body energy fit.

    Returns:
        The updated config dict.
    """
    # params already provided in the `data` section of the config file
    r_cut = config["data"]["r_cut"]
    model_config = config["model"]

    for name in ["atomic_numbers", "r_cut"]:
        if name in model_config:
            raise ValueError(
                f"Parameter {name} already provided in the `data` section of the "
                "config file. Please remove it from the `model` section."
            )

    resolved_values = resolved_values or {}

    # atomic_energy_shift: a null config value leaves the model unshifted; otherwise fit
    # from the dataset ("auto") or read per-element constants from a file.
    shift_setting = model_config.get("atomic_energy_shift", None)
    if shift_setting is None:
        shift = fitted_energies = None
    else:
        shift, fitted_energies = _resolve_atomic_energy_shift(
            shift_setting,
            dataset,
            config["data"]["atomic_number"],
            config["data"]["atomic_number"],
            one_body_m_cut,
            model_config.get("atomic_energy_shift_basis_degree", 0),
        )

        if shift_setting == "auto":
            absent = sorted(set(config["data"]["atomic_number"]) - shift.keys())
            if absent:
                warnings.warn(
                    f"Declared atomic numbers {absent} are absent from the training dataset. "
                    "Using zero placeholders for their atomic energy shifts.",
                )
                for z in absent:
                    shift[z] = (
                        [0.0]
                        * (model_config.get("atomic_energy_shift_basis_degree", 0) + 1)
                        if one_body_m_cut is not None
                        else 0.0
                    )

    # atomic_energy_scale: a null config value leaves the model unscaled; otherwise a
    # number or "auto" (RMS force, or std of shift residuals when there are no forces).
    scale = model_config.get("atomic_energy_scale", None)
    if scale is not None:
        scale = _resolve_atomic_energy_scale(
            scale,
            dataset,
            config["data"].get("target_names", []),
            fitted_energies,
        )

    # num_average_neigh: defaults to "auto" (computed from the dataset).
    num_average_neigh = model_config.get("num_average_neigh", "auto")
    if num_average_neigh == "auto":
        num_average_neigh = dataset.get_num_average_neigh()

    return _apply_resolved_values(
        config,
        {
            "atomic_numbers": sorted(config["data"]["atomic_number"]),
            "r_cut": r_cut,
            "atomic_energy_shift": shift,
            "atomic_energy_scale": scale,
            "num_average_neigh": num_average_neigh,
            **resolved_values,
        },
    )


def resolve_model_with_base_common(
    config: dict,
    dataset: DatasetIP,
    base_config: dict,
    resolved_values: dict | None = None,
    one_body_m_cut: torch.Tensor | None = None,
) -> dict:
    """Reconcile the common ``model`` fields against a checkpoint for fine-tuning.

    Each of ``atomic_energy_shift``, ``atomic_energy_scale``, and ``num_average_neigh``
    reuses the pretrained value when left ``null`` in the config, or is recomputed from
    the finetuning dataset and warned about if it differs from the pretrained value.
    ``atomic_numbers`` and ``r_cut`` follow the checkpoint, and any family-specific
    values are merged in.

    Args:
        config: The entire finetuning config.
        dataset: The finetuning training dataset.
        base_config: The base config to update, for example the config of a pretrained
            model.
        resolved_values: Family-specific values already resolved by the caller.
        one_body_m_cut: Magnetic magnitude cutoff used by the one-body energy fit.

    Returns:
        The updated config dict.
    """
    base_model_config = base_config["model"]
    model_config = config["model"]

    # Pinned to the checkpoint's species by `_resolve_data_with_base` (config must not
    # provide `atomic_number` when finetuning).
    base_atomic_numbers = config["data"]["atomic_number"]
    final_r_cut = config["data"]["r_cut"]

    dataset_atomic_numbers = dataset.get_atomic_number()

    resolved_values = resolved_values or {}

    # atomic_energy_shift: a null config value reuses the checkpoint; otherwise recompute
    # the overridden species and merge them onto the checkpoint shift, warning on change.
    k = "atomic_energy_shift"
    base_shift = base_model_config[k]
    shift = model_config.get(k, None)
    fitted_energies = None

    if shift is None:
        final_shift = base_shift
    else:
        base_shift_degree = base_model_config.get("atomic_energy_shift_basis_degree", 0)
        final_shift, fitted_energies = _resolve_atomic_energy_shift(
            shift,
            dataset,
            base_atomic_numbers,
            dataset_atomic_numbers,
            one_body_m_cut,
            base_shift_degree,
        )

        if base_shift is None:
            zero = (
                [0.0] * (base_shift_degree + 1) if one_body_m_cut is not None else 0.0
            )
            base_rows = dict.fromkeys(base_atomic_numbers, zero)
        else:
            base_rows = base_shift
        final_shift = {
            **base_rows,
            **{z: final_shift[z] for z in dataset_atomic_numbers},
        }
        should_warn, message = consistency_warning(k, base_shift, final_shift)
        if should_warn:
            warnings.warn(message)

    # atomic_energy_scale: a null config value reuses the checkpoint; otherwise recompute
    # and warn on change.
    k = "atomic_energy_scale"
    base_scale = base_model_config[k]
    scale = model_config.get(k, None)

    if scale is None:
        final_scale = base_scale
    else:
        final_scale = _resolve_atomic_energy_scale(
            scale,
            dataset,
            config["data"].get("target_names", []),
            fitted_energies,
        )
        should_warn, message = consistency_warning(k, base_scale, final_scale)
        if should_warn:
            warnings.warn(message)

    # num_average_neigh: a null config value reuses the checkpoint; "auto" recomputes
    # from the dataset.
    k = "num_average_neigh"
    base_num_average_neigh = base_model_config[k]
    num_average_neigh = model_config.get(k, None)

    if num_average_neigh is None:
        final_num_average_neigh = base_num_average_neigh
    elif num_average_neigh == "auto":
        final_num_average_neigh = dataset.get_num_average_neigh()
        should_warn, message = consistency_warning(
            k, base_num_average_neigh, final_num_average_neigh
        )
        if should_warn:
            warnings.warn(message)
    else:
        raise ValueError(f"`{k}` should be either `null` or `'auto'`.")

    return _apply_resolved_values(
        config,
        {
            "atomic_numbers": sorted(base_atomic_numbers),
            "r_cut": final_r_cut,
            "atomic_energy_shift": final_shift,
            "atomic_energy_scale": final_scale,
            "num_average_neigh": final_num_average_neigh,
            **resolved_values,
        },
    )


def read_cli_config(default_config: Path, description: str) -> dict:
    """Read the selected training configuration and apply its logging settings.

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


def read_config(path: Path) -> dict:
    """Load a YAML config file into a plain dict.

    Args:
        path: Path to the YAML config file.

    Returns:
        The parsed config as a nested dict.
    """
    with open(path, "r") as f:
        config = yaml.safe_load(f)

    return config


def check_config(config: dict) -> None:
    """Check that each enabled loss term has a matching target in the ``data`` section.

    Args:
        config: The full config dict (reads the ``loss`` and ``data`` sections).

    Raises:
        ValueError: If a per-target loss ratio is positive but the target is not
            requested in ``data.target_names``.
    """
    if (
        config["loss"].get("forces_ratio", 0.0) > 1e-8
        and "forces" not in config["data"]["target_names"]
    ):
        raise ValueError(
            "Config inconsistency: `forces_ratio` is set in `loss`, but `forces` not "
            "provided in `data.target_names`."
        )

    if (
        config["loss"].get("stress_ratio", 0.0) > 1e-8
        and "stress" not in config["data"]["target_names"]
    ):
        raise ValueError(
            "Config inconsistency: `stress_ratio` is set in `loss`, but `stress` not "
            "provided in `data.target_names`."
        )


def check_model_config_keys(model_config: dict, allowed_model_keys: list[str]) -> None:
    """Check model keys allowed when updating a base config.

    Args:
        model_config: The new model config containing values that may override the base.
        allowed_model_keys: Model keys that may be provided as overrides.

    Raises:
        ValueError: If ``model_config`` contains a key that cannot override the base.
    """
    for key in model_config:
        if key not in allowed_model_keys:
            raise ValueError(
                f"When finetuning, `{key}` should not be provided, since it needs to be "
                f"the same as (and will be set to) the corresponding value in the "
                "pretrained model. Please remove it from the `model` section of the "
                "config file. The allowed keys in the `model` section are: "
                f"{allowed_model_keys}."
            )


def merge_per_species_with_base(
    value: torch.Tensor, base_value: torch.Tensor, atomic_numbers: list[int]
) -> torch.Tensor:
    """Update a pretrained magnetic cutoff or moment scale during fine-tuning.

    Args:
        value: Shared scalar or a table indexed by atomic number.
        base_value: Pretrained tensor supplying values outside the fine-tuning subset.
        atomic_numbers: Elements whose rows should be updated.

    Returns:
        The shared scalar, or a copy of the pretrained table with updated rows.

    Raises:
        ValueError: If the tables have different trailing dimensions.
    """
    if value.ndim == 0:
        return value

    if base_value.shape[1:] != value.shape[1:]:
        raise ValueError(
            "Resolved per-species value has trailing shape "
            f"{tuple(value.shape[1:])}, but the pretrained value expects "
            f"{tuple(base_value.shape[1:])}."
        )
    final_value = base_value.clone()
    value = value.to(dtype=final_value.dtype, device=final_value.device)

    for z in atomic_numbers:
        final_value[z] = value[z]

    return final_value


# --------------------------------------------------------------------------------------
# magnetic: shared by the magnetic families
# --------------------------------------------------------------------------------------


def check_magnetic_forces(config: dict) -> None:
    """Require magnetic-force targets when their loss is enabled.

    Args:
        config: The full config dict (reads the ``loss`` and ``data`` sections).

    Raises:
        ValueError: If ``magnetic_forces_ratio`` is positive but ``magnetic_forces``
            is not requested in ``data.target_names``.
    """
    if (
        config["loss"].get("magnetic_forces_ratio", 0.0) > 1e-8
        and "magnetic_forces" not in config["data"]["target_names"]
    ):
        raise ValueError(
            "`magnetic_forces_ratio` is enabled, but `magnetic_forces` is absent "
            "from `data.target_names`."
        )


def resolve_magmom_cut(
    m_cutoff, bound: str, stats: dict, atomic_numbers: list[int]
) -> torch.Tensor:
    """Resolve a magnetic-moment cutoff from the shared config vocabulary.

    The same vocabulary is used by every magnetic family and by both training and
    fine-tuning:

    - ``float``: a single shared cutoff.
    - ``dict``: per-species cutoffs keyed by element symbol or atomic number.
    - ``"auto_global"``: a shared cutoff derived from the dataset extreme.
    - ``"auto_per_species"``: per-species cutoffs derived from the dataset extremes.

    Args:
        m_cutoff: One of the vocabulary entries above (the magnetic-moment cutoff,
            distinct from the radial length cutoff ``r_cut``).
        bound: ``"upper"`` or ``"lower"``; selects the dataset extreme and the sign of
            the padding offset used by the ``auto_*`` modes.
        stats: Magnetic-moment statistics from ``DatasetIPMagnetic.get_magmom_value_range``.
            Only read for the ``auto_*`` modes.
        atomic_numbers: All atomic numbers the cutoff is built over (the dataset's
            species when training from scratch, the pretrained model's when fine-tuning).

    Returns:
        A 0-D tensor for shared cutoffs, or a ``(max(Z) + 1,)`` tensor (indexed by
        atomic number) for per-species cutoffs.
    """
    offset = 0.1 if bound == "upper" else -0.1
    if type(m_cutoff) in [int, float]:
        return torch.tensor(float(m_cutoff))
    elif isinstance(m_cutoff, dict):
        cutoffs = {
            (ASE_ATOMIC_NUMBERS[k] if isinstance(k, str) else int(k)): float(v)
            for k, v in m_cutoff.items()
        }
        missing = [z for z in atomic_numbers if z not in cutoffs]
        if missing:
            raise ValueError(
                f"Per-species `{bound}` magnetic cutoff is missing atomic numbers "
                f"present in the dataset: {missing}."
            )
        cutoff = torch.ones(max(atomic_numbers) + 1)
        for z, value in cutoffs.items():
            cutoff[z] = value

        return cutoff
    elif m_cutoff == "auto_global":
        key = "global_max" if bound == "upper" else "global_min"
        return torch.tensor(1.1 * float(stats[key]) + offset)
    elif m_cutoff == "auto_per_species":
        key = "per_species_max" if bound == "upper" else "per_species_min"
        return 1.1 * stats[key] + offset
    else:
        raise ValueError(
            "Magnetic cutoffs must be a float, dict, 'auto_global', or "
            f"'auto_per_species'; got {m_cutoff!r}."
        )


def resolve_magmom_cut_with_base(
    name: str,
    m_cutoff,
    base_cutoff: torch.Tensor,
    stats: dict | None,
    base_atomic_numbers: list[int],
    atomic_numbers: list[int],
    bound: str,
) -> torch.Tensor:
    """Resolve one magnetic-moment cutoff for fine-tuning.

    A ``None`` ``m_cutoff`` reuses the checkpoint cutoff. Otherwise it is resolved from
    the finetuning dataset with the shared vocabulary (:func:`resolve_magmom_cut`), cast
    to the checkpoint dtype/device, required to match the checkpoint shape, and (for a
    per-species cutoff) merged so only the dataset's atomic numbers are updated.

    Args:
        name: Config key (e.g. ``"m_cut"``); used in error and warning messages.
        m_cutoff: A vocabulary entry accepted by :func:`resolve_magmom_cut`, or ``None``
            to reuse the checkpoint cutoff.
        base_cutoff: The pretrained cutoff tensor.
        stats: Dataset statistics; may be ``None`` when ``m_cutoff`` is ``None``.
        base_atomic_numbers: All atomic numbers supported by the model.
        atomic_numbers: Atomic numbers present in the fine-tuning dataset (the
            rows recomputed for a per-species cutoff).
        bound: ``"upper"`` or ``"lower"``.

    Returns:
        The resolved cutoff tensor.
    """
    if m_cutoff is None:
        return base_cutoff

    final_cutoff = resolve_magmom_cut(m_cutoff, bound, stats, base_atomic_numbers).to(
        dtype=base_cutoff.dtype, device=base_cutoff.device
    )
    if final_cutoff.shape != base_cutoff.shape:
        raise ValueError(
            f"`model.{name}` must preserve the pretrained cutoff shape "
            f"{base_cutoff.shape}; got {final_cutoff.shape}."
        )
    final_cutoff = merge_per_species_with_base(
        final_cutoff, base_cutoff, atomic_numbers
    )
    should_warn, message = consistency_warning(name, base_cutoff, final_cutoff)
    if should_warn:
        warnings.warn(message)

    return final_cutoff


# --------------------------------------------------------------------------------------
# private helpers
# --------------------------------------------------------------------------------------


def _resolve_data_from_scratch(config: dict) -> dict:
    """Derive ``atomic_number`` from the training set when the config omits it.

    The supported species are inferred from the trainset so they need not be listed in
    the config; the result is sorted, which the LAMMPS interface relies on.

    Args:
        config: The full config dict; its ``data`` section is updated in place.

    Returns:
        The updated config.
    """

    atomic_numbers = config["data"].get("atomic_number", None)
    if atomic_numbers is None:
        data_config = config["data"]
        atomic_number_column = data_config.get("column_names", {}).get(
            "atomic_number", "atomic_number"
        )
        dataset_atomic_numbers = []
        for filename in _get_training_filenames(data_config):
            dataset_atomic_numbers.append(
                _read_atomic_numbers(filename, atomic_number_column)
            )
        # Should be sorted, the lammps interfaces uses this
        atomic_numbers = sorted(
            set(itertools.chain.from_iterable(dataset_atomic_numbers))
        )

        config["data"]["atomic_number"] = atomic_numbers
        print(f"Updated data configs - `atomic_number`: {atomic_numbers}")

    return config


def _resolve_data_with_base(config: dict, base_config: dict) -> dict:
    """Pull data settings that must match the pretrained model from the checkpoint.

    Architecture-dependent data settings default to the checkpoint. In particular:
    - r_cut: a ``null`` config value reuses the checkpoint value; a number overrides it.
    - atomic_number: taken from the checkpoint; must not be set in the config. The
      finetuning dataset's atomic numbers must be a subset of the pretrained model's.

    Args:
        config: The finetuning config; its ``data`` section is updated in place.
        base_config: The base config to update, for example the config of a pretrained
            model. Its ``data`` section supplies ``r_cut`` and ``atomic_number``.

    Returns:
        The updated config.

    Raises:
        ValueError: If ``atomic_number`` is set in the config, or the dataset's atomic
            numbers are not a subset of the pretrained model's.
    """
    # r_cut: a null config value inherits the checkpoint; an explicit value overrides it.
    k = "r_cut"
    data_config = config["data"]
    base_data_config = base_config["data"]
    base_r_cut = base_data_config[k]
    r_cut = data_config.get(k)
    if r_cut is None:
        final_r_cut = base_r_cut
    else:
        final_r_cut = r_cut
    should_warn, message = consistency_warning(k, base_r_cut, final_r_cut)
    if should_warn:
        warnings.warn(message)
    data_config[k] = final_r_cut
    print(f"Updated data configs - `{k}`: {final_r_cut}")

    # atomic_number: must come from the checkpoint, not the config.
    k = "atomic_number"
    base_atomic_numbers = base_data_config[k]
    if k in data_config:
        raise ValueError(
            f"`{k}` should not be provided. Its value will be determined from the "
            f"pretrained model. Please remove it from the `data` section of the "
            f"config file."
        )

    # Ensure the dataset's atomic numbers are a subset of the pretrained model's; if
    # not, the checkpoint is not pretrained on the dataset's species and finetuning
    # may not work well.
    atomic_number_column = data_config.get("column_names", {}).get(
        "atomic_number", "atomic_number"
    )
    dataset_atomic_numbers = []
    for filename in _get_training_filenames(data_config):
        dataset_atomic_numbers.append(
            _read_atomic_numbers(filename, atomic_number_column)
        )
    atomic_numbers = set(itertools.chain.from_iterable(dataset_atomic_numbers))
    if not atomic_numbers.issubset(set(base_atomic_numbers)):
        raise ValueError(
            "The pretrained model supports the following atomic numbers: "
            f"{base_atomic_numbers}; while the atomic numbers in the dataset "
            f"are {sorted(atomic_numbers)}."
        )
    data_config[k] = base_atomic_numbers
    print(f"Updated data configs - `{k}`: {base_atomic_numbers}")

    return config


def _read_atomic_numbers(filename, column):
    suffix = Path(filename).suffix.lower()
    if suffix == ".pt":
        payload = DatasetIP.read_processed(filename)

        return payload["data"]["atomic_number"].unique().tolist()
    if suffix == ".json":
        df = pd.read_json(filename)

        return list(itertools.chain.from_iterable(df[column].to_list()))

    raise ValueError("Dataset input must be a .json or .pt file.")


def _get_training_filenames(data_config: dict) -> list[str]:
    """Return every training source named by standard or replay data config."""
    filenames = [data_config["trainset_filename"]]
    sampling = data_config.get("sampling")
    if sampling is not None and sampling.get("mode") == "replay":
        try:
            filenames.append(sampling["replay_trainset_filename"])
        except KeyError as exc:
            raise ValueError(
                "Replay sampling requires `sampling.replay_trainset_filename`."
            ) from exc

    return filenames


def _apply_resolved_values(config: dict, resolved_values: dict) -> dict:
    """Return a new model section with the resolved values and log each one.

    Args:
        config: Input configuration containing the requested model options.
        resolved_values: Resolved ``{name: value}`` pairs, in logging order.

    Returns:
        The updated config.
    """
    model = config["model"] | resolved_values
    for name, value in resolved_values.items():
        print(f"Updated model configs - `{name}`: {value}")

    return config | {"model": model}


def _resolve_atomic_energy_shift(
    shift,
    dataset: DatasetIP,
    base_atomic_numbers: list[int],
    dataset_atomic_numbers: list[int],
    one_body_m_cut: torch.Tensor | None,
    basis_degree: int,
) -> tuple[dict[int, float | list[float]], torch.Tensor | None]:
    """Resolve a non-null atomic-energy shift from a dataset or file.

    Args:
        shift: The ``atomic_energy_shift`` config value: ``"auto"`` (fit from the
            dataset) or a path to an atomic-energy JSON file.
        dataset: Dataset used for automatic fitting.
        base_atomic_numbers: Atomic numbers supported by the model.
        dataset_atomic_numbers: Atomic numbers present in the current training dataset.
            A shift file must provide all of these species.
        one_body_m_cut: Magnetic magnitude cutoff, or ``None`` for a non-magnetic model.
        basis_degree: Degree of the magnetic one-body Chebyshev expansion.

    Returns:
        A ``(shift, fitted_energies)`` pair. ``fitted_energies`` holds the per-config
        energies from the ``"auto"`` fit, and is ``None`` for a file-based shift.
    """
    magnetic_shift = one_body_m_cut is not None

    if not isinstance(shift, str):
        raise ValueError(
            "`atomic_energy_shift` should be 'auto' or a path to a file providing "
            "atomic energies."
        )
    elif shift == "auto":
        # Fit one-body energies from the dataset; magnetic models additionally expand
        # the shift over the magnetic-moment basis.
        if magnetic_shift:
            return dataset.get_linear_fit_atomic_energy_magnetic(
                basis_degree, one_body_m_cut
            )

        return dataset.get_linear_fit_atomic_energy()
    else:
        # Per-element constants read from a file; no fitted energies are produced.
        shift = _build_atomic_energy_shift_from_file(
            shift,
            base_atomic_numbers,
            dataset_atomic_numbers,
            magnetic_shift,
            basis_degree,
        )

        return shift, None


def _build_atomic_energy_shift_from_file(
    path: str,
    base_atomic_numbers: list[int],
    dataset_atomic_numbers: list[int],
    magnetic_shift: bool,
    basis_degree: int,
) -> dict[int, float | list[float]]:
    """Build a per-element atomic-energy shift from a file of coefficients.

    The ``energy`` column is the constant (degree-0) energy of each element. A magnetic
    shift of degree ``d`` additionally needs the columns ``energy_1`` ... ``energy_d``,
    the coefficients of the Chebyshev expansion in the moment magnitude (the same layout
    as the fitted shift ``W[z, n]``).

    Args:
        path: Path to a JSON file with ``atomic_number`` and ``energy`` columns, plus
            ``energy_1`` ... ``energy_<basis_degree>`` for a magnetic shift of that
            degree.
        base_atomic_numbers: Atomic numbers supported by the model.
        dataset_atomic_numbers: Atomic numbers present in the current training dataset.
            Every one must appear in the file.
        magnetic_shift: Whether the model expands the shift over a magnetic basis.
        basis_degree: Degree of the magnetic basis.

    Returns:
        A dictionary keyed by atomic number, with a scalar shift or a list of
        magnetic basis coefficients per element.

    Raises:
        ValueError: If the file contains species not supported by the model, omits a
            species present in the dataset, or its coefficient columns do not match the
            degree of the shift.
    """
    df = _read_atomic_energy_file(path)

    file_atomic_numbers = [int(z) for z in df["atomic_number"]]
    unsupported = set(file_atomic_numbers).difference(base_atomic_numbers)
    if unsupported:
        raise ValueError(
            "Atomic-energy shift file contains species not supported by the "
            f"model: {sorted(unsupported)}."
        )
    missing = set(dataset_atomic_numbers).difference(file_atomic_numbers)
    if missing:
        raise ValueError(
            "Atomic-energy shift file does not provide values for dataset species: "
            f"{sorted(missing)}."
        )

    degree = basis_degree if magnetic_shift else 0
    columns = ["energy"] + [f"energy_{n}" for n in range(1, degree + 1)]
    extra = [c for c in df.columns if c.startswith("energy") and c not in columns]
    missing_columns = [c for c in columns if c not in df.columns]
    if missing_columns or extra:
        raise ValueError(
            f"A `atomic_energy_shift` file for a shift of degree {degree} must have "
            f"the coefficient columns {columns}; found missing {missing_columns} and "
            f"unexpected {extra}."
        )

    shift = {
        z: [0.0] * len(columns) if magnetic_shift else 0.0 for z in base_atomic_numbers
    }
    for _, row in df.iterrows():
        z = int(row["atomic_number"])
        shift[z] = (
            [float(row[c]) for c in columns] if magnetic_shift else float(row["energy"])
        )

    return shift


def _read_atomic_energy_file(path: str) -> pd.DataFrame:
    """Read a JSON file of per-element atomic energies after validating its path.

    Args:
        path: Path to a JSON file with ``atomic_number`` and ``energy`` columns.

    Returns:
        The file contents as a DataFrame.

    Raises:
        ValueError: If the path does not point to an existing file.
    """
    if not Path(path).is_file():
        raise ValueError(f"File providing atomic energy does not exist: {path}")

    return pd.read_json(path)


def _resolve_atomic_energy_scale(
    scale,
    dataset: DatasetIP,
    target_names: list[str],
    fitted_energies: torch.Tensor | None,
) -> torch.Tensor | float:
    """Resolve a non-null atomic-energy scale (an explicit number or ``"auto"``).

    Args:
        scale: The ``atomic_energy_scale`` config value: a number (used verbatim) or
            ``"auto"`` (RMS force, or std of the one-body-shift residuals when there are
            no forces). A zero statistic or a singleton residual uses a unit scale.
        dataset: The training dataset, used to compute the ``"auto"`` scale.
        target_names: The trained targets; ``"forces"`` selects the RMS-force scale.
        fitted_energies: Per-config energies from a fitted ``atomic_energy_shift``;
            required for the no-forces ``"auto"`` fallback (residual std).

    Returns:
        The resolved scale as a 0-D tensor.

    Raises:
        ValueError: If ``scale`` is not a number or ``"auto"``, or the no-forces
            ``"auto"`` fallback is requested without ``fitted_energies``.
    """
    if type(scale) in [int, float]:
        return torch.tensor(float(scale))
    elif scale != "auto":
        raise ValueError(
            "`atomic_energy_scale` should be a number, `null`, or `'auto'`; "
            f"got {scale!r}"
        )
    # "auto": use the RMS force when forces are trained; otherwise fall back to the std
    # of the one-body-shift residuals, which needs fitted energies from a fitted shift.
    elif "forces" in target_names:
        auto_scale = dataset.get_root_mean_square_force()
    elif fitted_energies is None:
        raise ValueError(
            "`atomic_energy_scale: auto` without forces requires "
            "`atomic_energy_shift: auto` so that fitted energies are "
            "available to compute residuals."
        )
    else:
        if fitted_energies.numel() == 1:
            return fitted_energies.new_ones(())
        auto_scale = dataset.get_std_residual_atomic_energy(fitted_energies)

    if not torch.isfinite(auto_scale):
        raise ValueError(
            "Automatic atomic energy scale is nonfinite; check the training targets."
        )
    if auto_scale == 0:
        return torch.ones_like(auto_scale)

    return auto_scale


# --------------------------------------------------------------------------------------
# finetuning consistency warnings
# --------------------------------------------------------------------------------------
#
# When fine-tuning from a pretrained (base) model, several config values should match the
# base for the pretrained weights to stay valid (and a few, like `atomic_energy_shift`,
# are instead expected to adapt to the new dataset). Rather than scattering the warning
# text across the resolvers, the expectation and reason for each parameter are centralized
# here; every resolution site calls `consistency_warning` and issues the returned message
# itself, so each warning is attributed to its own resolver rather than to this module.


class WarningReason(str, Enum):
    """Reason text for a finetuning-consistency warning."""

    radial_cutoff = (
        "Changing `r_cut` changes the number of neighbors per atom, and thus the feature "
        "distribution the pretrained weights were tuned for, which may lead to unstable "
        "finetuning."
    )
    energy_shift = (
        "The atomic energy shift is the per-element energy reference and should track the "
        "finetuning dataset's DFT settings (e.g. functional and accuracy), so it is "
        "expected to differ from the pretrained model."
    )
    energy_scale = (
        "Changing `atomic_energy_scale` rescales the energy target the pretrained weights "
        "were tuned for, which may lead to unstable finetuning."
    )
    neighbor_normalization = (
        "Changing `num_average_neigh` rescales the neighbor aggregation normalization the "
        "pretrained weights were tuned for, which may lead to unstable finetuning."
    )
    magnetic_cutoff = (
        "Changing the magnetic basis normalization range the pretrained weights were "
        "tuned for may lead to unstable finetuning."
    )
    magmom_normalization = (
        "Changing the magnetic-moment normalization the pretrained weights were tuned for "
        "may lead to unstable finetuning."
    )


@dataclass(frozen=True)
class ConsistencyRule:
    """Whether a finetuning value should match the base value, and why.

    Args:
        expect_same: Whether the resolved (finetuning) value is expected to equal the base
            value. ``True`` warns when it changed; ``False`` warns when it did *not* change
            (e.g. `atomic_energy_shift`, which should adapt to the finetuning dataset).
        reason: The `WarningReason` explaining the expectation.
    """

    expect_same: bool
    reason: WarningReason


# Per-parameter consistency expectation, keyed by config parameter name.
_FINETUNE_CONSISTENCY: dict[str, ConsistencyRule] = {
    "r_cut": ConsistencyRule(expect_same=True, reason=WarningReason.radial_cutoff),
    "atomic_energy_shift": ConsistencyRule(
        expect_same=False, reason=WarningReason.energy_shift
    ),
    "atomic_energy_scale": ConsistencyRule(
        expect_same=True, reason=WarningReason.energy_scale
    ),
    "num_average_neigh": ConsistencyRule(
        expect_same=True, reason=WarningReason.neighbor_normalization
    ),
    "m_cut": ConsistencyRule(expect_same=True, reason=WarningReason.magnetic_cutoff),
    "magmom_scale": ConsistencyRule(
        expect_same=True, reason=WarningReason.magmom_normalization
    ),
}


def consistency_warning(name: str, base_value, final_value) -> tuple[bool, str]:
    """Build the finetuning-consistency warning for a resolved value, if any.

    Looks up ``name`` in `_FINETUNE_CONSISTENCY` for whether the finetuning value is
    expected to equal the pretrained (base) value and the reason, and reports whether the
    expectation is violated together with the message to issue. The caller issues the
    warning itself (``warnings.warn``) so it is attributed to the real resolution site
    rather than to this helper.

    Args:
        name: The config parameter name; must be a key of `_FINETUNE_CONSISTENCY`.
        base_value: The value from the pretrained model (may be ``None`` if the
            pretrained model did not set it).
        final_value: The resolved finetuning value.

    Returns:
        ``(should_warn, message)``; ``message`` is empty when ``should_warn`` is False.
    """
    rule = _FINETUNE_CONSISTENCY[name]
    if _values_equal(base_value, final_value) == rule.expect_same:
        return False, ""

    reason = rule.reason.value
    if rule.expect_same:
        message = (
            f"Inconsistent `{name}`. Value in the pretrained model is {base_value}, "
            f"whereas the finetuning value is {final_value}. {reason}"
        )
    else:
        message = (
            f"`{name}` matches the pretrained value ({base_value}), but it is expected "
            f"to differ when fine-tuning. {reason}"
        )

    return True, message


def _values_equal(a, b) -> bool:
    """Compare two config values, treating ``None`` and tensors correctly.

    A ``None`` is equal only to another ``None`` (a missing pretrained value never equals
    a resolved one); tensors compare by shape and (tolerant) element closeness; everything
    else compares with ``==``.

    Tensors use ``allclose`` rather than exact equality because the ``auto`` recompute
    paths can produce tiny floating-point differences (reduction order, dtype/device
    casts) on otherwise identical data, which exact equality would flag as a spurious
    inconsistency. The shape is still checked exactly, since ``allclose`` broadcasts.
    """
    if a is None or b is None:
        return a is b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(
            _values_equal(
                torch.as_tensor(a[z], dtype=torch.float64),
                torch.as_tensor(b[z], dtype=torch.float64),
            )
            for z in a
        )
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        a, b = torch.as_tensor(a), torch.as_tensor(b)
        return a.shape == b.shape and torch.allclose(
            a.to(torch.float64), b.to(torch.float64)
        )

    return bool(a == b)
