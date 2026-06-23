"""Config handling shared by the interatomic-potential training scripts.

The scripts read a plain ``dict`` config (see :func:`read_config`) and then resolve the
dataset-dependent fields of the ``data`` and ``model`` sections before building the
model. Two situations are supported:

- **From scratch** (``base=None``): derive ``atomic_number`` and common model values
  from the training set.
- **From a base config** (``base`` given): reconcile those same fields against an
  existing config and warn on inconsistency. The base comes from a checkpoint's saved
  hparams (fine-tuning).

:func:`process_config_common` handles shared data resolution; the ``config_ip*`` modules
provide model-family-specific ``resolve_model_config`` functions.

The functions are grouped by audience: those used by all ``config_ip*`` modules come
first, then those used only by the magnetic families, then private helpers.
"""

import itertools
from pathlib import Path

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


def read_config(path: Path) -> dict:
    """Load a YAML config file into a plain dict."""
    with open(path, "r") as f:
        config = yaml.safe_load(f)

    return config


def check_config(config: dict) -> None:
    """Check that each enabled loss term has a matching target in the ``data`` section.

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


def process_config_common(config: dict, base: dict | None = None) -> dict:
    """Resolve the ``data`` config, record the git commit, and validate.

    This covers the config steps that do not need the dataset. After calling it, build
    the dataloaders from ``config["data"]`` and then call the selected model family's
    ``resolve_model_config`` with the training dataset to finalize the model section.

    Args:
        config: The full config dict (mutated in place and returned).
        base: If given, reconcile the ``data`` section against this base config
            (fine-tuning) instead of deriving from the training set.

    Returns:
        The updated config.
    """
    if base is None:
        config = _resolve_data_from_scratch(config)
    else:
        config = _resolve_data_with_base(config, base)
    config["git_commit"] = get_git_commit()
    check_config(config)

    return config


def resolve_model_from_scratch_common(
    config: dict,
    dataset: DatasetIP,
    resolved_model_values: dict | None = None,
    one_body_m_cut: torch.Tensor | None = None,
) -> dict:
    """Fill the ``model`` config with the dataset-derived fields common to all families.

    Adds ``num_atom_types`` and ``r_cut`` (copied from the ``data`` section) and the
    dataset-fit ``atomic_energy_shift``, ``atomic_energy_scale``, and
    ``num_average_neigh``, then merges in any family-specific values.

    Args:
        config: The entire config file.
        dataset: The training dataset, used to fit the energy shift/scale and count
            average neighbors.
        resolved_model_values: Family-specific values already resolved by the caller.
        one_body_m_cut: Magnetic magnitude cutoff used by the one-body energy fit.

    Returns:
        The updated config dict.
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

    resolved_model_values = resolved_model_values or {}

    # atomic_energy_shift: a null config value leaves the model unshifted; otherwise fit
    # from the dataset ("auto") or read per-element constants from a file.
    shift_raw = model_config.pop("atomic_energy_shift", None)
    if shift_raw is None:
        shift = None
        fitted_energies = None
    else:
        shift, fitted_energies = _resolve_atomic_energy_shift(
            shift_raw,
            dataset,
            config["data"]["atomic_number"],
            one_body_m_cut,
            model_config.get("atomic_energy_shift_basis_degree", 0),
        )

    # atomic_energy_scale: a null config value leaves the model unscaled; otherwise a
    # number or "auto" (RMS force, or std of shift residuals when there are no forces).
    scale_raw = model_config.pop("atomic_energy_scale", None)
    if scale_raw is None:
        scale = None
    else:
        scale = _resolve_atomic_energy_scale(
            scale_raw,
            dataset,
            config["data"].get("target_names", []),
            fitted_energies,
        )

    # num_average_neigh: defaults to "auto" (computed from the dataset).
    num_average_neigh = model_config.pop("num_average_neigh", "auto")
    if num_average_neigh == "auto":
        num_average_neigh = dataset.get_num_average_neigh()

    return _apply_resolved_model_values(
        config,
        {
            "num_atom_types": num_atom_types,
            "r_cut": r_cut,
            "atomic_energy_shift": shift,
            "atomic_energy_scale": scale,
            "num_average_neigh": num_average_neigh,
            **resolved_model_values,
        },
    )


def resolve_model_with_base_common(
    config: dict,
    dataset: DatasetIP,
    base: dict,
    resolved_model_values: dict | None = None,
    one_body_m_cut: torch.Tensor | None = None,
) -> dict:
    """Reconcile the common ``model`` fields against a checkpoint for fine-tuning.

    Each of ``atomic_energy_shift``, ``atomic_energy_scale``, and ``num_average_neigh``
    reuses the pretrained value when left ``null`` in the config, or is recomputed from
    the finetuning dataset and warned about if it differs from the pretrained value.
    ``num_atom_types`` and ``r_cut`` follow the checkpoint, and any family-specific
    values are merged in.

    Args:
        config: The entire finetuning config.
        dataset: The finetuning training dataset.
        base: Config dict (`other_hparams`) from the checkpoint file.
        resolved_model_values: Family-specific values already selected and resolved.
        one_body_m_cut: Magnetic magnitude cutoff used by the one-body energy fit.

    Returns:
        The updated config dict.
    """
    # Keys the finetuning config may override. Family-specific keys (e.g. magnetic
    # cutoffs) are popped by the caller before delegating here, so only these common
    # keys may remain in the `model` section.
    allowed_model_keys = [
        "atomic_energy_shift",
        "atomic_energy_scale",
        "num_average_neigh",
    ]
    for k in config["model"]:
        if k not in allowed_model_keys:
            raise ValueError(
                f"When finetuning, `{k}` should not be provided, since it needs to be "
                f"the same as (and will be set to) the corresponding value in the "
                "pretrained model. Please remove it from the `model` section of the "
                "config file. The allowed keys in the `model` section are: "
                f"{allowed_model_keys}."
            )

    ckpt_model = base["model"]
    # Pinned to the checkpoint's species by `_resolve_data_with_base` (config must not
    # provide `atomic_number` when finetuning).
    atomic_numbers = config["data"]["atomic_number"]
    r_cut = config["data"]["r_cut"]
    resolved_model_values = resolved_model_values or {}

    # atomic_energy_shift: a null config value reuses the checkpoint; otherwise recompute
    # the overridden species and merge them onto the checkpoint shift, warning on change.
    k = "atomic_energy_shift"
    shift_ckpt = ckpt_model[k]
    shift_raw = config["model"].pop(k, None)
    fitted_energies = None

    if shift_raw is None:
        shift_final = shift_ckpt
    else:
        shift_degree = ckpt_model.get("atomic_energy_shift_basis_degree", 0)
        resolved_shift, fitted_energies = _resolve_atomic_energy_shift(
            shift_raw,
            dataset,
            atomic_numbers,
            one_body_m_cut,
            shift_degree,
        )
        atomic_numbers_override = _get_atomic_energy_shift_rows(shift_raw, dataset)
        shift_final = merge_per_species_with_base(
            resolved_shift, shift_ckpt, atomic_numbers_override, atomic_numbers
        )
        if shift_ckpt is None or not torch.equal(shift_final, shift_ckpt):
            warnings.warn(
                f"Inconsistent `{k}`. Value in the pretrained model is "
                f"{shift_ckpt}, whereas value from `{shift_raw}` is {resolved_shift}."
            )

    # atomic_energy_scale: a null config value reuses the checkpoint; otherwise recompute
    # and warn on change.
    k = "atomic_energy_scale"
    scale_ckpt = ckpt_model[k]
    scale_raw = config["model"].pop(k, None)

    if scale_raw is None:
        scale_final = scale_ckpt
    else:
        scale_final = _resolve_atomic_energy_scale(
            scale_raw,
            dataset,
            config["data"].get("target_names", []),
            fitted_energies,
        )
        if scale_ckpt is None or not bool(scale_final == scale_ckpt):
            warnings.warn(
                f"Inconsistent `{k}`. Value in the pretrained model is {scale_ckpt}, "
                f"whereas value from `{scale_raw}` is {scale_final}."
            )

    # num_average_neigh: a null config value reuses the checkpoint; "auto" recomputes
    # from the dataset.
    k = "num_average_neigh"
    avg_neigh_ckpt = ckpt_model[k]
    avg_neigh_raw = config["model"].pop(k, None)

    if avg_neigh_raw is None:
        avg_neigh_final = avg_neigh_ckpt
    elif avg_neigh_raw == "auto":
        avg_neigh_final = dataset.get_num_average_neigh()
        if avg_neigh_ckpt is None or not bool(avg_neigh_final == avg_neigh_ckpt):
            warnings.warn(
                f"Inconsistent `{k}`. Value in the pretrained model is "
                f"{avg_neigh_ckpt}, whereas value from `{avg_neigh_raw}` is "
                f"{avg_neigh_final}. Changing `num_average_neigh` rescales the neighbor "
                f"aggregation normalization the pretrained weights were tuned for, which "
                f"may lead to unstable finetuning."
            )
    else:
        raise ValueError(f"`{k}` should be either `null` or `'auto'`.")

    return _apply_resolved_model_values(
        config,
        {
            "num_atom_types": len(atomic_numbers),
            "r_cut": r_cut,
            "atomic_energy_shift": shift_final,
            "atomic_energy_scale": scale_final,
            "num_average_neigh": avg_neigh_final,
            **resolved_model_values,
        },
    )


def merge_per_species_with_base(
    resolved: torch.Tensor,
    checkpoint_value: torch.Tensor | None,
    atomic_numbers_override: list[int],
    atomic_numbers_base: list[int] | None = None,
) -> torch.Tensor:
    """Overlay a per-species fine-tuning override onto a pretrained value.

    During fine-tuning the dataset usually covers only a subset of the pretrained
    model's atomic numbers, so a freshly resolved per-species quantity (an
    ``atomic_energy_shift``, a per-species magnetic cutoff, a per-species
    ``magmom_scale``) is only meaningful for the atomic numbers the override covers. This
    copies the rows for ``atomic_numbers_override`` from ``resolved`` onto a copy of the
    checkpoint value, leaving every other atomic number at its pretrained value.

    A 0-D (scalar) ``resolved`` applies to all atomic numbers uniformly and is returned
    unchanged.

    Args:
        resolved: The freshly resolved value: a scalar, or an atomic-number-indexed
            tensor whose first dimension is the atomic-number axis (optionally followed
            by coefficient dimensions, as for a magnetic energy shift).
        checkpoint_value: The pretrained value to overlay onto. ``None`` starts from
            zeros and requires ``atomic_numbers_base`` to size the atomic-number axis.
        atomic_numbers_override: Atomic numbers whose rows the override provides; only
            these rows are copied from ``resolved``.
        atomic_numbers_base: All atomic numbers supported by the model; used only to size
            the zero base when ``checkpoint_value`` is ``None``.

    Returns:
        The merged tensor, shaped like ``checkpoint_value`` (or the zero base).
    """
    if resolved.ndim == 0:
        return resolved

    if checkpoint_value is None:
        shape = (max(atomic_numbers_base) + 1,) + tuple(resolved.shape[1:])
        merged = torch.zeros(shape, dtype=resolved.dtype, device=resolved.device)
    else:
        if checkpoint_value.shape[1:] != resolved.shape[1:]:
            raise ValueError(
                "Resolved per-species value has trailing shape "
                f"{tuple(resolved.shape[1:])}, but the pretrained value expects "
                f"{tuple(checkpoint_value.shape[1:])}."
            )
        merged = checkpoint_value.clone()
        resolved = resolved.to(dtype=merged.dtype, device=merged.device)

    for z in atomic_numbers_override:
        merged[z] = resolved[z]

    return merged


# --------------------------------------------------------------------------------------
# magnetic: shared by the magnetic families
# --------------------------------------------------------------------------------------


def check_magnetic_forces(config: dict) -> None:
    """Require magnetic-force targets when their loss is enabled.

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
    value, bound: str, stats: dict, atomic_numbers: list[int]
) -> torch.Tensor:
    """Resolve a magnetic-moment cutoff from the shared config vocabulary.

    The same vocabulary is used by every magnetic family and by both training and
    fine-tuning:

    - ``float``: a single shared cutoff.
    - ``dict``: per-species cutoffs keyed by element symbol or atomic number.
    - ``"auto_global"``: a shared cutoff derived from the dataset extreme.
    - ``"auto_per_species"``: per-species cutoffs derived from the dataset extremes.

    Args:
        value: One of the vocabulary entries above.
        bound: ``"upper"`` or ``"lower"``; selects the dataset extreme and the sign of
            the padding offset used by the ``auto_*`` modes.
        stats: Magnetic-moment statistics from ``DatasetIP.get_magmom_value_range``.
            Only read for the ``auto_*`` modes.
        atomic_numbers: Atomic numbers supported by the model.

    Returns:
        A 0-D tensor for shared cutoffs, or a ``(max(Z) + 1,)`` tensor (indexed by
        atomic number) for per-species cutoffs.
    """
    offset = 0.1 if bound == "upper" else -0.1
    if type(value) in [int, float]:
        return torch.tensor(float(value))
    elif isinstance(value, dict):
        resolved = {
            (ASE_ATOMIC_NUMBERS[k] if isinstance(k, str) else int(k)): float(v)
            for k, v in value.items()
        }
        missing = [z for z in atomic_numbers if z not in resolved]
        if missing:
            raise ValueError(
                f"Per-species `{bound}` magnetic cutoff is missing atomic numbers "
                f"present in the dataset: {missing}."
            )
        out = torch.ones(max(atomic_numbers) + 1)
        for z, cutoff in resolved.items():
            out[z] = cutoff

        return out
    elif value == "auto_global":
        key = "global_max" if bound == "upper" else "global_min"
        return torch.tensor(1.1 * float(stats[key]) + offset)
    elif value == "auto_per_species":
        key = "per_species_max" if bound == "upper" else "per_species_min"
        return 1.1 * stats[key] + offset
    else:
        raise ValueError(
            "Magnetic cutoffs must be a float, dict, 'auto_global', or "
            f"'auto_per_species'; got {value!r}."
        )


def resolve_magmom_cut_with_base(
    name: str,
    value,
    checkpoint_value: torch.Tensor,
    stats: dict | None,
    atomic_numbers_base: list[int],
    atomic_numbers_override: list[int],
    bound: str,
) -> torch.Tensor:
    """Resolve one magnetic cutoff for fine-tuning.

    A ``None`` ``value`` reuses the checkpoint cutoff. Otherwise it is resolved from the
    finetuning dataset with the shared vocabulary (:func:`resolve_magmom_cut`), cast to
    the checkpoint dtype/device, required to match the checkpoint shape, and (for a
    per-species cutoff) merged so only the dataset's atomic numbers are updated.

    Args:
        name: Config key (e.g. ``"m_cut"``); used in error and warning messages.
        value: A vocabulary entry accepted by :func:`resolve_magmom_cut`, or ``None``.
        checkpoint_value: The pretrained cutoff tensor.
        stats: Dataset statistics; may be ``None`` when ``value`` is ``None``.
        atomic_numbers_base: All atomic numbers supported by the model.
        atomic_numbers_override: Atomic numbers present in the fine-tuning dataset (the
            rows recomputed for a per-species cutoff).
        bound: ``"upper"`` or ``"lower"``.

    Returns:
        The resolved cutoff tensor.
    """
    if value is None:
        return checkpoint_value

    resolved = resolve_magmom_cut(value, bound, stats, atomic_numbers_base).to(
        dtype=checkpoint_value.dtype, device=checkpoint_value.device
    )
    if resolved.shape != checkpoint_value.shape:
        raise ValueError(
            f"`model.{name}` must preserve the pretrained cutoff shape "
            f"{checkpoint_value.shape}; got {resolved.shape}."
        )
    resolved = merge_per_species_with_base(
        resolved, checkpoint_value, atomic_numbers_override
    )
    if not torch.equal(resolved, checkpoint_value):
        warnings.warn(
            f"Inconsistent `{name}`. Value in the pretrained model is "
            f"{checkpoint_value}, whereas the finetuning value is {resolved}. Changing "
            "the magnetic basis normalization range the pretrained weights were tuned "
            "for may lead to unstable finetuning."
        )

    return resolved


# --------------------------------------------------------------------------------------
# private helpers
# --------------------------------------------------------------------------------------


def _resolve_data_from_scratch(config: dict) -> dict:
    """Derive ``atomic_number`` from the training set when the config omits it.

    The supported species are inferred from the trainset so they need not be listed in
    the config; the result is sorted, which the LAMMPS interface relies on.
    """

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


def _resolve_data_with_base(config: dict, base: dict) -> dict:
    """Pull data settings that must match the pretrained model from the checkpoint.

    Architecture-dependent data settings default to the checkpoint. In particular:
    - r_cut: a ``null`` config value reuses the checkpoint value; a number overrides it.
    - atomic_number: taken from the checkpoint; must not be set in the config. The
      finetuning dataset's atomic numbers must be a subset of the pretrained model's.
    """
    # r_cut: a null config value inherits the checkpoint; an explicit value overrides it.
    k = "r_cut"
    ckpt_val = base["data"][k]
    value = config["data"].get(k)
    if value is None:
        value = ckpt_val
    elif value != ckpt_val:
        warnings.warn(
            f"Inconsistent `{k}`. Value in the pretrained model is {ckpt_val}, "
            f"whereas value from the config is {value}. Changing `r_cut` changes the "
            f"number of neighbors per atom, and thus the feature distribution the "
            f"pretrained weights were tuned for, which may lead to unstable finetuning."
        )
    config["data"][k] = value
    print(f"Updated data configs - `{k}`: {value}")

    # atomic_number: must come from the checkpoint, not the config.
    k = "atomic_number"
    ckpt_val = base["data"][k]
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

    return config


def _apply_resolved_model_values(config: dict, values: dict) -> dict:
    """Write resolved values into the ``model`` config and log each one.

    Args:
        config: The full config; its ``model`` section is updated in place.
        values: Resolved ``{name: value}`` pairs, in the order they should be logged.

    Returns:
        The updated config.
    """
    config["model"].update(values)
    for name, value in values.items():
        print(f"Updated model configs - `{name}`: {value}")

    return config


def _resolve_atomic_energy_shift(
    value,
    dataset: DatasetIP,
    atomic_numbers: list[int],
    one_body_m_cut: torch.Tensor | None,
    basis_degree: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Resolve a non-null atomic-energy shift from a dataset or file.

    Args:
        value: ``"auto"`` or a path to an atomic-energy JSON file.
        dataset: Dataset used for automatic fitting.
        atomic_numbers: Atomic numbers supported by the model.
        one_body_m_cut: Magnetic magnitude cutoff, or ``None`` for a non-magnetic
            model.
        basis_degree: Degree of the magnetic one-body Chebyshev expansion.

    Returns:
        A ``(shift, fitted_energies)`` pair. ``fitted_energies`` holds the per-config
        energies from the ``"auto"`` fit, and is ``None`` for a file-based shift.
    """
    magnetic_shift = one_body_m_cut is not None

    if not isinstance(value, str):
        raise ValueError(
            "`atomic_energy_shift` should be 'auto' or a path to a file providing "
            "atomic energies."
        )
    elif value == "auto":
        # Fit one-body energies from the dataset; magnetic models additionally expand
        # the shift over the magnetic-moment basis.
        if magnetic_shift:
            return dataset.get_linear_fit_atomic_energy_magnetic(
                basis_degree, one_body_m_cut
            )
        else:
            return dataset.get_linear_fit_atomic_energy()
    else:
        # Per-element constants read from a file; no fitted energies are produced.
        shift = _build_atomic_energy_shift_from_file(
            value, atomic_numbers, magnetic_shift, basis_degree
        )

        return shift, None


def _build_atomic_energy_shift_from_file(
    path: str,
    atomic_numbers: list[int],
    magnetic_shift: bool,
    basis_degree: int,
) -> torch.Tensor:
    """Build a per-element atomic-energy shift from a file of constants.

    Args:
        path: Path to a JSON file with ``atomic_number`` and ``energy`` columns.
        atomic_numbers: Atomic numbers supported by the model.
        magnetic_shift: Whether the model expands the shift over a magnetic basis.
        basis_degree: Degree of the magnetic basis (must be 0 for a file shift, since a
            file supplies only one constant per element).

    Returns:
        A ``(max(Z) + 1,)`` tensor, or ``(max(Z) + 1, basis_degree + 1)`` for a
        magnetic model, with the file constant placed in the degree-0 slot.
    """
    df = _read_atomic_energy_file(path)

    file_atomic_numbers = [int(z) for z in df["atomic_number"]]
    unsupported = set(file_atomic_numbers).difference(atomic_numbers)
    if unsupported:
        raise ValueError(
            "Atomic-energy shift file contains species not supported by the "
            f"model: {sorted(unsupported)}."
        )
    if magnetic_shift and basis_degree != 0:
        raise ValueError(
            "A file-based `atomic_energy_shift` provides only one constant per "
            "element and therefore requires `atomic_energy_shift_basis_degree: 0`."
        )

    if magnetic_shift:
        shift = torch.zeros(max(atomic_numbers) + 1, basis_degree + 1)
    else:
        shift = torch.zeros(max(atomic_numbers) + 1)
    for _, row in df.iterrows():
        z = int(row["atomic_number"])
        if magnetic_shift:
            shift[z, 0] = row["energy"]
        else:
            shift[z] = row["energy"]

    return shift


def _get_atomic_energy_shift_rows(
    value,
    dataset: DatasetIP,
) -> list[int]:
    """Return the species rows that a shift override replaces."""
    if not isinstance(value, str):
        raise ValueError(f"Cannot determine atomic-energy shift rows for {value!r}.")
    elif value == "auto":
        return list(dataset.get_atomic_number())
    else:
        df = _read_atomic_energy_file(value)

        return [int(z) for z in df["atomic_number"]]


def _read_atomic_energy_file(path: str) -> pd.DataFrame:
    """Read a JSON file of per-element atomic energies after validating its path."""
    if not Path(path).is_file():
        raise ValueError(f"File providing atomic energy does not exist: {path}")

    return pd.read_json(path)


def _resolve_atomic_energy_scale(
    value,
    dataset: DatasetIP,
    target_names: list[str],
    fitted_energies: torch.Tensor | None,
) -> torch.Tensor | float:
    """Resolve a non-null atomic-energy scale (an explicit number or ``"auto"``)."""
    if type(value) in [int, float]:
        return float(value)
    elif value != "auto":
        raise ValueError(
            "`atomic_energy_scale` should be a number, `null`, or `'auto'`; "
            f"got {value!r}"
        )
    # "auto": use the RMS force when forces are trained; otherwise fall back to the std
    # of the one-body-shift residuals, which needs fitted energies from a fitted shift.
    elif "forces" in target_names:
        return dataset.get_root_mean_square_force()
    elif fitted_energies is None:
        raise ValueError(
            "`atomic_energy_scale: auto` without forces requires "
            "`atomic_energy_shift: auto` so that fitted energies are "
            "available to compute residuals."
        )
    else:
        return dataset.get_std_residual_atomic_energy(fitted_energies)
