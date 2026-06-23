"""Configuration resolution for vector-magnetic interatomic potentials."""

import torch

from carnet import warnings
from carnet.data.dataset import DatasetIP

from .config import (
    check_magnetic_forces,
    merge_per_species_with_base,
    process_config_common,
    resolve_magmom_cut,
    resolve_magmom_cut_with_base,
    resolve_model_from_scratch_common,
    resolve_model_with_base_common,
)


def process_config(config: dict, base: dict | None = None) -> dict:
    """Resolve the shared config fields, pin ``collinear=False``, and check targets.

    ``collinear`` is set internally (not taken from the YAML) so the dataset reads 3-D
    magnetic moments, and the magnetic-force loss is validated against the targets.
    """
    config = process_config_common(config, base)
    config["data"]["collinear"] = False
    print("Updated data configs - `collinear`: False")
    check_magnetic_forces(config)

    return config


def resolve_model_config(
    config: dict, dataset: DatasetIP, base: dict | None = None
) -> dict:
    """Finalize the ``model`` config for a vector-magnetic potential.

    Resolves the magnetic-moment cutoff ``m_cut`` and the moment normalization
    ``magmom_scale`` (when ``magmom_polyadics_mode`` requests a dataset-derived scale),
    then delegates the remaining shared fields to the common resolver. Handles both
    training from scratch (``base=None``) and fine-tuning against a checkpoint; when
    fine-tuning, each magnetic field defaults to the checkpoint value and is recomputed
    from the dataset only on request.
    """
    atomic_numbers = config["data"]["atomic_number"]
    if base is None:
        m_cut = _resolve_m_cut(config["model"]["m_cut"], dataset, atomic_numbers)
        resolved_model_values = {"m_cut": m_cut}
        mode = config["model"].get("magmom_polyadics_mode")
        magmom_scale = _resolve_magmom_scale(mode, dataset, atomic_numbers)
        if magmom_scale is not None:
            resolved_model_values["magmom_scale"] = magmom_scale

        return resolve_model_from_scratch_common(
            config,
            dataset,
            resolved_model_values=resolved_model_values,
            one_body_m_cut=m_cut,
        )
    else:
        m_cut = _resolve_m_cut_with_base(
            config["model"], dataset, atomic_numbers, base["model"]
        )
        resolved_model_values = {"m_cut": m_cut}
        magmom_scale = _resolve_magmom_scale_with_base(
            config["model"], dataset, atomic_numbers, base["model"]
        )
        if magmom_scale is not None:
            resolved_model_values["magmom_scale"] = magmom_scale

        return resolve_model_with_base_common(
            config,
            dataset,
            base,
            resolved_model_values=resolved_model_values,
            one_body_m_cut=m_cut,
        )


def _resolve_m_cut(
    value, dataset: DatasetIP, atomic_numbers: list[int]
) -> torch.Tensor:
    """Resolve the vector-magnetic moment cutoff ``m_cut`` from the config and dataset."""
    stats = dataset.get_magmom_value_range(atomic_numbers, collinear=False)

    return resolve_magmom_cut(value, "upper", stats, atomic_numbers)


def _resolve_m_cut_with_base(
    model_config: dict,
    dataset: DatasetIP,
    atomic_numbers_base: list[int],
    checkpoint_model: dict,
) -> torch.Tensor:
    """Resolve the magnetic-moment cutoff ``m_cut`` for fine-tuning.

    A ``null`` value in the config reuses the pretrained (checkpoint) cutoff, while any
    other value (float, dict, or ``auto_*``) is recomputed from the finetuning dataset.
    Dataset statistics are computed only when the cutoff is overridden.
    """
    if "m_cut" not in checkpoint_model:
        raise ValueError("This pretrained model does not support `model.m_cut`.")

    value = model_config.pop("m_cut", None)
    stats = (
        None
        if value is None
        else dataset.get_magmom_value_range(atomic_numbers_base, collinear=False)
    )
    atomic_numbers_override = list(dataset.get_atomic_number())

    return resolve_magmom_cut_with_base(
        "m_cut",
        value,
        checkpoint_model["m_cut"],
        stats,
        atomic_numbers_base,
        atomic_numbers_override,
        "upper",
    )


def _resolve_magmom_scale(
    mode, dataset: DatasetIP, atomic_numbers: list[int]
) -> torch.Tensor | None:
    """Resolve the magnetic-moment normalization scale from the mode and dataset.

    Returns the dataset RMS moment for ``magmom_polyadics_mode == "by_dataset"`` (a
    scalar) or the per-species RMS for ``"by_species"`` (a per-species tensor), and
    ``None`` for any other mode (the polyadics use a fixed scale, so there is nothing to
    resolve).
    """
    if mode == "by_dataset":
        return dataset.get_magmom_rms()
    elif mode == "by_species":
        return dataset.get_magmom_rms_per_species(atomic_numbers)
    else:
        return None


def _resolve_magmom_scale_with_base(
    model_config: dict,
    dataset: DatasetIP,
    atomic_numbers_base: list[int],
    checkpoint_model: dict,
) -> torch.Tensor | None:
    """Resolve ``magmom_scale`` for fine-tuning.

    A ``null`` value in the config reuses the pretrained scale, returning ``None`` so the
    caller leaves the checkpoint value untouched. ``"auto"`` recomputes the scale from
    the finetuning dataset using the checkpoint's ``magmom_polyadics_mode``, warning if
    it differs from the pretrained scale.
    """
    value = model_config.pop("magmom_scale", None)
    if value is None:
        return None
    if value != "auto":
        raise ValueError("`magmom_scale` should be either `null` or `'auto'`.")

    mode = checkpoint_model.get("magmom_polyadics_mode")
    scale = _resolve_magmom_scale(mode, dataset, atomic_numbers_base)
    if scale is None:
        raise ValueError(
            "`magmom_scale: auto` requires a pretrained model whose "
            "`magmom_polyadics_mode` derives the scale from the dataset "
            "('by_dataset' or 'by_species')."
        )

    checkpoint_value = checkpoint_model["magmom_scale"]
    scale = scale.to(dtype=checkpoint_value.dtype, device=checkpoint_value.device)
    if scale.shape != checkpoint_value.shape:
        raise ValueError(
            "`magmom_scale` must preserve the pretrained shape "
            f"{checkpoint_value.shape}; got {scale.shape}."
        )
    atomic_numbers_override = list(dataset.get_atomic_number())
    scale = merge_per_species_with_base(
        scale, checkpoint_value, atomic_numbers_override
    )
    if not torch.equal(scale, checkpoint_value):
        warnings.warn(
            "Inconsistent `magmom_scale`. Value in the pretrained model is "
            f"{checkpoint_value}, whereas the finetuning value is {scale}. Changing the "
            "magnetic-moment normalization the pretrained weights were tuned for may "
            "lead to unstable finetuning."
        )

    return scale
