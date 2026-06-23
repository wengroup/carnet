"""Configuration resolution for collinear magnetic interatomic potentials."""

import torch

from carnet.data.dataset import DatasetIP

from .config import (
    check_magnetic_forces,
    process_config_common,
    resolve_magmom_cut,
    resolve_magmom_cut_with_base,
    resolve_model_from_scratch_common,
    resolve_model_with_base_common,
)

# Signed lower/upper bounds and the dataset ``bound`` each maps to.
_CUTOFF_BOUNDS = {"m_min": "lower", "m_max": "upper"}


def process_config(config: dict, base: dict | None = None) -> dict:
    """Resolve the shared config fields, pin ``collinear=True``, and check targets.

    ``collinear`` is set internally (not taken from the YAML) so the dataset reads
    scalar magnetic moments, and the magnetic-force loss is validated against the
    targets.
    """
    config = process_config_common(config, base)
    config["data"]["collinear"] = True
    print("Updated data configs - `collinear`: True")
    check_magnetic_forces(config)

    return config


def resolve_model_config(
    config: dict, dataset: DatasetIP, base: dict | None = None
) -> dict:
    """Finalize the ``model`` config for a collinear magnetic potential.

    Resolves the signed lower/upper moment bounds ``m_min``/``m_max``, then delegates
    the remaining shared fields to the common resolver. Handles both training from
    scratch (``base=None``) and fine-tuning against a checkpoint.
    """
    atomic_numbers = config["data"]["atomic_number"]
    if base is None:
        m_bounds = _resolve_m_bounds(config["model"], dataset, atomic_numbers)

        return resolve_model_from_scratch_common(
            config,
            dataset,
            resolved_model_values=m_bounds,
            one_body_m_cut=_get_one_body_m_cut(m_bounds),
        )
    else:
        m_bounds = _resolve_m_bounds_with_base(
            config["model"], dataset, atomic_numbers, base["model"]
        )

        return resolve_model_with_base_common(
            config,
            dataset,
            base,
            resolved_model_values=m_bounds,
            one_body_m_cut=_get_one_body_m_cut(m_bounds),
        )


def _resolve_m_bounds(
    model_config: dict, dataset: DatasetIP, atomic_numbers: list[int]
) -> dict[str, torch.Tensor]:
    """Resolve the signed moment bounds ``m_min``/``m_max`` from the config and dataset."""
    stats = dataset.get_magmom_value_range(atomic_numbers, collinear=True)
    m_bounds = {
        name: resolve_magmom_cut(model_config[name], bound, stats, atomic_numbers)
        for name, bound in _CUTOFF_BOUNDS.items()
    }
    _validate_m_bounds_shape(m_bounds)

    return m_bounds


def _resolve_m_bounds_with_base(
    model_config: dict,
    dataset: DatasetIP,
    atomic_numbers_base: list[int],
    checkpoint_model: dict,
) -> dict[str, torch.Tensor]:
    """Resolve the signed moment bounds ``m_min``/``m_max`` for fine-tuning.

    For each bound, a ``null`` value in the config reuses the pretrained (checkpoint)
    bound, while any other value (float, dict, or ``auto_*``) is recomputed from the
    finetuning dataset. Dataset statistics are computed only when at least one bound is
    overridden.
    """
    for name in _CUTOFF_BOUNDS:
        if name not in checkpoint_model:
            raise ValueError(f"This pretrained model does not support `model.{name}`.")

    values = {name: model_config.pop(name, None) for name in _CUTOFF_BOUNDS}
    stats = (
        dataset.get_magmom_value_range(atomic_numbers_base, collinear=True)
        if any(v is not None for v in values.values())
        else None
    )
    atomic_numbers_override = list(dataset.get_atomic_number())
    m_bounds = {
        name: resolve_magmom_cut_with_base(
            name,
            values[name],
            checkpoint_model[name],
            stats,
            atomic_numbers_base,
            atomic_numbers_override,
            bound,
        )
        for name, bound in _CUTOFF_BOUNDS.items()
    }
    _validate_m_bounds_shape(m_bounds)

    return m_bounds


def _validate_m_bounds_shape(m_bounds: dict[str, torch.Tensor]) -> None:
    """Require lower and upper bounds to share a shape."""
    if m_bounds["m_min"].shape != m_bounds["m_max"].shape:
        raise ValueError(
            "`m_min` and `m_max` must both be shared or both per-species; got "
            f"{m_bounds['m_min'].shape} and {m_bounds['m_max'].shape}."
        )


def _get_one_body_m_cut(m_bounds: dict[str, torch.Tensor]) -> torch.Tensor:
    """Return the magnitude cutoff used by the one-body energy fit."""
    return torch.maximum(m_bounds["m_min"].abs(), m_bounds["m_max"].abs())
