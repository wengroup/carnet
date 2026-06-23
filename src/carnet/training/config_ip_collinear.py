"""Configuration resolution for collinear magnetic interatomic potentials."""

import torch

from carnet.data.dataset import DatasetIP

from .config import (
    check_magnetic_forces,
    check_model_config_keys,
    process_config_common,
    resolve_magmom_cut,
    resolve_magmom_cut_with_base,
    resolve_model_from_scratch_common,
    resolve_model_with_base_common,
)

# Signed lower/upper bounds and the dataset ``bound`` each maps to.
_CUTOFF_BOUNDS = {"m_min": "lower", "m_max": "upper"}


def process_config(config: dict, base_config: dict | None = None) -> dict:
    """Resolve the shared config fields, pin ``collinear=True``, and check targets.

    ``collinear`` is set internally (not taken from the YAML) so the dataset reads
    scalar magnetic moments, and the magnetic-force loss is validated against the
    targets.

    Args:
        config: The full config dict (mutated in place and returned).
        base_config: The base config to update, for example the config of a pretrained
            model. If ``None``, no base config is used.

    Returns:
        The updated config.
    """
    config = process_config_common(config, base_config)
    config["data"]["collinear"] = True
    print("Updated data configs - `collinear`: True")
    check_magnetic_forces(config)

    return config


def resolve_model_config(
    config: dict, dataset: DatasetIP, base_config: dict | None = None
) -> dict:
    """Finalize the ``model`` config for a collinear magnetic potential.

    Resolves the signed lower/upper moment bounds ``m_min``/``m_max``, then delegates
    the remaining shared fields to the common resolver. Handles both training from
    scratch (``base_config=None``) and fine-tuning against a checkpoint.

    Args:
        config: The full config dict; its ``model`` section is finalized in place.
        dataset: The training dataset, used to derive dataset-dependent model values.
        base_config: The base config to update, for example the config of a pretrained
            model. If ``None``, no base config is used.

    Returns:
        The updated config dict.
    """
    if base_config is None:
        atomic_numbers = config["data"]["atomic_number"]
        m_bounds = {name: config["model"][name] for name in _CUTOFF_BOUNDS}
        m_bounds = _resolve_m_bounds(m_bounds, dataset, atomic_numbers)

        return resolve_model_from_scratch_common(
            config,
            dataset,
            resolved_values=m_bounds,
            one_body_m_cut=_get_one_body_m_cut(m_bounds),
        )
    else:
        allowed_model_keys = [
            "atomic_energy_shift",
            "atomic_energy_scale",
            "num_average_neigh",
            "m_min",
            "m_max",
        ]
        check_model_config_keys(config["model"], allowed_model_keys)

        # Pop the magnetic bounds before resolving the remaining common keys.
        model_config = config["model"]
        base_model_config = base_config["model"]
        base_atomic_numbers = config["data"]["atomic_number"]
        m_bounds = {name: model_config.pop(name, None) for name in _CUTOFF_BOUNDS}
        final_m_bounds = _resolve_m_bounds_with_base(
            m_bounds, base_model_config, dataset, base_atomic_numbers
        )

        return resolve_model_with_base_common(
            config,
            dataset,
            base_config,
            resolved_values=final_m_bounds,
            one_body_m_cut=_get_one_body_m_cut(final_m_bounds),
        )


def _resolve_m_bounds(
    m_bounds: dict, dataset: DatasetIP, atomic_numbers: list[int]
) -> dict[str, torch.Tensor]:
    """Resolve the signed moment bounds ``m_min``/``m_max`` from the config and dataset.

    Args:
        m_bounds: The config ``{m_min, m_max}`` values, each a vocabulary entry of
            :func:`resolve_magmom_cut`.
        dataset: The training dataset, used to compute moment statistics for the
            ``auto_*`` modes.
        atomic_numbers: Atomic numbers supported by the model.

    Returns:
        The resolved ``{m_min, m_max}`` cutoff tensors.
    """
    stats = dataset.get_magmom_value_range(atomic_numbers, collinear=True)
    resolved_m_bounds = {
        name: resolve_magmom_cut(m_bounds[name], bound, stats, atomic_numbers)
        for name, bound in _CUTOFF_BOUNDS.items()
    }
    _validate_m_bounds_shape(resolved_m_bounds)

    return resolved_m_bounds


def _resolve_m_bounds_with_base(
    m_bounds: dict,
    base_model_config: dict,
    dataset: DatasetIP,
    base_atomic_numbers: list[int],
) -> dict[str, torch.Tensor]:
    """Resolve the signed moment bounds ``m_min``/``m_max`` for fine-tuning.

    For each bound, a ``null`` value in the config reuses the pretrained (checkpoint)
    bound, while any other value (float, dict, or ``auto_*``) is recomputed from the
    finetuning dataset. Dataset statistics are computed only when at least one bound is
    overridden.

    Args:
        m_bounds: The config ``{m_min, m_max}`` values (already popped from ``model``);
            each is a vocabulary entry of :func:`resolve_magmom_cut`, or ``None`` to
            reuse the checkpoint.
        base_model_config: The pretrained model's ``model`` config section.
        dataset: The finetuning training dataset.
        base_atomic_numbers: All atomic numbers supported by the pretrained model.

    Returns:
        The resolved ``{m_min, m_max}`` cutoff tensors.
    """
    for name in _CUTOFF_BOUNDS:
        if name not in base_model_config:
            raise ValueError(f"This pretrained model does not support `model.{name}`.")

    stats = (
        dataset.get_magmom_value_range(base_atomic_numbers, collinear=True)
        if any(v is not None for v in m_bounds.values())
        else None
    )
    atomic_numbers = list(dataset.get_atomic_number())
    final_m_bounds = {
        name: resolve_magmom_cut_with_base(
            name,
            m_bounds[name],
            base_model_config[name],
            stats,
            base_atomic_numbers,
            atomic_numbers,
            bound,
        )
        for name, bound in _CUTOFF_BOUNDS.items()
    }
    _validate_m_bounds_shape(final_m_bounds)

    return final_m_bounds


def _validate_m_bounds_shape(m_bounds: dict[str, torch.Tensor]) -> None:
    """Require lower and upper bounds to share a shape.

    Args:
        m_bounds: The resolved ``{m_min, m_max}`` cutoff tensors.

    Raises:
        ValueError: If ``m_min`` and ``m_max`` have different shapes (one shared and one
            per-species).
    """
    if m_bounds["m_min"].shape != m_bounds["m_max"].shape:
        raise ValueError(
            "`m_min` and `m_max` must both be shared or both per-species; got "
            f"{m_bounds['m_min'].shape} and {m_bounds['m_max'].shape}."
        )


def _get_one_body_m_cut(m_bounds: dict[str, torch.Tensor]) -> torch.Tensor:
    """Return the magnitude cutoff used by the one-body energy fit.

    The one-body magnetic energy expands over moment magnitude, so it needs a single
    magnitude cutoff: the larger absolute value of the signed lower/upper bounds.

    Args:
        m_bounds: The resolved ``{m_min, m_max}`` cutoff tensors.

    Returns:
        The elementwise maximum of ``|m_min|`` and ``|m_max|``.
    """
    return torch.maximum(m_bounds["m_min"].abs(), m_bounds["m_max"].abs())
