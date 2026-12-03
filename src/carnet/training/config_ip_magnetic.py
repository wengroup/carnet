"""Configuration resolution for vector-magnetic interatomic potentials."""

import torch

from carnet import warnings
from carnet.data.dataset import DatasetIP

from .config import (
    check_magnetic_forces,
    check_model_config_keys,
    consistency_warning,
    merge_per_species_with_base,
    process_config_common,
    resolve_magmom_cut,
    resolve_magmom_cut_with_base,
    resolve_model_from_scratch_common,
    resolve_model_with_base_common,
)


def process_config(config: dict, base_config: dict | None = None) -> dict:
    """Resolve the shared config fields, pin ``collinear=False``, and check targets.

    ``collinear`` is set internally (not taken from the YAML) so the dataset reads 3-D
    magnetic moments, and the magnetic-force loss is validated against the targets.

    Args:
        config: Input configuration from which to resolve the data settings.
        base_config: The base config to update, for example the config of a pretrained
            model. If ``None``, no base config is used.

    Returns:
        The updated config.
    """
    config = process_config_common(config, base_config)
    config["data"].setdefault("reciprocal", False)
    config["data"]["collinear"] = False
    print("Updated data configs - `collinear`: False")
    check_magnetic_forces(config)

    return config


def resolve_model_config(
    config: dict, dataset: DatasetIP, base_config: dict | None = None
) -> dict:
    """Finalize the ``model`` config for a vector-magnetic potential.

    Resolves the magnetic-moment cutoff ``m_cut`` and the moment normalization
    ``magmom_scale`` (when ``magmom_polyadics_mode`` requests a dataset-derived scale),
    then delegates the remaining shared fields to the common resolver. Handles both
    training from scratch (``base_config=None``) and fine-tuning against a checkpoint;
    when fine-tuning, each magnetic field defaults to the checkpoint value and is
    recomputed from the dataset only on request.

    Args:
        config: Input configuration with the requested model options.
        dataset: The training dataset, used to derive dataset-dependent model values.
        base_config: The base config to update, for example the config of a pretrained
            model. If ``None``, no base config is used.

    Returns:
        The updated config dict.
    """
    config = config | {"model": config["model"].copy()}
    if base_config is None:
        atomic_numbers = config["data"]["atomic_number"]
        m_cut = _resolve_m_cut(config["model"]["m_cut"], dataset, atomic_numbers)
        resolved_values = {"m_cut": m_cut}
        mode = config["model"].get("magmom_polyadics_mode")
        magmom_scale = _resolve_magmom_scale_from_scratch(
            config["model"].pop("magmom_scale", None), mode, dataset, atomic_numbers
        )
        if magmom_scale is not None:
            resolved_values["magmom_scale"] = magmom_scale

        return resolve_model_from_scratch_common(
            config,
            dataset,
            resolved_values=resolved_values,
            one_body_m_cut=m_cut,
        )
    else:
        allowed_model_keys = [
            "atomic_energy_shift",
            "atomic_energy_scale",
            "num_average_neigh",
            "m_cut",
            "magmom_scale",
            "num_prediction_heads",
        ]
        check_model_config_keys(config["model"], allowed_model_keys)

        # Pop the magnetic keys before resolving the remaining common keys.
        model_config = config["model"]
        base_model_config = base_config["model"]
        base_atomic_numbers = config["data"]["atomic_number"]
        resolved_values = {}

        # m_cut: a null value reuses the base cutoff; otherwise resolve and merge the
        # cutoff using the finetuning dataset.
        m_cut = model_config.pop("m_cut", None)
        final_m_cut = _resolve_m_cut_with_base(
            m_cut, base_model_config, dataset, base_atomic_numbers
        )
        resolved_values["m_cut"] = final_m_cut

        # magmom_scale: a null value leaves the base scale unchanged; "auto" resolves
        # and merges a new scale from the finetuning dataset.
        magmom_scale = model_config.pop("magmom_scale", None)
        final_magmom_scale = _resolve_magmom_scale_with_base(
            magmom_scale, base_model_config, dataset, base_atomic_numbers
        )
        if final_magmom_scale is not None:
            resolved_values["magmom_scale"] = final_magmom_scale

        return resolve_model_with_base_common(
            config,
            dataset,
            base_config,
            resolved_values=resolved_values,
            one_body_m_cut=final_m_cut,
        )


def _resolve_m_cut(
    m_cut, dataset: DatasetIP, atomic_numbers: list[int]
) -> torch.Tensor:
    """Resolve the magnetic-moment magnitude cutoff ``m_cut`` from config and dataset.

    Args:
        m_cut: The ``m_cut`` config value (a vocabulary entry of
            :func:`resolve_magmom_cut`).
        dataset: The training dataset, used to compute moment statistics for the
            ``auto_*`` modes.
        atomic_numbers: Atomic numbers supported by the model.

    Returns:
        The resolved ``m_cut`` cutoff tensor.
    """
    stats = dataset.get_magmom_value_range(atomic_numbers)

    return resolve_magmom_cut(m_cut, "upper", stats, atomic_numbers)


def _resolve_m_cut_with_base(
    m_cut,
    base_model_config: dict,
    dataset: DatasetIP,
    base_atomic_numbers: list[int],
) -> torch.Tensor:
    """Resolve the magnetic-moment cutoff ``m_cut`` for fine-tuning.

    A ``null`` cutoff in the config reuses the pretrained (checkpoint) cutoff, while any
    other value (float, dict, or ``auto_*``) is recomputed from the finetuning dataset.
    Dataset statistics are computed only when the cutoff is overridden.

    Args:
        m_cut: The ``m_cut`` config value (a vocabulary entry of
            :func:`resolve_magmom_cut`, or ``None`` to reuse the checkpoint).
        base_model_config: The pretrained model's ``model`` config section.
        dataset: The finetuning training dataset.
        base_atomic_numbers: All atomic numbers supported by the pretrained model.

    Returns:
        The resolved ``m_cut`` cutoff tensor.
    """
    if "m_cut" not in base_model_config:
        raise ValueError("This pretrained model does not support `model.m_cut`.")

    stats = (
        None if m_cut is None else dataset.get_magmom_value_range(base_atomic_numbers)
    )
    atomic_numbers = list(dataset.get_atomic_number())

    return resolve_magmom_cut_with_base(
        "m_cut",
        m_cut,
        base_model_config["m_cut"],
        stats,
        base_atomic_numbers,
        atomic_numbers,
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

    Args:
        mode: The ``magmom_polyadics_mode`` config value (``"by_dataset"``,
            ``"by_species"``, or any other mode, which yields ``None``).
        dataset: The training dataset, used to compute the RMS moment.
        atomic_numbers: Atomic numbers supported by the model (for the per-species RMS).

    Returns:
        The scale tensor, or ``None`` when the mode uses a fixed scale.
    """
    if mode == "by_dataset":
        return dataset.get_magmom_rms()
    elif mode == "by_species":
        return dataset.get_magmom_rms_per_species(atomic_numbers)
    else:
        return None


def _check_magmom_scale_number(magmom_scale) -> None:
    """Require a fixed ``magmom_scale`` to be a positive number.

    Raises:
        ValueError: If ``magmom_scale`` is not a positive int or float (bool excluded).
    """
    if (
        isinstance(magmom_scale, bool)
        or not isinstance(magmom_scale, (int, float))
        or not magmom_scale > 0
    ):
        raise ValueError(
            "`magmom_scale` must be null, 'auto', or a positive number; got "
            f"{magmom_scale!r}."
        )


def _resolve_magmom_scale_from_scratch(
    magmom_scale, mode, dataset: DatasetIP, atomic_numbers: list[int]
) -> torch.Tensor | None:
    """Resolve ``magmom_scale`` when training from scratch.

    ``null`` (or omitted) and ``"auto"`` derive the scale from the dataset according to
    ``mode`` (see :func:`_resolve_magmom_scale`). A positive number is used as given, as
    a single shared scale, and no dataset statistics are computed; this is required when
    the moments carry no scale information (for example all-zero moments, whose RMS is
    zero).

    Args:
        magmom_scale: The ``magmom_scale`` config value: ``None``, ``"auto"``, or a
            positive number.
        mode: The moment normalization mode (``"by_dataset"``, ``"by_species"``, or any
            other value, which yields ``None`` for the dataset-derived scale).
        dataset: The training dataset, used only for the dataset-derived scale.
        atomic_numbers: Atomic numbers supported by the model.

    Returns:
        The scale tensor, or ``None`` when the mode uses a fixed scale and no value was
        given.

    Raises:
        ValueError: If ``magmom_scale`` is not ``None``, ``"auto"``, or a positive
            number, or is a number while ``mode`` is ``"by_species"``.
    """
    if magmom_scale is None or magmom_scale == "auto":
        return _resolve_magmom_scale(mode, dataset, atomic_numbers)
    _check_magmom_scale_number(magmom_scale)
    if mode == "by_species":
        raise ValueError(
            "A numeric `magmom_scale` is a single shared scale and cannot be used with "
            "the per-species mode 'by_species'; use 'auto' or `by_dataset`."
        )

    return torch.tensor(float(magmom_scale))


def _fixed_magmom_scale_with_base(
    magmom_scale, base_model_config: dict
) -> torch.Tensor:
    """Use a numeric ``magmom_scale`` for fine-tuning, in place of the checkpoint value.

    The number is a single shared scale, so it can replace only a shared (0-D)
    pretrained scale.

    Args:
        magmom_scale: A positive number.
        base_model_config: The pretrained model's ``model`` config section.

    Returns:
        The scale tensor, with the pretrained dtype and device.

    Raises:
        ValueError: If ``magmom_scale`` is not a positive number, or the pretrained
            scale is per-species.
    """
    _check_magmom_scale_number(magmom_scale)
    base_magmom_scale = base_model_config["magmom_scale"]
    if base_magmom_scale.ndim:
        raise ValueError(
            "A numeric `magmom_scale` is a single shared scale and cannot replace the "
            f"pretrained per-species scale of shape {tuple(base_magmom_scale.shape)}; "
            "use 'auto' or null."
        )
    final_magmom_scale = torch.tensor(
        float(magmom_scale),
        dtype=base_magmom_scale.dtype,
        device=base_magmom_scale.device,
    )
    should_warn, message = consistency_warning(
        "magmom_scale", base_magmom_scale, final_magmom_scale
    )
    if should_warn:
        warnings.warn(message)

    return final_magmom_scale


def _resolve_magmom_scale_with_base(
    magmom_scale,
    base_model_config: dict,
    dataset: DatasetIP,
    base_atomic_numbers: list[int],
) -> torch.Tensor | None:
    """Resolve ``magmom_scale`` for fine-tuning.

    A ``null`` scale in the config reuses the pretrained scale, returning ``None`` so the
    caller leaves the checkpoint value untouched. ``"auto"`` recomputes the scale from
    the finetuning dataset using the checkpoint's ``magmom_polyadics_mode``, warning if
    it differs from the pretrained scale. A positive number sets a single shared scale
    without reading the dataset.

    Args:
        magmom_scale: The ``magmom_scale`` config value (``None`` to reuse the
            checkpoint, ``"auto"`` to recompute, or a positive number).
        base_model_config: The pretrained model's ``model`` config section.
        dataset: The finetuning training dataset, used to recompute the scale.
        base_atomic_numbers: All atomic numbers supported by the pretrained model.

    Returns:
        The resolved scale tensor, or ``None`` to leave the checkpoint scale untouched.

    Raises:
        ValueError: If ``magmom_scale`` is not ``None``, ``"auto"``, or a positive
            number, the checkpoint mode does not derive a scale from the dataset, or the
            new scale's shape does not match the pretrained scale.
    """
    if magmom_scale is None:
        return None
    if magmom_scale != "auto":
        return _fixed_magmom_scale_with_base(magmom_scale, base_model_config)

    base_mode = base_model_config.get("magmom_polyadics_mode")
    final_magmom_scale = _resolve_magmom_scale(base_mode, dataset, base_atomic_numbers)
    if final_magmom_scale is None:
        raise ValueError(
            "`magmom_scale: auto` requires a pretrained model whose "
            "`magmom_polyadics_mode` derives the scale from the dataset "
            "('by_dataset' or 'by_species')."
        )

    base_magmom_scale = base_model_config["magmom_scale"]
    final_magmom_scale = final_magmom_scale.to(
        dtype=base_magmom_scale.dtype, device=base_magmom_scale.device
    )
    if final_magmom_scale.shape != base_magmom_scale.shape:
        raise ValueError(
            "`magmom_scale` must preserve the pretrained shape "
            f"{base_magmom_scale.shape}; got {final_magmom_scale.shape}."
        )
    atomic_numbers = list(dataset.get_atomic_number())
    final_magmom_scale = merge_per_species_with_base(
        final_magmom_scale, base_magmom_scale, atomic_numbers
    )
    should_warn, message = consistency_warning(
        "magmom_scale", base_magmom_scale, final_magmom_scale
    )
    if should_warn:
        warnings.warn(message)

    return final_magmom_scale
