"""Configuration resolution for collinear magnetic interatomic potentials."""

import torch

from carnet import warnings
from carnet.data.dataset import DatasetIP

from .config import (
    check_magnetic_forces,
    check_model_config_keys,
    consistency_warning,
    merge_per_species_with_base,
    process_config_common,
    resolve_model_from_scratch_common,
    resolve_model_with_base_common,
)

# The magnetic cutoff and moment scale are resolved exactly as for the vector model.
from .config_ip_magnetic import (
    _fixed_magmom_scale_with_base,
    _resolve_m_cut,
    _resolve_m_cut_with_base,
    _resolve_magmom_scale,
    _resolve_magmom_scale_from_scratch,
)


def process_config(config: dict, base_config: dict | None = None) -> dict:
    """Resolve the shared config fields, pin ``collinear=True``, and check targets.

    ``collinear`` is set internally (not taken from the YAML) so the dataset reads
    scalar magnetic moments, and the magnetic-force loss is validated against the
    targets.

    Args:
        config: Input configuration from which to resolve the data settings.
        base_config: The base config to update, for example the config of a pretrained
            model. If ``None``, no base config is used.

    Returns:
        The updated config.
    """
    config = process_config_common(config, base_config)
    config["data"].setdefault("reciprocal", False)
    config["data"]["collinear"] = True
    print("Updated data configs - `collinear`: True")
    check_magnetic_forces(config)

    return config


def resolve_model_config(
    config: dict, dataset: DatasetIP, base_config: dict | None = None
) -> dict:
    """Finalize the ``model`` config for a collinear magnetic potential.

    Resolves the moment magnitude cutoff ``m_cut`` and the carrier scale
    ``magmom_scale`` (from ``magmom_scale_mode``, or a number given in the config), then
    delegates the remaining shared fields to the common resolver. Handles both training
    from scratch (``base_config=None``) and fine-tuning against a checkpoint; when
    fine-tuning, each magnetic field defaults to the checkpoint value and is recomputed
    from the dataset only on request.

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
        # The mode is a resolver option, not a model argument; fine-tuning recovers
        # it from the shape of the resolved scale.
        mode = config["model"].pop("magmom_scale_mode", "by_dataset")
        magmom_scale = _resolve_magmom_scale_from_scratch(
            config["model"].pop("magmom_scale", None), mode, dataset, atomic_numbers
        )
        if magmom_scale is None:
            raise ValueError(
                "`magmom_scale_mode` must be 'by_dataset' or 'by_species'; got "
                f"{mode!r}."
            )

        return resolve_model_from_scratch_common(
            config,
            dataset,
            resolved_values={"m_cut": m_cut, "magmom_scale": magmom_scale},
            one_body_m_cut=m_cut,
            one_body_squared=True,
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
            one_body_squared=True,
        )


def _resolve_magmom_scale_with_base(
    magmom_scale,
    base_model_config: dict,
    dataset: DatasetIP,
    base_atomic_numbers: list[int],
) -> torch.Tensor | None:
    """Resolve the carrier scale ``magmom_scale`` for fine-tuning.

    A ``null`` scale reuses the pretrained scale, returning ``None`` so the caller
    leaves the checkpoint value untouched. ``"auto"`` recomputes it from the finetuning
    dataset with the pretrained mode, which the scale's shape encodes: a 0-D scale was
    resolved ``"by_dataset"`` and a per-species scale ``"by_species"``. A positive number
    sets a single shared scale without reading the dataset.

    Args:
        magmom_scale: The ``magmom_scale`` config value (``None``, ``"auto"``, or a
            positive number).
        base_model_config: The pretrained model's ``model`` config section.
        dataset: The finetuning training dataset.
        base_atomic_numbers: All atomic numbers supported by the pretrained model.

    Returns:
        The resolved scale tensor, or ``None`` to leave the checkpoint scale untouched.

    Raises:
        ValueError: If ``magmom_scale`` is not ``None``, ``"auto"``, or a positive
            number, or a number is given for a per-species pretrained scale.
    """
    if magmom_scale is None:
        return None
    if magmom_scale != "auto":
        return _fixed_magmom_scale_with_base(magmom_scale, base_model_config)

    base_magmom_scale = base_model_config["magmom_scale"]
    mode = "by_species" if base_magmom_scale.ndim else "by_dataset"
    final_magmom_scale = _resolve_magmom_scale(mode, dataset, base_atomic_numbers).to(
        dtype=base_magmom_scale.dtype, device=base_magmom_scale.device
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
