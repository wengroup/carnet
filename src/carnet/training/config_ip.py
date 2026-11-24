"""Configuration resolution for non-magnetic interatomic potentials."""

from carnet.data.dataset import DatasetIP

from .config import (
    check_model_config_keys,
    process_config_common,
    resolve_model_from_scratch_common,
    resolve_model_with_base_common,
)

process_config = process_config_common


def resolve_model_config(
    config: dict, dataset: DatasetIP, base_config: dict | None = None
) -> dict:
    """Finalize the ``model`` config for a non-magnetic potential.

    Non-magnetic models have no family-specific fields, so this just delegates to the
    shared resolver: from the dataset when training from scratch
    (``base_config=None``), or reconciled against the checkpoint when fine-tuning.

    Args:
        config: The full config dict; its ``model`` section is finalized in place.
        dataset: The training dataset, used to derive dataset-dependent model values.
        base_config: The base config to update, for example the config of a pretrained
            model. If ``None``, no base config is used.

    Returns:
        The updated config dict.
    """
    if base_config is None:
        return resolve_model_from_scratch_common(config, dataset)
    else:
        allowed_model_keys = [
            "atomic_energy_shift",
            "atomic_energy_scale",
            "num_average_neigh",
            "num_prediction_heads",
            "radial_sharing",
        ]
        check_model_config_keys(config["model"], allowed_model_keys)

        return resolve_model_with_base_common(config, dataset, base_config)
