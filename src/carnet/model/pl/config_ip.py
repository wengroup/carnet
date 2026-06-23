"""Configuration resolution for non-magnetic interatomic potentials."""

from carnet.data.dataset import DatasetIP

from .config import (
    process_config_common,
    resolve_model_from_scratch_common,
    resolve_model_with_base_common,
)

process_config = process_config_common


def resolve_model_config(
    config: dict, dataset: DatasetIP, base: dict | None = None
) -> dict:
    """Finalize the ``model`` config for a non-magnetic potential.

    Non-magnetic models have no family-specific fields, so this just delegates to the
    shared resolver: from the dataset when training from scratch (``base=None``), or
    reconciled against the checkpoint when fine-tuning.
    """
    if base is None:
        return resolve_model_from_scratch_common(config, dataset)
    else:
        return resolve_model_with_base_common(config, dataset, base)
