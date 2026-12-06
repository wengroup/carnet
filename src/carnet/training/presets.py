"""Execution presets shared by compact training and checkpoint inference."""

from pathlib import Path

import yaml


def execution_settings(name: str, mode: str) -> dict:
    """Load the execution options for one preset and symmetry mode.

    Args:
        name: Bundled execution preset name.
        mode: Model symmetry mode from the physics configuration.

    Returns:
        Resolved compact operator settings.
    """
    if name == "rtx5090-triton-frozen":
        raise ValueError(
            f"{name!r} requires a frozen artifact. Use load_potential_frozen()."
        )

    preset = read_execution_preset(name)
    settings = preset["model"]
    _apply_overrides(settings, preset.get("modes", {}).get(mode, {}))

    return settings


def read_execution_preset(name: str) -> dict:
    """Read the model and workload settings from a bundled execution preset."""
    directory = Path(__file__).with_name("execution")
    if name not in {path.stem for path in directory.glob("*.yaml")}:
        raise ValueError(f"Unknown execution preset {name!r}")
    return yaml.safe_load((directory / f"{name}.yaml").read_text())


def _apply_overrides(settings: dict, overrides: dict) -> None:
    """Apply mode overrides to the freshly loaded settings, preserving sibling keys."""
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(settings.get(key), dict):
            _apply_overrides(settings[key], value)
        else:
            settings[key] = value
