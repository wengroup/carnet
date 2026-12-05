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
        raise ValueError(f"{name!r} requires a frozen artifact. Use load_frozen().")

    preset = read_execution_preset(name)
    return preset["model"] | preset.get("modes", {}).get(mode, {})


def read_execution_preset(name: str) -> dict:
    """Read the model and workload settings from a bundled execution preset."""
    directory = Path(__file__).with_name("execution")
    if name not in {path.stem for path in directory.glob("*.yaml")}:
        raise ValueError(f"Unknown execution preset {name!r}")
    return yaml.safe_load((directory / f"{name}.yaml").read_text())
