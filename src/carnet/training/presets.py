"""Execution presets shared by compact training and checkpoint inference."""

from pathlib import Path

import yaml


def execution_settings(name: str, mode: str) -> tuple[str, dict]:
    """Load the device and execution options for one preset and symmetry mode.

    Args:
        name: Bundled execution preset name.
        mode: Model symmetry mode from the physics configuration.

    Returns:
        Device name and resolved compact operator settings.
    """
    directory = Path(__file__).with_name("execution")
    if name not in {path.stem for path in directory.glob("*.yaml")}:
        raise ValueError(f"Unknown execution preset {name!r}")
    preset = yaml.safe_load((directory / f"{name}.yaml").read_text())
    settings = preset["model"] | preset.get("modes", {}).get(mode, {})

    return preset["device"], settings
