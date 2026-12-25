"""Bundled execution profiles for CarNet backends."""

import copy
import warnings
from functools import lru_cache
from pathlib import Path

import torch
import yaml

_BACKENDS = {"torch", "triton", "tilelang"}
_COMMON_KEYS = {
    "backend",
    "edge_strategy",
    "atom_strategy",
    "kernel_profile",
    "path_weight_mode",
    "radial_silu",
}
_CHECKPOINT_KEYS = {"radial_sharing", "prune_final_sector"}
_MODE_KEYS = {
    "no_parity": set(),
    "parity": set(),
    "collinear": {"collinear_mixing"},
    "noncollinear": {
        "indexed_sender_moment",
        "tiled_first_layer",
        "moment_tp_strategy",
    },
}
_OPERATOR_KEYS = _COMMON_KEYS.union(_CHECKPOINT_KEYS, *_MODE_KEYS.values())


def execution_settings(backend: str, mode: str) -> dict:
    """Resolve model settings for a backend and symmetry mode.

    Args:
        backend: Backend name or path to a complete execution profile.
        mode: Model symmetry mode from the physics configuration.

    Returns:
        Operator settings with mode-specific overrides applied.
    """
    return profile_settings(
        read_execution_profile(backend), mode, require_structure=True
    )


def tensor_execution_settings(backend: str, mode: str, max_L: int) -> dict:
    """Resolve the spatial profile and its physical tensor overrides.

    Args:
        backend: Execution backend for the tensor model.
        mode: Spatial symmetry mode.
        max_L: Maximum feature rank in the backbone.

    Returns:
        Backbone settings with the applicable kernel schedule.
    """
    profile = read_execution_profile(backend)
    settings = profile_settings(profile, mode, require_structure=True)
    # Tensor outputs may need both sectors in the final layer.
    settings.pop("prune_final_sector")
    override = profile.get("physical_tensor")
    if override and max_L >= override["min_rank"]:
        _apply_overrides(settings["kernel_profile"], override["kernel_profile"])

    return settings


def inference_settings(profile: dict, mode: str) -> dict:
    """Resolve operator overrides while retaining the checkpoint's graph and structure.

    Args:
        profile: Parsed execution profile.
        mode: Checkpoint symmetry mode.

    Returns:
        Model settings that the inference backend can override.
    """
    settings = profile_settings(profile, mode)
    for key in _CHECKPOINT_KEYS:
        settings.pop(key, None)

    return settings


def profile_settings(
    profile: dict, mode: str, *, require_structure: bool = False
) -> dict:
    """Resolve the model section of a parsed execution profile for one symmetry mode.

    Args:
        profile: Parsed profile with model defaults and optional mode overrides.
        mode: Checkpoint symmetry mode.
        require_structure: Require the structural choices used when configuring training.

    Returns:
        Independent dictionary of settings for the selected mode.
    """
    settings = copy.deepcopy(profile["model"])
    _apply_overrides(settings, profile.get("modes", {}).get(mode, {}))

    if mode not in _MODE_KEYS:
        raise ValueError(f"Unknown model symmetry mode {mode!r}")
    required = _COMMON_KEYS | _MODE_KEYS[mode]
    unexpected = settings.keys() - required - _CHECKPOINT_KEYS
    if unexpected:
        raise ValueError(f"Unexpected {mode} execution settings: {sorted(unexpected)}")
    if require_structure:
        required |= _CHECKPOINT_KEYS
    missing = required - settings.keys()
    if missing:
        raise ValueError(
            f"Incomplete {mode} execution profile; missing {', '.join(sorted(missing))}"
        )
    if settings["backend"] == "torch" and settings["kernel_profile"] is not None:
        raise ValueError("Torch execution profiles require kernel_profile: null")

    if mode == "parity" and settings["path_weight_mode"] not in (None, "original"):
        raise ValueError("Parity mode supports only original path weights")
    if mode == "noncollinear":
        tiled = settings["tiled_first_layer"]
        if not isinstance(tiled, bool):
            raise ValueError("tiled_first_layer must be a boolean")
        if tiled:
            edges = settings["edge_strategy"]
            first = edges[0] if isinstance(edges, list) and edges else edges
            if settings["backend"] == "torch" or first != "fused":
                raise ValueError(
                    "tiled_first_layer requires fused edges and Triton or TileLang"
                )

    return settings


def frozen_first_layer_tile(settings, mode, custom_profile=None):
    """Resolve the Triton tile used to interpolate splines inside the first layer.

    Args:
        settings: Resolved model execution settings.
        mode: Checkpoint symmetry mode.
        custom_profile: User-supplied profile, or None for bundled tuning.

    Returns:
        Edge and channel tile dimensions, or None when this kernel is unused.

    Raises:
        ValueError: If an enabled tile lacks valid dimensions.
    """
    if (
        mode != "noncollinear"
        or settings["backend"] != "triton"
        or not settings["tiled_first_layer"]
    ):
        return None
    profile = (
        read_execution_profile("triton", frozen=True)
        if custom_profile is None
        else custom_profile
    )
    section = profile.get(mode)
    tile = section.get("first_layer_tile") if isinstance(section, dict) else None
    keys = ("block_edges", "block_f")
    if not isinstance(tile, dict) or tile.keys() != set(keys):
        raise ValueError(
            "Set noncollinear.first_layer_tile with block_edges and block_f for frozen tiled Triton inference"
        )
    for key in keys:
        value = tile[key]
        if type(value) is not int or value < 1 or value & (value - 1):
            raise ValueError(
                f"noncollinear.first_layer_tile.{key} must be a positive power of two"
            )

    return tile["block_edges"], tile["block_f"]


def read_execution_profile(backend: str, *, frozen: bool = False) -> dict:
    """Load the bundled tuning profile for a backend and workload.

    Args:
        backend: Bundled backend name or path to a custom profile.
        frozen: Select settings for radial spline inference.

    Returns:
        Profile with model settings and workload-specific sections.

    Raises:
        ValueError: If the backend or workload is unsupported.
    """
    if Path(backend).suffix.lower() in (".yaml", ".yml"):
        return _read_profile_file(Path(backend))
    if backend not in _BACKENDS:
        raise ValueError(
            f"Unknown backend {backend!r}. Choose torch, triton or tilelang."
        )
    if frozen and backend != "triton":
        raise ValueError("Frozen inference requires the triton backend.")
    name = "torch" if backend == "torch" else f"{backend}-rtx5090"
    if frozen:
        name = "triton-freeze-rtx5090"
    path = Path(__file__).with_name("profiles") / f"{name}.yaml"

    profile = _read_profile_file(path)
    if profile["model"]["backend"] != backend:
        raise ValueError(f"{path}: expected model.backend to be {backend!r}")

    return profile


def warn_if_checkpoint_untuned(
    model_settings, saved_settings, backend_override, device
):
    """Check GPU tuning when an override or saved checkpoint selected a bundled profile.

    Args:
        model_settings: Resolved model settings used to construct the potential.
        saved_settings: Run configuration from the checkpoint.
        backend_override: Backend explicitly selected for this load, if any.
        device: Device selected for execution.
    """
    selector = backend_override or saved_settings.get("backend")
    if selector is None and saved_settings.get("execution_preset"):
        selector = model_settings.get("backend")
    warn_if_untuned(selector, device)


def warn_if_untuned(backend: str | None, device: torch.device | str | None) -> None:
    """Report a hardware mismatch when using a bundled CUDA profile.

    Args:
        backend: Backend whose bundled profile was selected.
        device: Device selected for execution.
    """
    if backend not in ("triton", "tilelang") or device is None:
        return
    if torch.device(device).type == "cuda" and torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(device)
        if gpu != "NVIDIA GeForce RTX 5090":
            _warn_device(backend, gpu)


@lru_cache(maxsize=None)
def _warn_device(backend: str, gpu: str) -> None:
    warnings.warn(
        f"The {backend} profile is tuned on the RTX 5090. Detected {gpu}. Performance may differ.",
        stacklevel=3,
    )


def _read_profile_file(path):
    try:
        profile = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"Cannot read execution profile {path}: {error}") from error
    if not isinstance(profile, dict) or not isinstance(profile.get("model"), dict):
        raise ValueError(f"{path}: expected a model mapping")
    if profile["model"].get("backend") not in _BACKENDS:
        raise ValueError(f"{path}: set model.backend to torch, triton or tilelang")
    modes = profile.get("modes", {})
    if not isinstance(modes, dict) or not all(
        isinstance(v, dict) for v in modes.values()
    ):
        raise ValueError(f"{path}: expected modes to map symmetry modes to settings")

    backend = profile["model"]["backend"]
    if modes.keys() - _MODE_KEYS.keys():
        raise ValueError(
            f"{path}: unknown symmetry modes {modes.keys() - _MODE_KEYS.keys()}"
        )
    for mode, section in modes.items():
        unexpected = section.keys() - _COMMON_KEYS - _CHECKPOINT_KEYS - _MODE_KEYS[mode]
        if unexpected:
            raise ValueError(f"{path}: unexpected modes.{mode} settings {unexpected}")
    for section in (profile["model"], *modes.values()):
        if section.get("backend", backend) != backend:
            raise ValueError(f"{path}: a mode override cannot change model.backend")
        unknown = section.keys() - _OPERATOR_KEYS
        if unknown:
            raise ValueError(f"{path}: unknown execution settings {unknown}")

    return profile


def _apply_overrides(settings: dict, overrides: dict) -> None:
    """Apply mode overrides to the freshly loaded settings, preserving sibling keys."""
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(settings.get(key), dict):
            _apply_overrides(settings[key], value)
        else:
            settings[key] = value
