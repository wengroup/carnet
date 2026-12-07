"""Export and load CarNet inference artifacts."""

import argparse
import os
import re
import tempfile
from pathlib import Path

import torch

from carnet.backends.profiles import (
    frozen_first_layer_tile,
    inference_settings,
    profile_settings,
    read_execution_profile,
    warn_if_untuned,
)
from carnet.model.ip import build_potential

from .splines import _load_splines, _spline_model

_FORMAT = "carnet.model.frozen.v2"


@torch.inference_mode(False)
def export_frozen(
    checkpoint, destination=None, *, intervals=512, weights="running", backend="triton"
) -> Path:
    """Export radial cubic tables and remaining weights from a Lightning checkpoint.

    Args:
        checkpoint: Compact energy checkpoint with float32 weights.
        destination: Optional output path. Defaults to a sibling of the checkpoint
            named with the backend and freeze settings.
        backend: Backend to use when loading the artifact.
        intervals: Number of uniform cubic intervals between zero and the cutoff.
        weights: Parameter set to freeze, either running or ema.

    Returns:
        Path to the exported artifact.
    """
    return export_potential(
        checkpoint,
        destination,
        backend=backend,
        freeze=True,
        intervals=intervals,
        weights=weights,
    )


@torch.inference_mode(False)
def export_potential(
    checkpoint,
    destination=None,
    *,
    backend,
    freeze=True,
    weights="running",
    intervals=512,
):
    """Export selected weights and optionally tabulate the spatial radial networks.

    Args:
        checkpoint: Input Lightning checkpoint.
        destination: Optional exact artifact path.
        backend: Bundled backend name or path to a YAML execution profile.
        freeze: Replace the spatial radial networks with cubic spline tables.
        weights: Checkpoint parameter set, either running or ema.
        intervals: Number of intervals used for spline tables.

    Returns:
        Path to the published artifact.
    """
    selector = str(backend)
    custom = Path(selector).suffix.lower() in (".yaml", ".yml")
    profile = read_execution_profile(selector)
    backend = profile["model"]["backend"]
    config, state = _checkpoint_weights(checkpoint, weights)
    mode = config.get("mode", "no_parity")
    if freeze and backend == "triton" and mode == "no_parity" and not custom:
        profile = read_execution_profile(backend, frozen=True)
    settings = profile_settings(profile, mode)
    if freeze:
        frozen_first_layer_tile(settings, mode, profile if custom else None)
        payload = dict(
            format=_FORMAT,
            inference_dtype="float32",
            intervals=intervals,
            state=_spline_model(config, state, intervals).state_dict(),
            config=config,
        )
    else:
        payload = dict(format="carnet.model.learned.v1", config=config, state=state)
    payload.update(backend=backend, weights=weights, freeze=freeze)
    if custom:
        payload["execution_profile"] = profile
    output = (
        Path(destination)
        if destination is not None
        else _export_path(Path(checkpoint), selector, "yes" if freeze else "no")
    )
    _publish(payload, output)

    return output


def _checkpoint_weights(checkpoint, weights):
    if weights not in ("running", "ema"):
        raise ValueError("Expected running or ema weights")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved["hyper_parameters"]["other_hparams"]["model"].copy()
    prefix = "model." if weights == "running" else "ema.ema_model."
    state = {
        k.removeprefix(prefix): v
        for k, v in saved["state_dict"].items()
        if k.startswith(prefix)
    }
    if not state:
        raise ValueError(f"Checkpoint has no {weights} model weights")

    return config, state


def _publish(payload, destination):
    with tempfile.NamedTemporaryFile(dir=destination.parent) as temporary:
        torch.save(payload, temporary)
        temporary.flush()
        os.fsync(temporary.fileno())
        # A hard link publishes the complete file and fails if the name exists.
        os.link(temporary.name, destination)


@torch.inference_mode(False)
def load_potential(path, *, device="cuda", backend=None, compile=False):
    """Load an exported potential with the usual compact energy forward signature.

    Args:
        path: Artifact created by export_potential.
        compile: Compile the energy forward on first use. Input gradients remain available.
        device: Device used for inference. GPU backends require CUDA.
        backend: Optional check against the backend recorded at export.

    Returns:
        Evaluation-mode potential with coordinate, strain, and magnetic-moment gradients.
    """
    payload = torch.load(path, map_location="cpu", weights_only=True)
    selected_backend = payload.get("backend", "triton")
    if backend is not None and backend != selected_backend:
        raise ValueError(
            f"Artifact was exported for {selected_backend}, received {backend}"
        )
    backend = selected_backend
    if backend != "torch" and torch.device(device).type != "cuda":
        raise ValueError(f"The {backend} backend requires a CUDA device.")
    profile = payload.get("execution_profile")
    if profile is None:
        warn_if_untuned(backend, device)
    if payload["format"] == _FORMAT:
        model = _load_splines(payload, backend)
    elif payload["format"] == "carnet.model.learned.v1":
        model = _load_learned(
            payload["config"],
            payload["state"],
            profile or read_execution_profile(backend),
        )
    else:
        raise ValueError("Unrecognized inference artifact")
    model.inference_r_cut = float(payload["config"]["r_cut"])
    model.to(device).requires_grad_(False).eval()
    if compile:
        model.compile()

    return model


load_potential_frozen = load_potential


def _load_learned(config, state, profile):
    settings = inference_settings(profile, config.get("mode", "no_parity"))
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(state["backbone.atom_embedding.weight"].dtype)
        model = build_potential(**(config | settings))
    finally:
        torch.set_default_dtype(previous_dtype)
    model.load_state_dict(state)

    return model


def _export_path(base: Path, backend: str, freeze: str) -> Path:
    if Path(backend).suffix.lower() in (".yaml", ".yml"):
        backend = Path(backend).stem
    stem = re.sub(
        r"_backend-.+?_freeze-(yes|no)(?:_compile-(?:yes|no|cpu|cuda))?$", "", base.stem
    )

    return base.with_name(f"{stem}_backend-{backend}_freeze-{freeze}.pt")


def _main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use --freeze no to retain the radial MLPs or --freeze yes for "
        "float32 spline tables.",
    )
    parser.add_argument("checkpoint")
    parser.add_argument(
        "destination",
        nargs="?",
        help="Optional output base name; settings are appended to the filename.",
    )
    parser.add_argument(
        "--backend",
        required=True,
        help="torch, triton, tilelang, or a YAML execution profile path.",
    )
    parser.add_argument(
        "--freeze",
        default="yes",
        choices=("yes", "no"),
        help="Export radial spline tables.",
    )
    parser.add_argument("--weights", choices=("running", "ema"), default="running")
    parser.add_argument("--intervals", type=int, default=512)
    args = parser.parse_args()
    try:
        output = export_potential(
            args.checkpoint,
            _export_path(
                Path(args.destination or args.checkpoint),
                args.backend,
                args.freeze,
            ),
            backend=args.backend,
            freeze=args.freeze == "yes",
            weights=args.weights,
            intervals=args.intervals,
        )
    except ValueError as error:
        parser.error(str(error))
    print(output)


if __name__ == "__main__":
    _main()
