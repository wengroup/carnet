"""Export and load compact nonmagnetic potentials for frozen radial inference."""

import argparse
import copy
import os
import tempfile
from pathlib import Path

import torch
from torch import nn

from carnet.compact.model import InteratomicPotential

_FORMAT = "carnet.compact.frozen.v2"
_LEGACY_FORMAT = "carnet.compact.frozen.v1"


@torch.inference_mode(False)
def export_frozen(checkpoint, destination, *, intervals=512, weights="running"):
    """Export radial cubic tables and remaining weights from a Lightning checkpoint.

    Args:
        checkpoint: Compact nonmagnetic energy checkpoint with float32 weights.
        destination: New inference artifact path.
        intervals: Number of uniform cubic intervals between zero and the cutoff.
        weights: Parameter set to freeze, either running or ema.
    """
    if intervals < 1 or weights not in ("running", "ema"):
        raise ValueError("Expected positive intervals and running or ema weights")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved["hyper_parameters"]["other_hparams"]["model"].copy()
    if config.get("z2_sym_mode", "none") != "none":
        raise ValueError("Frozen lookup requires the single-sector nonmagnetic model")
    prefix = "model." if weights == "running" else "ema.ema_model."
    state = {
        k.removeprefix(prefix): v
        for k, v in saved["state_dict"].items()
        if k.startswith(prefix)
    }
    if not state:
        raise ValueError(f"Checkpoint has no {weights} model weights")
    _require_float32(state)
    config.update(
        backend="torch",
        edge_strategy="dense",
        atom_strategy="dense",
        radial_silu="torch",
    )
    model = InteratomicPotential(**config).float()
    model.load_state_dict(state)
    backbone = model.backbone
    basis = copy.deepcopy(backbone.radial_module).double()
    cutoff = float(basis.r_cut)
    grid = torch.linspace(0, cutoff, intervals + 1, dtype=torch.float64)
    for layer in backbone.layers:
        moment = layer.atomic_moment
        mlp = copy.deepcopy(moment.radial_mlp).double()
        factors = (
            moment.tp.packed_path_weights(mlp.layers[-1].weight)
            .detach()
            .double()
            .flatten()
        )

        def evaluate(r):
            return mlp(basis(r)) * factors

        # sinc and the cutoff envelope both have zero first derivative at zero.
        # PyTorch's double-backward JVP for sinc is singular there.
        bessel = basis.basis_type == "bessel"
        points = grid[1:] if bessel else grid
        value, slope = torch.autograd.functional.jvp(
            evaluate, points, torch.ones_like(points)
        )
        if bessel:
            with torch.no_grad():
                endpoint = evaluate(grid[:1])
            value = torch.cat((endpoint, value))
            slope = torch.cat((torch.zeros_like(endpoint), slope))
        delta = value.diff(dim=0)
        slope = slope * (cutoff / intervals)
        coefficients = torch.stack(
            (
                value[:-1],
                slope[:-1],
                3 * delta - 2 * slope[:-1] - slope[1:],
                slope[:-1] + slope[1:] - 2 * delta,
            ),
            dim=1,
        ).float()
        if not coefficients.isfinite().all():
            raise ValueError("Nonfinite radial table")
        layer.atomic_moment = _FrozenMoment(moment, coefficients, cutoff)
    backbone.radial_module = nn.Identity()
    payload = dict(
        format=_FORMAT,
        inference_dtype="float32",
        config=config,
        weights=weights,
        intervals=intervals,
        state=model.state_dict(),
    )
    _publish(payload, Path(destination))


def _require_float32(state):
    for name, tensor in state.items():
        if tensor.is_floating_point() and tensor.dtype != torch.float32:
            raise ValueError(
                f"Frozen inference requires float32 weights; {name} has {tensor.dtype}"
            )


def _publish(payload, destination):
    with tempfile.NamedTemporaryFile(dir=destination.parent) as temporary:
        torch.save(payload, temporary)
        temporary.flush()
        os.fsync(temporary.fileno())
        # A hard link publishes the complete file and fails if the name exists.
        os.link(temporary.name, destination)


@torch.inference_mode(False)
def load_frozen(path, *, device="cpu"):
    """Load a frozen potential with the usual compact energy forward signature.

    Args:
        path: Artifact created by export_frozen.
        device: CPU for the PyTorch reference or CUDA for inline Triton lookup.

    Returns:
        Evaluation-mode potential. Coordinate gradients remain available for forces.
    """
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["format"] not in (_FORMAT, _LEGACY_FORMAT):
        raise ValueError("Unrecognized frozen artifact")
    if payload["format"] == _FORMAT and payload.get("inference_dtype") != "float32":
        raise ValueError("Expected float32 frozen inference artifact")
    _require_float32(payload["state"])
    config = payload["config"].copy()
    if torch.device(device).type == "cuda":
        config.update(backend="triton", edge_strategy="fused", atom_strategy="fused")
    model = InteratomicPotential(**config)
    for layer in model.backbone.layers:
        moment = layer.atomic_moment
        table = torch.empty(payload["intervals"], 4, moment.num_paths * moment.F)
        layer.atomic_moment = _FrozenMoment(moment, table, float(config["r_cut"]))
    model.backbone.radial_module = nn.Identity()
    model.float()
    model.load_state_dict(payload["state"])

    return model.to(device).requires_grad_(False).eval()


class _FrozenMoment(nn.Module):
    def __init__(self, moment, coefficients, cutoff):
        super().__init__()
        self.register_buffer("coefficients", coefficients)
        self.register_buffer("scale", moment.inv_sqrt_num_average_neigh.clone())
        self.op = moment.tp.op
        self.inline = moment.backend == "triton"
        self.cutoff = cutoff
        self.channels = moment.F

    def train(self, mode=True):
        if mode:
            raise ValueError("Frozen lookup supports inference only")

        return super().train(False)

    def forward(self, edge_idx, atom_feats, distances, harmonics, reciprocal=None):
        # Beyond cutoff the basis input to the MLP is identically zero.
        distances = distances.clamp(max=self.cutoff)
        rows = reciprocal.weight_rows if reciprocal is not None else None
        if self.inline != atom_feats.is_cuda:
            raise RuntimeError(
                f"Reload the frozen artifact with load_frozen(path, device='{atom_feats.device}') "
                "to select its execution backend"
            )
        if self.inline:
            from carnet.compact._frozen_triton import Message

            x = atom_feats[:, 0]
            if rows is None:
                rows = torch.arange(len(distances), device=x.device)
            table = self.op.edge.plan.contraction_table(1, 1, x)
            out = Message.apply(
                x,
                harmonics,
                distances,
                self.coefficients,
                edge_idx,
                rows
                if reciprocal is None
                else rows.for_kernel(
                    len(edge_idx[0]), len(distances), distances.device
                ),
                table,
                self.cutoff,
            )
            return out[:, None] * self.scale
        q = distances * (len(self.coefficients) / self.cutoff)
        cell = q.long().clamp(0, len(self.coefficients) - 1)
        h = (q - cell)[:, None]
        a, b, c, d = self.coefficients[cell].unbind(dim=1)
        w = a + h * (b + h * (c + h * d))
        w = w.reshape(
            len(q), 1, self.coefficients.shape[-1] // self.channels, self.channels
        )

        return (
            self.op(
                atom_feats,
                harmonics,
                w,
                edge_idx[1],
                edge_idx[0],
                len(atom_feats),
                weight_rows=rows,
            )
            * self.scale
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("destination")
    parser.add_argument("--weights", choices=("running", "ema"), default="running")
    parser.add_argument("--intervals", type=int, default=512)
    args = parser.parse_args()
    export_frozen(
        args.checkpoint,
        args.destination,
        intervals=args.intervals,
        weights=args.weights,
    )
