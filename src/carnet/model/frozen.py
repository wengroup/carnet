"""Export and load compact potentials for frozen radial inference."""

import argparse
import copy
import os
import tempfile
from pathlib import Path

import torch
from torch import nn

from carnet.model.ip import build_potential
from carnet.training.presets import execution_settings, read_execution_preset

_FORMAT = "carnet.model.frozen.v2"


@torch.inference_mode(False)
def export_frozen(checkpoint, destination, *, intervals=512, weights="running"):
    """Export radial cubic tables and remaining weights from a Lightning checkpoint.

    Args:
        checkpoint: Compact energy checkpoint with float32 weights.
        destination: New inference artifact path.
        intervals: Number of uniform cubic intervals between zero and the cutoff.
        weights: Parameter set to freeze, either running or ema.
    """
    if intervals < 1 or weights not in ("running", "ema"):
        raise ValueError("Expected positive intervals and running or ema weights")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved["hyper_parameters"]["other_hparams"]["model"].copy()
    mode = config.get("mode", "no_parity")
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
        kernel_profile=None,
        backend="torch",
        edge_strategy="dense",
        atom_strategy="dense",
        radial_silu="torch",
    )
    if mode == "noncollinear":
        config.update(
            tiled_first_layer=False,
            indexed_sender_moment=False,
            moment_tp_strategy="dense",
        )
    elif mode == "collinear":
        config["collinear_mixing"] = None
    model = build_potential(**config).float()
    model.load_state_dict(state)
    backbone = model.backbone
    basis = copy.deepcopy(backbone.radial_module).double()
    cutoff = float(basis.r_cut)
    grid = torch.linspace(0, cutoff, intervals + 1, dtype=torch.float64)
    for layer in backbone.layers:
        moment = layer.atomic_moment
        mlp = copy.deepcopy(_spatial_mlp(moment, mode)).double()
        if mode != "parity":
            product = moment.tp if mode == "no_parity" else moment.tp_pos
            factors = (
                product.packed_path_weights(mlp.layers[-1].weight)
                .detach()
                .double()
                .flatten()
            )
        else:
            factors = 1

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
        _install_table(layer, mode, coefficients, cutoff)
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
        device: CPU for the PyTorch reference or CUDA for Triton lookup.

    Returns:
        Evaluation-mode potential with coordinate, strain, and magnetic-moment gradients.
    """
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["format"] != _FORMAT:
        raise ValueError("Unrecognized frozen artifact")
    if payload["inference_dtype"] != "float32":
        raise ValueError("Expected float32 frozen inference artifact")
    _require_float32(payload["state"])
    config = payload["config"].copy()
    mode = config.get("mode", "no_parity")
    cuda = torch.device(device).type == "cuda"
    fuse_noncollinear = cuda and mode == "noncollinear"
    if cuda:
        preset = read_execution_preset("rtx5090-triton-frozen")
        if mode == "no_parity":
            config.update(preset["model"])
        else:
            settings = execution_settings("rtx5090-triton", mode)
            for key in ("prune_final_sector", "radial_sharing"):
                settings.pop(key, None)
            config.update(settings)
    model = build_potential(**config)
    for index, layer in enumerate(model.backbone.layers):
        moment = layer.atomic_moment
        table = torch.empty(
            payload["intervals"], 4, _spatial_mlp(moment, mode).layers[-1].out_features
        )
        _install_table(layer, mode, table, float(config["r_cut"]))
        if fuse_noncollinear:
            product = moment.tp_pos
            if index == 0:
                if moment.tiled_first_layer:
                    tile = preset[mode]["first_layer_tile"]
                    product.first_layer_tile = (tile["block_edges"], tile["block_f"])
                    product.inline = True
            else:
                product.op = _FrozenSpatialMessage(product.op.edge)
                product.inline = True
    model.backbone.radial_module = nn.Identity()
    model.float()
    model.load_state_dict(payload["state"])

    return model.to(device).requires_grad_(False).eval()


def _spatial_mlp(moment, mode):
    if mode in ("collinear", "noncollinear"):
        return moment.pos_radial_mlp
    return moment.radial_mlp


def _install_table(layer, mode, table, cutoff):
    moment = layer.atomic_moment
    if mode == "no_parity":
        layer.atomic_moment = _FrozenMoment(moment, table, cutoff)
    elif mode == "parity":
        moment.radial_mlp = _FrozenRadial(table, cutoff)
    else:
        moment.pos_radial_mlp = _FrozenRadial(table, cutoff)
        moment.tp_pos = _FrozenSpatialProduct(moment.tp_pos.op, moment.F)


class _FrozenSpatialProduct(nn.Module):
    """Spatial contraction with its single-sector path factors folded into the table."""

    def __init__(self, op, channels):
        super().__init__()
        self.op = op
        self.inline = False
        self.first_layer_tile = None
        self.channels = channels

    def spatial_weights(self, radial_lookup, distances, mode):
        if self.inline:
            from carnet.kernels._magnetic_pair import SpatialSpline

            return SpatialSpline(
                distances.clamp(max=radial_lookup.cutoff),
                radial_lookup.coefficients,
                radial_lookup.cutoff,
                self.first_layer_tile,
            )

        return radial_lookup(distances).unflatten(-1, (1, -1, self.channels))


class _FrozenSpatialMessage(nn.Module):
    """Evaluate later noncollinear spatial messages across both magnetic sectors."""

    def __init__(self, edge):
        super().__init__()
        self.edge = edge

    def forward(self, x, y, spline, sender, receiver, num_receivers, *, weight_rows):
        from carnet.kernels._frozen_triton import Message

        r, coefficients, cutoff = spline.distances, spline.coefficients, spline.cutoff
        rows = (
            weight_rows.for_kernel(len(sender), len(r), r.device)
            if weight_rows is not None
            else torch.arange(len(sender), device=r.device)
        )
        sectors = x.shape[1]
        table = self.edge.generated_arithmetic(sectors, 1, x)
        features = x.transpose(1, 2).flatten(2)
        out = Message.apply(
            features,
            y,
            r,
            coefficients,
            receiver,
            sender,
            rows,
            table,
            cutoff,
        )

        return out.unflatten(-1, (sectors, -1)).transpose(1, 2)


class _FrozenRadial(nn.Module):
    """Spatial radial MLP sampled on a uniform distance grid."""

    def __init__(self, coefficients, cutoff):
        super().__init__()
        self.register_buffer("coefficients", coefficients)
        self.cutoff = cutoff

    def forward(self, distances):
        q = distances.clamp(max=self.cutoff) * (len(self.coefficients) / self.cutoff)
        if q.is_cuda:
            from carnet.kernels._frozen_triton import RadialLookup

            return RadialLookup.apply(q, self.coefficients)

        return _interpolate_cubic(q, self.coefficients)

    def train(self, mode=True):
        if mode:
            raise ValueError("Frozen lookup supports inference only")

        return super().train(False)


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
            from carnet.kernels._frozen_triton import Message

            x = atom_feats[:, 0]
            if rows is None:
                rows = torch.arange(len(distances), device=x.device)
            table = self.op.edge.generated_arithmetic(1, 1, x)
            out = Message.apply(
                x,
                harmonics,
                distances,
                self.coefficients,
                edge_idx[0],
                edge_idx[1],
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
        w = _interpolate_cubic(q, self.coefficients)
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


def _interpolate_cubic(q, coefficients):
    cell = q.long().clamp(0, len(coefficients) - 1)
    h = (q - cell)[:, None]
    a, b, c, d = coefficients[cell].unbind(dim=1)

    return a + h * (b + h * (c + h * d))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("destination")
    parser.add_argument("--weights", choices=("running", "ema"), default="running")
    parser.add_argument("--intervals", type=int, default=argparse.SUPPRESS)
    export_frozen(**vars(parser.parse_args()))
