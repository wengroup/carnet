"""Tabulate spatial radial networks as cubic splines for inference."""

import copy

import torch
from torch import nn

from carnet.backends.profiles import (
    frozen_first_layer_tile,
    inference_settings,
    read_execution_profile,
)
from carnet.model.ip import build_potential


@torch.inference_mode(False)
def _spline_model(config, state, intervals):
    if intervals < 1:
        raise ValueError("Expected positive intervals")
    mode = config.get("mode", "no_parity")
    _require_float32(state)
    config = config.copy()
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
    return model


def _load_splines(payload, backend):
    if payload["inference_dtype"] != "float32":
        raise ValueError("Expected float32 frozen inference artifact")
    _require_float32(payload["state"])
    return _restore_spline_model(
        payload["config"],
        payload["state"],
        payload["intervals"],
        backend,
        payload.get("execution_profile"),
    )


def _restore_spline_model(config, state, intervals, backend, custom_profile=None):
    config = config.copy()
    mode = config.get("mode", "no_parity")
    if custom_profile is not None:
        operator_profile = custom_profile
    elif backend == "triton" and mode == "no_parity":
        operator_profile = read_execution_profile(backend, frozen=True)
    else:
        operator_profile = read_execution_profile(backend)
    settings = inference_settings(operator_profile, mode)
    tile = frozen_first_layer_tile(settings, mode, custom_profile)
    config.update(settings)
    model = build_potential(**config)
    for index, layer in enumerate(model.backbone.layers):
        moment = layer.atomic_moment
        table = torch.empty(
            intervals, 4, _spatial_mlp(moment, mode).layers[-1].out_features
        )
        _install_table(layer, mode, table, float(config["r_cut"]), backend)
        if backend == "triton" and mode == "noncollinear":
            product = moment.tp_pos
            if index == 0:
                if tile is not None:
                    product.first_layer_tile = tile
                    product.inline = True
            else:
                product.op = _FrozenSpatialMessage(product.op.edge)
                product.inline = True
    model.backbone.radial_module = nn.Identity()
    model.float()
    model.load_state_dict(state)

    return model


def _spatial_mlp(moment, mode):
    if mode in ("collinear", "noncollinear"):
        return moment.pos_radial_mlp
    return moment.radial_mlp


def _install_table(layer, mode, table, cutoff, backend="torch"):
    moment = layer.atomic_moment
    if mode == "no_parity":
        layer.atomic_moment = _FrozenMoment(moment, table, cutoff, backend)
    elif mode == "parity":
        moment.radial_mlp = _FrozenRadial(table, cutoff, backend)
    else:
        moment.pos_radial_mlp = _FrozenRadial(table, cutoff, backend)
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
            from carnet.backends.kernels._magnetic_pair import SpatialSpline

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
        from carnet.backends.kernels._frozen_triton import Message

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

    def __init__(self, coefficients, cutoff, backend):
        super().__init__()
        self.backend = backend
        self.register_buffer("coefficients", coefficients)
        self.cutoff = cutoff

    def forward(self, distances):
        q = distances.clamp(max=self.cutoff) * (len(self.coefficients) / self.cutoff)

        if self.backend != "triton":
            return _interpolate_cubic(q, self.coefficients)
        from carnet.backends.kernels._frozen_triton import RadialLookup

        return RadialLookup.apply(q, self.coefficients)

    def train(self, mode=True):
        if mode:
            raise ValueError("Frozen lookup supports inference only")

        return super().train(False)


class _FrozenMoment(nn.Module):
    def __init__(self, moment, coefficients, cutoff, backend):
        super().__init__()
        self.backend = backend
        self.channels = moment.F
        self.register_buffer("coefficients", coefficients)
        self.register_buffer("scale", moment.inv_sqrt_num_average_neigh.clone())
        self.op = moment.tp.op
        self.cutoff = cutoff

    def train(self, mode=True):
        if mode:
            raise ValueError("Frozen lookup supports inference only")

        return super().train(False)

    def forward(self, edge_idx, atom_feats, distances, harmonics, reciprocal=None):
        # Beyond cutoff the basis input to the MLP is identically zero.
        distances = distances.clamp(max=self.cutoff)
        rows = reciprocal.weight_rows if reciprocal is not None else None
        if self.backend != "triton":
            q = distances * (len(self.coefficients) / self.cutoff)
            weights = _interpolate_cubic(q, self.coefficients).unflatten(
                -1, (1, -1, self.channels)
            )

            return (
                self.op(
                    atom_feats,
                    harmonics,
                    weights,
                    edge_idx[1],
                    edge_idx[0],
                    atom_feats.shape[0],
                    weight_rows=rows,
                )
                * self.scale
            )
        from carnet.backends.kernels._frozen_triton import Message

        x = atom_feats[:, 0]
        if rows is None:
            rows = torch.arange(distances.shape[0], device=x.device)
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
            else rows.for_kernel(len(edge_idx[0]), len(distances), distances.device),
            table,
            self.cutoff,
        )
        return out[:, None] * self.scale


def _interpolate_cubic(q, coefficients):
    cell = q.long().clamp(0, len(coefficients) - 1)
    h = (q - cell)[:, None]
    a, b, c, d = coefficients[cell].unbind(dim=1)

    return a + h * (b + h * (c + h * d))


def _require_float32(state):
    for name, tensor in state.items():
        if tensor.is_floating_point() and tensor.dtype != torch.float32:
            raise ValueError(
                f"Frozen inference requires float32 weights; {name} has {tensor.dtype}"
            )
