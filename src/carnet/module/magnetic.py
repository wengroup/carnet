"""Edge TPs of the magnetic modes, on compact features.

``time_reversal`` features have Nz = 2 time-reversal sectors and use the
harmonics of the magnetic moment direction as a second geometric input;
``collinear`` features also have Nz = 2 and multiply channel-wise by the
rank-0 carriers 1 (time-even) and m / m0 (time-odd). Both follow :mod:`carnet.legacy.atomic_moment` operation for
operation, with the same parameter names, so the full-array modules are the
oracle. The magnetic moment harmonics are labeled polar on purpose
(``l2_even=False``); see the parity note in ``carnet.legacy.atomic_moment``.
"""

import torch
from natto.ops import ExactBuffers
from torch import Tensor, nn

from carnet.backends.kernels._collinear import mix_by_rank
from carnet.backends.kernels._silu import radial_activation
from carnet.module.mlp import MLP
from carnet.module.product import (
    TensorProductWeighted1,
    TensorProductWeighted2,
    TensorProductWeighted3,
)
from carnet.module.scatter import scatter


def _hidden(F: int, layers: list[int] | int) -> list[int]:
    return [F] * layers if isinstance(layers, int) else layers


def _paths(tp) -> int:
    return sum(len(v) for v in tp.paths.values())


class _TPMagmom(nn.Module):
    """Per-atom TP of Nz = 2 features with magnetic moment harmonics."""

    def __init__(
        self,
        F,
        L_in,
        L_mag,
        L_out,
        radial_output_dim,
        radial_mlp_hidden_layers=2,
        tp_path_mode="lite",
        tp_path_polar_only=False,
        level=None,
        strategy="dense",
        backend="torch",
        radial_silu="torch",
    ):
        super().__init__()
        self.F = F
        self.tp = TensorProductWeighted2(
            F,
            L_in,
            L_mag,
            L_out,
            path_mode=tp_path_mode,
            path_polar_only=tp_path_polar_only,
            l2_even=False,
            level=level,
            strategy="fused" if strategy == "sparse" else "dense",
            backend=backend if strategy == "sparse" else "torch",
        )
        self.n_paths = _paths(self.tp)
        self.radial_mlp = MLP(
            in_features=radial_output_dim,
            out_features=F * self.n_paths,
            hidden_features=_hidden(F, radial_mlp_hidden_layers),
            activation=radial_activation(radial_silu),
            out_activation=False,
        )

    def forward(self, feats: Tensor, harmonics: Tensor, radial: Tensor) -> Tensor:
        R = self.radial_mlp(radial).view(-1, self.n_paths, self.F)
        return self.tp(feats, harmonics, R)


class _TPMagmomEdge(nn.Module):
    """Per-edge TP of Nz = 1 features with the sender's moment harmonics."""

    def __init__(
        self,
        F,
        L_in,
        L_mag,
        L_out,
        radial_output_dim,
        radial_mlp_hidden_layers=2,
        tp_path_mode="lite",
        tp_path_polar_only=False,
        level=None,
        indexed=False,
        backend="torch",
        radial_silu="torch",
    ):
        super().__init__()
        self.indexed = indexed
        self.F = F
        self.tp = TensorProductWeighted3(
            F,
            L_in,
            L_mag,
            L_out,
            path_mode=tp_path_mode,
            path_polar_only=tp_path_polar_only,
            l2_even=False,
            level=level,
            strategy="fused" if indexed else "dense",
            backend=backend if indexed else "torch",
        )
        self.n_paths = _paths(self.tp)
        self.radial_mlp = MLP(
            in_features=radial_output_dim,
            out_features=F * self.n_paths,
            hidden_features=_hidden(F, radial_mlp_hidden_layers),
            activation=radial_activation(radial_silu),
            out_activation=False,
        )

    def forward(self, feats, harmonics, radial, j_idx, i_idx):
        R = self.radial_mlp(radial).view(-1, self.n_paths, self.F)
        if self.indexed:
            return self.tp.op.edge.indexed_product(
                feats,
                harmonics,
                self.tp.prepare_weights(R),
                i_idx,
                radial.shape[0],
                y_rows=j_idx,
                weight_rows=j_idx,
            )
        edge = self.tp(feats, harmonics[j_idx], R[j_idx])

        return scatter(edge, i_idx, reduce="sum", dim=0, dim_size=radial.shape[0])


class AtomicMomentMagneticFirst(ExactBuffers):
    """First time_reversal layer: [(s_j (x) h(r_ij)) (x) h(m_j)] (x) h(m_i)."""

    def __init__(
        self,
        F,
        L1,
        L2,
        L3,
        num_average_neigh,
        radial_output_dim,
        m_radial_output_dim,
        radial_mlp_hidden_layers=2,
        m_radial_mlp_hidden_layers=2,
        tp_path_mode="lite",
        tp_path_polar_only=False,
        level=None,
        edge_strategy="dense",
        backend="torch",
        path_weight_mode=None,
        moment_tp_strategy="dense",
        indexed_sender_moment=False,
        tiled_first_layer=False,
        radial_silu="torch",
    ):
        super().__init__()
        if tiled_first_layer and (
            edge_strategy != "fused" or backend not in ("triton", "tilelang")
        ):
            raise ValueError(
                "tiled_first_layer requires fused edges and Triton or TileLang"
            )
        self.tiled_first_layer = tiled_first_layer
        if L1 != 0:
            raise ValueError(f"the first magnetic layer needs L1 = 0, got {L1}")
        self.F = F
        self.path_weight_mode = (
            "original" if path_weight_mode is None else path_weight_mode
        )
        self.tp_pos = TensorProductWeighted1(
            F,
            0,
            L2,
            L3,
            path_mode=tp_path_mode,
            path_polar_only=tp_path_polar_only,
            level=level,
            strategy=edge_strategy,
            backend=backend,
        )
        self._n_paths_pos = _paths(self.tp_pos)
        self.pos_radial_mlp = MLP(
            in_features=radial_output_dim,
            out_features=F * self._n_paths_pos,
            hidden_features=_hidden(F, radial_mlp_hidden_layers),
            activation=radial_activation(radial_silu),
            out_activation=False,
            bias=False,
        )
        common = dict(
            F=F,
            L_mag=L2,
            L_out=L3,
            radial_output_dim=m_radial_output_dim,
            radial_mlp_hidden_layers=m_radial_mlp_hidden_layers,
            radial_silu=radial_silu,
            tp_path_mode=tp_path_mode,
            tp_path_polar_only=tp_path_polar_only,
            level=level,
        )
        L_pos_out = max(self.tp_pos.L3) if self.tp_pos.L3 else 0
        self.tp_mag_edge = _TPMagmomEdge(
            L_in=L_pos_out,
            indexed=indexed_sender_moment or tiled_first_layer,
            backend=backend,
            **common,
        )
        self.tp_mag_post = _TPMagmom(
            L_in=L3, strategy=moment_tp_strategy, backend=backend, **common
        )
        self.register_exact("inv_sqrt_num_average_neigh", 1.0 / num_average_neigh**0.5)

    def forward(
        self,
        edge_idx,
        atom_feats,
        radial_basis,
        harmonics,
        magmom_harmonics,
        magmom_radial,
        reciprocal=None,
    ):
        i_idx, j_idx = edge_idx[0], edge_idx[1]
        W = self.tp_pos.spatial_weights(
            self.pos_radial_mlp, radial_basis, self.path_weight_mode
        )
        if self.tiled_first_layer:
            from carnet.backends.kernels._magnetic_pair import tiled_pair

            moment = self.tp_mag_edge
            radial = moment.radial_mlp(magmom_radial).reshape(
                len(atom_feats), moment.n_paths, self.F
            )
            M = tiled_pair(
                self.tp_pos.op.edge.plan,
                moment.tp.op.edge.plan,
                edge_idx,
                atom_feats[:, 0],
                harmonics,
                W,
                magmom_harmonics,
                moment.tp.prepare_weights(radial),
                reciprocal,
            )
        else:
            sender = atom_feats[:, 0:1]
            if reciprocal is None:
                edge = self.tp_pos.op.edge(sender[j_idx], harmonics, W)
            else:
                rows = reciprocal.weight_rows.for_kernel(len(i_idx), len(W), W.device)
                product = self.tp_pos.op.edge
                if product.supports_indexed_product:
                    # Keep directed outputs for the sender-moment TP, sharing only weights.
                    edge = product.indexed_product(
                        sender,
                        harmonics,
                        W,
                        None,
                        len(i_idx),
                        x_rows=j_idx,
                        weight_rows=rows,
                    )
                else:
                    edge = product(sender[j_idx], harmonics, W.index_select(0, rows))
            M = self.tp_mag_edge(edge, magmom_harmonics, magmom_radial, j_idx, i_idx)
        M = M * self.inv_sqrt_num_average_neigh
        return self.tp_mag_post(M, magmom_harmonics, magmom_radial)


class AtomicMomentMagnetic(ExactBuffers):
    """Later time_reversal layers: [(x_j (x) h(m_j)) (x) h(r_ij)] (x) h(m_i)."""

    def __init__(
        self,
        F,
        L1,
        L2,
        L3,
        num_average_neigh,
        radial_output_dim,
        m_radial_output_dim,
        radial_mlp_hidden_layers=2,
        m_radial_mlp_hidden_layers=2,
        tp_path_mode="lite",
        tp_path_polar_only=False,
        level=None,
        edge_strategy="dense",
        backend="torch",
        path_weight_mode=None,
        moment_tp_strategy="dense",
        radial_silu="torch",
    ):
        super().__init__()
        self.F = F
        self.path_weight_mode = (
            "original" if path_weight_mode is None else path_weight_mode
        )
        self.tp_pos = TensorProductWeighted1(
            F,
            L3,
            L2,
            L3,
            path_mode=tp_path_mode,
            path_polar_only=tp_path_polar_only,
            level=level,
            strategy=edge_strategy,
            backend=backend,
        )
        self._n_paths_pos = _paths(self.tp_pos)
        self.pos_radial_mlp = MLP(
            in_features=radial_output_dim,
            out_features=F * self._n_paths_pos,
            hidden_features=_hidden(F, radial_mlp_hidden_layers),
            activation=radial_activation(radial_silu),
            out_activation=False,
            bias=False,
        )
        common = dict(
            F=F,
            L_mag=L2,
            L_out=L3,
            radial_output_dim=m_radial_output_dim,
            radial_mlp_hidden_layers=m_radial_mlp_hidden_layers,
            radial_silu=radial_silu,
            tp_path_mode=tp_path_mode,
            tp_path_polar_only=tp_path_polar_only,
            level=level,
        )
        self.tp_mag_pre = _TPMagmom(
            L_in=L1, strategy=moment_tp_strategy, backend=backend, **common
        )
        self.tp_mag_post = _TPMagmom(
            L_in=L3, strategy=moment_tp_strategy, backend=backend, **common
        )
        self.register_exact("inv_sqrt_num_average_neigh", 1.0 / num_average_neigh**0.5)

    def forward(
        self,
        edge_idx,
        atom_feats,
        radial_basis,
        harmonics,
        magmom_harmonics,
        magmom_radial,
        reciprocal=None,
    ):
        i_idx, j_idx = edge_idx[0], edge_idx[1]
        W = self.tp_pos.spatial_weights(
            self.pos_radial_mlp, radial_basis, self.path_weight_mode
        )
        pre = self.tp_mag_pre(atom_feats, magmom_harmonics, magmom_radial)
        M = self.tp_pos.op(
            pre,
            harmonics,
            W,
            j_idx,
            i_idx,
            atom_feats.shape[0],
            weight_rows=reciprocal.weight_rows if reciprocal is not None else None,
        )
        M = M * self.inv_sqrt_num_average_neigh
        return self.tp_mag_post(M, magmom_harmonics, magmom_radial)


class _MagmomProductCollinear(nn.Module):
    """Per-atom product of Nz = 2 features with the rank-0 collinear carriers.

    For weight l and sector s,
    ``out[s] = K[s, +] S[+, l] x[s] + K[1 - s, -] S[-, l] (m / m0) x[1 - s]``:
    the even carrier 1 keeps the sector and the odd carrier m / m0 swaps it.
    ``S`` is an MLP of the time-even basis, ``K`` a learnable constant.
    """

    def __init__(
        self,
        F,
        ranks,
        radial_output_dim,
        radial_mlp_hidden_layers=2,
        mixing=None,
        backend="torch",
        radial_silu="torch",
    ):
        super().__init__()
        self.F = F
        self.inherit_backend = mixing is None
        mixing = backend if self.inherit_backend else mixing
        if mixing not in ("torch", "triton", "tilelang"):
            raise ValueError(f"Unsupported collinear mixing backend {mixing!r}")
        self.mixing = mixing
        self.contiguous_ranks = tuple(ranks) == tuple(range(len(ranks)))
        self.num_ranks = len(ranks)
        self.radial_mlp = MLP(
            in_features=radial_output_dim,
            out_features=2 * self.num_ranks * F,
            hidden_features=_hidden(F, radial_mlp_hidden_layers),
            activation=radial_activation(radial_silu),
            out_activation=False,
        )
        # kernel[input sector, carrier, rank, channel]
        self.kernel = nn.Parameter(torch.empty(2, 2, self.num_ranks, F))
        nn.init.uniform_(self.kernel, -(2**-0.5), 2**-0.5)
        rank_index = torch.cat(
            [torch.full((2 * l + 1,), i, dtype=torch.long) for i, l in enumerate(ranks)]
        )
        self.register_buffer("rank_index", rank_index, persistent=False)

    def forward(self, x: Tensor, magmom_radial: Tensor, magmom_scaled: Tensor):
        S = self.radial_mlp(magmom_radial).view(-1, 2, self.num_ranks, self.F)
        carrier = torch.stack([torch.ones_like(magmom_scaled), magmom_scaled], dim=-1)
        W = self.kernel * (S * carrier[:, :, None, None])[:, None]
        if self.mixing != "torch" and self.contiguous_ranks:
            if not self.inherit_backend or (
                x.is_cuda and x.dtype == W.dtype == torch.float32
            ):
                return mix_by_rank(x, W, self.mixing)
        W = W.transpose(-1, -2)[..., self.rank_index]  # (N, sector, carrier, F, W)
        return W[:, :, 0] * x + (W[:, :, 1] * x).flip(1)


class AtomicMomentCollinear(ExactBuffers):
    """Collinear mode, Nz = 2: [(x_j (x) Mag_j) (x) h(r_ij)] (x) Mag_i with the
    rank-0 carriers 1 (time-even) and m / m0 (time-odd), so each magnetic
    product is channel-wise and E(r, -m) = E(r, m) exactly."""

    def __init__(
        self,
        F,
        L1,
        L2,
        L3,
        num_average_neigh,
        radial_output_dim,
        m_radial_output_dim,
        radial_mlp_hidden_layers=2,
        m_radial_mlp_hidden_layers=2,
        tp_path_mode="lite",
        tp_path_polar_only=False,
        level=None,
        edge_strategy="dense",
        backend="torch",
        path_weight_mode=None,
        collinear_mixing=None,
        radial_silu="torch",
    ):
        super().__init__()
        self.F = F
        self.path_weight_mode = (
            "original" if path_weight_mode is None else path_weight_mode
        )
        self.tp_pos = TensorProductWeighted1(
            F,
            L1,
            L2,
            L3,
            path_mode=tp_path_mode,
            path_polar_only=tp_path_polar_only,
            level=level,
            strategy=edge_strategy,
            backend=backend,
        )
        self._n_paths_pos = _paths(self.tp_pos)
        self.pos_radial_mlp = MLP(
            in_features=radial_output_dim,
            out_features=F * self._n_paths_pos,
            hidden_features=_hidden(F, radial_mlp_hidden_layers),
            activation=radial_activation(radial_silu),
            out_activation=False,
            bias=False,
        )
        common = dict(
            F=F,
            mixing=collinear_mixing,
            backend=backend,
            radial_output_dim=m_radial_output_dim,
            radial_mlp_hidden_layers=m_radial_mlp_hidden_layers,
            radial_silu=radial_silu,
        )
        self.mag_pre = _MagmomProductCollinear(ranks=list(range(L1 + 1)), **common)
        self.mag_post = _MagmomProductCollinear(ranks=list(self.tp_pos.L3), **common)
        self.register_exact("inv_sqrt_num_average_neigh", 1.0 / num_average_neigh**0.5)

    def forward(
        self,
        edge_idx,
        atom_feats,
        radial_basis,
        harmonics,
        magmom_radial,
        magmom_scaled,
        reciprocal=None,
    ):
        i_idx, j_idx = edge_idx[0], edge_idx[1]
        pre = self.mag_pre(atom_feats, magmom_radial, magmom_scaled)
        W = self.tp_pos.spatial_weights(
            self.pos_radial_mlp, radial_basis, self.path_weight_mode
        )
        M = self.tp_pos.op(
            pre,
            harmonics,
            W,
            j_idx,
            i_idx,
            atom_feats.shape[0],
            weight_rows=reciprocal.weight_rows if reciprocal is not None else None,
        )
        M = M * self.inv_sqrt_num_average_neigh
        return self.mag_post(M, magmom_radial, magmom_scaled)
