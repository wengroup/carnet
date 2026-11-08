"""Tensorial heads: compact irreducible outputs and physical tensors.

A physical rank-n target T with an intrinsic symmetry reduces to channels
(l, p): an ICT of weight l for each multiplicity p. natto composes the
extraction A_lp and embedding B_lp with the compact maps once, so

    q_lp = S_l A_lp T,        T = sum_lp B_lp U_l q_lp,

and no full 3^l intermediate is formed. The Frobenius product of targets is
metric weighted in these coordinates, <T, T'> = sum_l sum_pq g_pq q_lp^T G_l q'_lq,
with g the channel Gram matrix and G_l the compact metric; channel and
component metrics are separate.

Every channel of a target has the Z2 character of the target itself, because
extraction is linear: a polar rank-3 tensor is inversion-odd in all its channels,
and the antisymmetric part of a polar rank-2 tensor is an inversion-even vector.
The sector of a feature is its Z2 parity, for every weight, so the character of
the target selects one sector for the whole head.
"""

import numpy as np
import torch
from natto import compact as natto_compact
from natto import get_gram_matrices
from torch import Tensor, nn

from carnet.compact.normalize import LayerNorm
from carnet.compact.operators import ExactBuffers, metric, rank_slice, width
from carnet.model.readout import _AtomicScalar
from carnet.module.linear import LinearMap

#: Character of a target under a Z2 operation, in the order of its sector bit
CHARACTERS = ("even", "odd")


class TensorMap(ExactBuffers):
    """Compact extraction and embedding of one physical tensor space.

    Args:
        n: Rank of the physical tensor.
        symmetry: Intrinsic symmetry, as for ``natto.get_reduction``, e.g.
            ``"ij=ji"`` or ``"ijkl=jikl=klij"``.
        basis: ``dual`` or ``orthonormal`` channels, as in natto.
        axial: The tensor is axial, so inversion gives it the factor (-1)^(n + 1)
            and not the (-1)^n of a polar tensor.
        time_reversal: Character of the tensor under time reversal, ``even`` or
            ``odd``.

    Attributes:
        signature: ``{l: n_l}``, the number of channels of each weight, in the
            form :class:`AtomicTensor` takes as ``output_signature``.
        inversion: Character of the tensor under inversion, ``even`` or ``odd``.
        time_reversal: Character of the tensor under time reversal.
    """

    def __init__(
        self,
        n: int,
        symmetry: str | None = None,
        basis: str = "dual",
        axial: bool = False,
        time_reversal: str = "even",
    ):
        super().__init__()
        _check_character("time_reversal", time_reversal)
        self.n = n
        self.inversion = CHARACTERS[(n + axial) % 2]
        self.time_reversal = time_reversal
        extraction = natto_compact.get_compact_extraction(n, symmetry, basis)
        embedding = natto_compact.get_compact_embedding(n, symmetry, basis)
        self.keys = sorted(extraction)
        self.signature = {}
        for l, _ in self.keys:
            self.signature[l] = self.signature.get(l, 0) + 1

        for l in self.signature:
            ps = [p for ll, p in self.keys if ll == l]
            A = np.stack([extraction[l, p].numpy().reshape(2 * l + 1, -1) for p in ps])
            B = np.stack([embedding[l, p].numpy().reshape(-1, 2 * l + 1) for p in ps])
            self.register_exact(f"A_{l}", A)
            self.register_exact(f"B_{l}", B)
            if basis == "orthonormal":
                g = np.eye(len(ps))
            else:
                gram = get_gram_matrices(n, ell=l, symmetry=symmetry)[l]
                g = np.array([[float(v) for v in row] for row in gram])
            # (n_l (2l+1))^2, the target metric
            self.register_exact(f"M_{l}", np.kron(g, metric(l)))

    def extract(self, T: Tensor) -> dict[int, Tensor]:
        """Physical tensor (..., 3, ..., 3) to ``{l: (..., n_l, 2l + 1)}``."""
        flat = T.reshape(T.shape[: T.ndim - self.n] + (-1,))
        return {
            l: torch.einsum("pjt, ...t -> ...pj", self.exact(f"A_{l}", T), flat)
            for l in self.signature
        }

    def embed(self, q: dict[int, Tensor]) -> Tensor:
        """``{l: (..., n_l, 2l + 1)}`` to the physical tensor (..., 3, ..., 3)."""
        out = sum(
            torch.einsum("ptj, ...pj -> ...t", self.exact(f"B_{l}", x), x)
            for l, x in q.items()
        )
        return out.reshape(out.shape[:-1] + (3,) * self.n)

    def inner(self, q: dict[int, Tensor], r: dict[int, Tensor]) -> Tensor:
        """Frobenius product of the physical tensors of q and r, from compact ones."""
        total = 0
        for l, x in q.items():
            M = self.exact(f"M_{l}", x)
            a = x.flatten(-2)
            b = r[l].flatten(-2)
            total = total + ((a @ M) * b).sum(dim=-1)
        return total


class AtomicTensor(nn.Module):
    """Per-atom irreducible outputs from compact features of every layer.

    The compact counterpart of :class:`carnet.model.readout.AtomicTensor`: a linear
    channel map per layer, summed, with an optional metric-correct layer norm on the
    last layer. The character of the target selects the sector the outputs are read
    from. Even scalars go through the MLP head of the full-array model, and may carry
    a bias per species. Odd scalars are linear, because a nonlinearity or a bias
    would break their sign change.

    The output signature of a physical tensor is ``TensorMap.signature``, and
    :meth:`TensorMap.embed` turns the outputs into that tensor::

        tm = TensorMap(2, "ij=ji")
        head = AtomicTensor(
            num_layers,
            F,
            tm.signature,
            z2_sym_mode="parity",
            inversion=tm.inversion,
            time_reversal=tm.time_reversal,
        )
        T = tm.embed(head(feats))

    A target the backbone cannot represent raises ``ValueError`` when the head is
    built. Without parity sectors, inversion is only a symmetry of a backbone with
    polar paths, so it is ignored unless ``polar_only`` is set.

    A backbone whose layers do not all reach the same weight (``final_output_max_L``
    above ``feature_max_L``) passes its ``layer_max_L``: each output then sums over the
    layers holding its weight.

    Args:
        num_layers: Number of feature tensors passed in.
        in_features: Channels F.
        output_signature: ``{l: n_l}``.
        z2_sym_mode: The mode of the backbone, as in :class:`carnet.compact.model.Backbone`.
        inversion: Character of the target under inversion, ``even`` or ``odd``.
        time_reversal: Character of the target under time reversal, ``even`` or
            ``odd``.
        polar_only: The backbone was built with ``tp_path_polar_only``, so a feature
            of weight l has inversion character (-1)^l, or (-1)^(l + t) in sector t
            of the ``time_reversal`` mode, whose moment harmonics are labeled polar.
        layer_max_L: Maximum weight of the features of each layer, as in
            :attr:`carnet.compact.model.Backbone.layer_max_L`. By default every layer
            holds every output weight.
        hidden_features: Hidden layers of the MLP of even scalars, as in
            :class:`carnet.model.readout.AtomicTensor`.
        element_bias: Add a learned bias per species to even scalars. Then
            ``num_atom_types`` is required, and ``atom_type`` in :meth:`forward`.
        num_atom_types: Number of species.
        use_layer_norm: Normalize the last layer's features.
        normalization: Passed to :class:`carnet.compact.normalize.LayerNorm`.

    Raises:
        ValueError: If the target cannot be represented by the backbone.
    """

    def __init__(
        self,
        num_layers: int,
        in_features: int,
        output_signature: dict[int, int],
        *,
        z2_sym_mode: str,
        inversion: str,
        time_reversal: str,
        polar_only: bool = False,
        layer_max_L: list[int] | None = None,
        hidden_features: list[int] | int = 1,
        element_bias: bool = False,
        num_atom_types: int | None = None,
        use_layer_norm: bool = True,
        normalization: str = "component",
    ):
        super().__init__()
        self.sector = _target_sector(
            z2_sym_mode, inversion, time_reversal, output_signature, polar_only
        )
        if element_bias and num_atom_types is None:
            raise ValueError("element_bias needs num_atom_types.")
        L = max(output_signature)
        if layer_max_L is None:
            layer_max_L = [L] * num_layers
        if len(layer_max_L) != num_layers:
            raise ValueError(
                f"layer_max_L has {len(layer_max_L)} entries for {num_layers} layers."
            )
        missing = sorted(l for l in output_signature if l > max(layer_max_L))
        if missing:
            raise ValueError(
                f"No layer holds the output weights {missing}: "
                f"layer_max_L is {layer_max_L}."
            )
        self.output_signature = dict(output_signature)
        self.layer_max_L = list(layer_max_L)
        self.mlp_scalar = 0 in output_signature and self.sector == 0
        self.layer_norm = (
            LayerNorm(in_features, min(L, layer_max_L[-1]), normalization=normalization)
            if use_layer_norm
            else None
        )
        self.kernel = nn.ModuleDict()
        for l, n in output_signature.items():
            if l == 0 and self.mlp_scalar:
                self.kernel[str(l)] = _AtomicScalar(
                    num_layers,
                    in_features,
                    hidden_features,
                    n,
                    num_atom_types,
                    element_bias=element_bias,
                )
            else:
                # keyed by layer, and only for the layers holding this weight
                self.kernel[str(l)] = nn.ModuleDict(
                    {
                        str(i): LinearMap(in_features, n)
                        for i, max_l in enumerate(layer_max_L)
                        if l <= max_l
                    }
                )

    def forward(
        self, atom_feats: list[Tensor], atom_type: Tensor | None = None
    ) -> dict[int, Tensor]:
        """
        Args:
            atom_feats: One (Na, Nz, F, W) tensor per layer.
            atom_type: Species of each atom, for ``element_bias``. Shape (Na,).

        Returns:
            ``{l: (Na, n_l, 2l + 1)}`` from the sector of the target.
        """
        feats = list(atom_feats)
        for i, (x, max_l) in enumerate(zip(feats, self.layer_max_L)):
            needed = min(max_l, max(self.output_signature))
            if x.shape[-1] < width(needed):
                raise ValueError(
                    f"Layer {i} has features of width {x.shape[-1]} but the head "
                    f"reads weight {needed} from it: set layer_max_L to the weights "
                    "the backbone produces."
                )
        if self.layer_norm is not None:
            feats[-1] = self.layer_norm(feats[-1])
        feats = [x[:, self.sector] for x in feats]  # (Na, F, W)

        out = {}
        for l in self.output_signature:
            data = [x[..., rank_slice(l)] for x in feats]
            kernel = self.kernel[str(l)]
            if l == 0 and self.mlp_scalar:
                out[l] = kernel(data, atom_type)
            else:
                out[l] = sum(fn(data[int(i)]) for i, fn in kernel.items())

        return out


def _check_character(name: str, character: str) -> None:
    if character not in CHARACTERS:
        raise ValueError(f"{name} must be one of {CHARACTERS}; got {character!r}")


def _target_sector(
    z2_sym_mode: str,
    inversion: str,
    time_reversal: str,
    signature: dict[int, int],
    polar_only: bool,
) -> int:
    """The sector that holds a target, after checking the backbone can represent it."""
    _check_character("inversion", inversion)
    _check_character("time_reversal", time_reversal)
    inversion_bit = CHARACTERS.index(inversion)
    time_bit = CHARACTERS.index(time_reversal)

    if z2_sym_mode in ("none", "parity"):
        if time_bit:
            raise ValueError(
                f"A time-odd target needs a magnetic backbone; got {z2_sym_mode!r}."
            )
        sector = inversion_bit if z2_sym_mode == "parity" else 0
    elif z2_sym_mode in ("time_reversal", "collinear"):
        sector = time_bit
    else:
        raise ValueError(f"Unknown z2_sym_mode {z2_sym_mode!r}.")

    if polar_only:
        # Moment harmonics are labeled polar, though a moment is axial: in
        # time_reversal mode each factor that flips the sector also flips the label,
        # so a feature of weight l in sector t has inversion bit (l + t) mod 2. The
        # rank-0 carriers of collinear mode change no weight, which leaves l mod 2.
        offset = time_bit if z2_sym_mode == "time_reversal" else 0
        wrong = sorted(l for l in signature if (l + offset) % 2 != inversion_bit)
        if wrong:
            raise ValueError(
                f"An inversion-{inversion}, time-{time_reversal} target has channels "
                f"of weights {wrong}, which a polar-only {z2_sym_mode!r} backbone "
                "cannot produce: see the polar_only argument of AtomicTensor."
            )

    return sector
