"""Hyper moment constructed as the tensor product of multiple atomic moments."""

from torch import Tensor, nn

from carnet.module.linear import SlicedLinearCombination, SlicedLinearCombination2
from carnet.module.rank_defaults import (
    get_hyper_moment_iteration_ranks,
    resolve_hyper_moment_rank_default,
)

from .product import TensorProduct


class HyperMoment(nn.Module):
    r"""
    Self tensor product of atomic moment feature tensor:

    $H = x_L \otimes x_L \otimes ... \otimes x_L$

    where $L$ is the max rank of the atomic moment feature tensor, consisting of
    natural tensors of rank 0, 1, 2, ..., and up to $L$.

    The number of $x_L$ used in the tensor product is denoted as the correlation degree
    of the hyper moment feature tensor. The hyper moment feature tensor are created
    for degree 1, 2, ..., and up max degree:
    H^1, H^2, ..., H^{max_degree}.

    For each H_i, only natural tensors of rank up to L are kept, and the ones of rank
    higher than L are discarded.

    Natural tensors of the same rank l from different H_i are linearly combined to
    generate the final hyper moment feature tensor, i.e.:
    H = \sum_d w_d H^d

    Args:
        F: Channel dimension.
        atomic_moment_max_L: Max rank of the atomic moment feature tensor M.
        hyper_moment_max_L: Max rank for the intermediate recursion tensors
            H^2, ..., H^{max_degree - 1} (not the final output). If None, set to
            atomic_moment_max_L.
        out_max_L: Max rank for the final output hyper moment feature tensor.
            If None, set to atomic_moment_max_L.
        max_degree: Max correlation degree of the hyper moment feature tensor.
        tp_path_mode: Path-selection strategy for the tensor products.
        tp_path_polar_only: Restrict coupling paths to polar-only.
        level: Maximum level when tp_path_mode="level".
        Nz: Z2 sector count. 1 for z2_sym_mode="none", 2 for parity/time_reversal.
        num_atom_types: Number of species. Required when a weight mode is
            "species_full", and otherwise unused.
        hyper_path_weight_mode: Species dependence of the path-combination
            weights W_p inside each tensor product. "species_none" (shared) or
            "species_full" (per-species).
        hyper_degree_weight_mode: Species dependence of the degree-combination
            weights W_l^v in H = sum_d w_d H^d. "species_none" (shared) or
            "species_full" (per-species).
    """

    def __init__(
        self,
        F: int,
        atomic_moment_max_L: int,
        hyper_moment_max_L: int | None = None,
        out_max_L: int | None = None,
        max_degree: int = 3,
        tp_path_mode: str = "lite",
        tp_path_polar_only: bool = False,
        level: int = None,
        Nz: int = 1,
        num_atom_types: int | None = None,
        hyper_path_weight_mode: str = "species_none",
        hyper_degree_weight_mode: str = "species_none",
    ):
        super().__init__()

        _check_hyper_weight_mode(hyper_path_weight_mode, "hyper_path_weight_mode")
        _check_hyper_weight_mode(hyper_degree_weight_mode, "hyper_degree_weight_mode")
        if (
            hyper_path_weight_mode == "species_full"
            or hyper_degree_weight_mode == "species_full"
        ) and num_atom_types is None:
            raise ValueError(
                "num_atom_types is required when HyperMoment uses species_full "
                "path or degree weights."
            )

        self.num_atom_types = num_atom_types
        self.hyper_path_weight_mode = hyper_path_weight_mode
        self.hyper_degree_weight_mode = hyper_degree_weight_mode

        hyper_moment_max_L, out_max_L = resolve_hyper_moment_rank_default(
            atomic_moment_max_L, hyper_moment_max_L, out_max_L
        )

        self.F = F
        self.atomic_moment_max_L = atomic_moment_max_L
        self.hyper_moment_max_L = hyper_moment_max_L
        self.out_max_L = out_max_L
        self.max_degree = max_degree
        self.tp_path_mode = tp_path_mode

        # Iterative tensor products to evaluate H^1, H^2, ..., H^{max_degree}:
        # H^1 = M and H^v = H^{v-1} \otimes M. The rank of each product is planned
        # by get_hyper_moment_iteration_ranks (requested ranks clamped to the rank
        # ceiling); here we just build one TensorProduct per spec.
        self.tp = nn.ModuleList()
        iteration_ranks = get_hyper_moment_iteration_ranks(
            atomic_moment_max_L, hyper_moment_max_L, out_max_L, max_degree
        )
        for i in range(1, max_degree):
            L1, L2, L3 = iteration_ranks[i - 1]
            self.tp.append(
                TensorProduct(
                    F,
                    L1,
                    L2,
                    L3,
                    Nz=Nz,
                    normalize="unity",
                    path_mode=tp_path_mode,
                    path_polar_only=tp_path_polar_only,
                    level=level,
                    num_atom_types=num_atom_types,
                    path_weight_mode=self.hyper_path_weight_mode,
                )
            )

        # Linear combination of different degree
        # H = \sum_d w_d H^d
        degree_slice_sizes = [3**l for l in range(self.out_max_L + 1)]
        if max_degree <= 1:
            self.register_buffer("linear_degree", None)
        elif self.hyper_degree_weight_mode == "species_full":
            self.linear_degree = SlicedLinearCombination2(
                max_degree, F, degree_slice_sizes, num_atom_types
            )
        else:
            self.linear_degree = SlicedLinearCombination(
                max_degree, F, degree_slice_sizes
            )

        # Precompute the number of tensor components to keep in the output
        self.size = int((3 ** (self.out_max_L + 1) - 1) // 2)

    def forward(self, x: Tensor, atom_type: Tensor) -> Tensor:
        """
        Args:
            x: Atomic moment tensors. Shape (..., Nz, F, T), where Nz is the
                Z2 symmetry sector dim, F is the number of features,
                and T=(3**(atomic_moment_max_L+1)-1)/2 is the tensor dim.
            atom_type: Consecutive species indices. Shape (n_atoms,). Required
                (pass it even in "species_none" mode, where it is ignored);
                this keeps the species-full path from silently mis-indexing a
                missing ``atom_type``.

        Returns:
            Hyper moments. Shape (n_atoms, Nz, F, T'), where T' is the number of tensor
            components, determined by out_max_L.
        """
        assert x.shape[-1] == (3 ** (self.atomic_moment_max_L + 1) - 1) // 2, (
            "Invalid input shape."
        )

        # Essentially, there is no hyper moment if max_degree is 1 or less.
        if self.max_degree <= 1:
            return x[..., : self.size]

        # # Shape of each element is (..., F, T'), where T' is the size above
        # out_H = [x[..., :self.size]]
        #
        # H_tmp = x
        # for fn in self.tp:
        #     product = fn(H_tmp, x)
        #     H_tmp = product
        #     out_H.append(product[..., :self.size])
        #
        # out_H = torch.stack(out_H, dim=-3)  # (..., max_degree, F, T')
        # H = self.linear_degree(out_H)  # (..., F, T')
        #
        # return H

        # Below is an equivalent but more memory efficient implementation. out_H takes
        # up a lot of memory when max_degree is large.

        # Degree d=1 contribution
        H_final = self._get_degree_weights(1, atom_type) * x[..., : self.size]

        H_tmp = x
        for d in range(2, self.max_degree + 1):
            H_tmp = self.tp[d - 2](H_tmp, x, atom_type)
            current_H = H_tmp[..., : self.size]

            # Weights for degree d
            w_d = self._get_degree_weights(d, atom_type)

            # broadcast-multiply against current_H (..., Nz, F, T')
            H_final += w_d * current_H

        return H_final

    def _get_degree_weights(self, d: int, atom_type: Tensor) -> Tensor:
        """Extract the degree-``d`` combination weights, broadcast over ``T'``.

        ``linear_degree`` combines over the degree dimension, so correlation
        degree ``d`` corresponds to input index ``d - 1``.

        Args:
            d: Correlation degree (1-based index).
            atom_type: Consecutive species indices. Used only in "species_full"
                mode; ignored in "species_none" mode.

        Returns:
            In "species_none" mode: shape ``(F, T')`` (same weights for every
            atom), which broadcasts against the moment tensor ``(..., Nz, F, T')``.
            In "species_full" mode: shape ``(N, 1, F, T')`` (per-atom weights),
            where the inserted singleton broadcasts over the Nz sector axis.
        """
        # weights_for_index returns the weight in its natural gathered layout:
        #   species_none: (T', F)        species_full: (N, T', F)
        w = self.linear_degree.weights_for_index(d - 1, atom_type)
        w = w.transpose(-1, -2)  # (F, T') or (N, F, T')

        if self.hyper_degree_weight_mode == "species_full":
            # Insert the Nz axis so (N, F, T') -> (N, 1, F, T') broadcasts over
            # the Z2 sector dim of the moment tensor (N, Nz, F, T').
            w = w.unsqueeze(-3)

        return w


def _check_hyper_weight_mode(mode: str, name: str):
    """Validate a HyperMoment species-weight mode."""
    if mode not in ("species_none", "species_full"):
        raise ValueError(
            f"{name} must be 'species_none' or 'species_full'. Got {mode!r}."
        )
