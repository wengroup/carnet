r"""Central rank policy for natural-tensor product modules.

Natural tensors obey a simple rank ceiling under tensor products: if operand
``X`` contains ranks up to ``L1`` and operand ``Y`` contains ranks up to ``L2``,
then ``Z = X \otimes Y`` cannot contain ranks higher than ``L1 + L2``. This
module is the home for rank defaulting and constraints, while the corresponding
model/module classes decide when to call each helper.
"""

from carnet import warnings


def resolve_product_rank(x_max_L: int, y_max_L: int, z_max_L: int) -> int:
    r"""Resolve the output max rank of one tensor product ``Z = X \otimes Y``.

    Natural tensors cannot produce product ranks above the sum of the operand
    ranks. If the requested output rank exceeds ``x_max_L + y_max_L``, this
    helper emits a warning and returns the clamped value.

    Args:
        x_max_L: Max rank of the first operand.
        y_max_L: Max rank of the second operand.
        z_max_L: Requested max rank of the output.

    Returns:
        Resolved output max rank, always ``<= x_max_L + y_max_L``.
    """
    max_z_max_L = x_max_L + y_max_L
    if z_max_L <= max_z_max_L:
        return z_max_L

    warnings.warn(
        "Requested tensor-product output rank exceeds the rank ceiling; "
        f"clamping z_max_L from {z_max_L} to {max_z_max_L}."
    )

    return max_z_max_L


def resolve_backbone_rank_default(
    feature_max_L: int, final_output_max_L: int = None
) -> int:
    """Resolve the Backbone final-output rank default.

    Args:
        feature_max_L: Max rank of hidden features propagated between layers.
        final_output_max_L: Max rank emitted by the final Backbone layer. If None,
            set to ``feature_max_L``.

    Returns:
        Resolved final-output max rank.
    """
    return feature_max_L if final_output_max_L is None else final_output_max_L


def resolve_atomic_moment_rank_default(
    feature_max_L: int, polyadics_max_L: int, atomic_moment_max_L: int = None
) -> int:
    r"""Resolve the atomic-moment rank default and validate its constraint.

    The atomic moment ``M = h \otimes X`` (eq. 11) combines atom features (rank up
    to ``feature_max_L``) with edge polyadics (rank up to ``polyadics_max_L``).
    Its rank must not exceed the larger of the two operand ranks, which is also
    its default. For the first layer ``feature_max_L = 0``, so this bound reduces
    to ``polyadics_max_L`` (a scalar feature cannot raise the rank).

    Args:
        feature_max_L: Max rank of the input atom features.
        polyadics_max_L: Max rank of the edge polyadics.
        atomic_moment_max_L: Requested max rank of the atomic moment. If None, set
            to ``max(feature_max_L, polyadics_max_L)``; must not exceed it.

    Returns:
        Resolved atomic-moment max rank.

    Raises:
        ValueError: If ``atomic_moment_max_L > max(feature_max_L, polyadics_max_L)``.
    """
    max_atomic_moment_max_L = max(feature_max_L, polyadics_max_L)
    if atomic_moment_max_L is None:
        atomic_moment_max_L = max_atomic_moment_max_L

    if not atomic_moment_max_L <= max_atomic_moment_max_L:
        raise ValueError(
            "Expect atomic_moment_max_L <= max(feature_max_L, polyadics_max_L), got "
            f"{atomic_moment_max_L} > {max_atomic_moment_max_L}."
        )

    return atomic_moment_max_L


def resolve_hyper_moment_rank_default(
    atomic_moment_max_L: int, hyper_moment_max_L: int = None, out_max_L: int = None
) -> tuple[int, int]:
    """Resolve HyperMoment rank defaults and validate their constraints.

    Args:
        atomic_moment_max_L: Max rank of the input atomic moment ``M``.
        hyper_moment_max_L: Max rank of the *intermediate* recursion tensors
            ``H^2, ..., H^{max_degree - 1}`` (not the final output). If None, set
            to ``atomic_moment_max_L``.
        out_max_L: Max rank of the final HyperMoment output. If None, set to
            ``atomic_moment_max_L``.

    Returns:
        Tuple ``(hyper_moment_max_L, out_max_L)`` with defaults resolved.

    Raises:
        ValueError: If the output rank cannot be sliced from the input or
            intermediate recursion tensors.
    """
    hyper_moment_max_L = (
        atomic_moment_max_L if hyper_moment_max_L is None else hyper_moment_max_L
    )
    out_max_L = atomic_moment_max_L if out_max_L is None else out_max_L

    # HyperMoment.forward sums the per-degree tensors after slicing each to
    # out_max_L components, so every contributing degree must reach out_max_L:
    # the degree-1 term is M (rank atomic_moment_max_L) and the intermediate
    # degrees have rank hyper_moment_max_L. Hence out_max_L must be <= *both*
    # (not just their max), otherwise the slices would not align in the sum.
    if not out_max_L <= atomic_moment_max_L:
        raise ValueError(
            "Expect out_max_L <= atomic_moment_max_L, got "
            f"{out_max_L} > {atomic_moment_max_L}."
        )
    if not out_max_L <= hyper_moment_max_L:
        raise ValueError(
            "Expect out_max_L <= hyper_moment_max_L, got "
            f"{out_max_L} > {hyper_moment_max_L}."
        )

    return hyper_moment_max_L, out_max_L


def get_hyper_moment_iteration_ranks(
    atomic_moment_max_L: int, hyper_moment_max_L: int, out_max_L: int, max_degree: int
) -> list[tuple[int, int, int]]:
    r"""Assign the product ranks of each iteration in the hyper moment recursion.

    The hyper moment is built by the recursion ``H^1 = M`` and
    ``H^v = H^{v-1} \otimes M`` for ``v = 2, ..., max_degree`` (eq. 13 /
    Algorithm 1 in the SI). Each iteration is a tensor product whose first
    operand is the running ``H^{v-1}`` and whose second operand is the atomic
    moment ``M``. The requested output rank is the intermediate
    ``hyper_moment_max_L`` for all but the final iteration, which requests
    ``out_max_L``; every request is clamped to the rank ceiling, and the resolved
    output feeds the next iteration.

    Args:
        atomic_moment_max_L: Max rank of the input atomic moment ``M``.
        hyper_moment_max_L: Max rank of the intermediate recursion tensors.
        out_max_L: Max rank of the final HyperMoment output.
        max_degree: Max correlation degree of the hyper moment.

    Returns:
        One tuple ``(x_max_L, atomic_moment_max_L, z_max_L)`` per iteration,
        for ``v = 2`` to ``max_degree``. Empty when ``max_degree <= 1``.
    """
    specs = []
    prev_L = atomic_moment_max_L
    for d in range(2, max_degree + 1):
        requested = out_max_L if d == max_degree else hyper_moment_max_L
        product_max_L = resolve_product_rank(prev_L, atomic_moment_max_L, requested)
        specs.append((prev_L, atomic_moment_max_L, product_max_L))
        prev_L = product_max_L

    return specs


def check_rank(L1: int, L2: int, L3: int | list[int] | None) -> list[int]:
    """Helper function to get valid l3.

    Convert all values to a tuple of l3 for the give L1, L2, and L3.
    """

    if isinstance(L3, int):
        if not 0 <= L3 <= L1 + L2:
            raise ValueError(f"Invalid L3: {L3}. Must be in [0, L1 + L2].")
        L3 = range(L3 + 1)
    elif isinstance(L3, (tuple, list)):
        allowed = set(range(L1 + L2 + 1))
        if not set(L3).issubset(allowed):
            raise ValueError(
                f"Invalid L3: {L3}. For L1={L1} and L2={L2}, allowed values are "
                f"{allowed}."
            )
    elif L3 is None:
        L3 = range(max(L1, L2) + 1)
    else:
        raise ValueError(f"Invalid L3: {L3}. Must be int, tuple, list, or None.")

    return sorted(L3)
