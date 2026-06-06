"""Tests for the central rank-policy helpers in `carnet.module.rank_defaults`."""

import pytest

from carnet.module.rank_defaults import (
    get_hyper_moment_iteration_ranks,
    resolve_atomic_moment_rank_default,
    resolve_hyper_moment_rank_default,
    resolve_product_rank,
)


def test_resolve_product_rank_clamps_to_ceiling():
    """A requested product rank above x_max_L + y_max_L is clamped (with warning)."""
    # Within the ceiling, the requested rank is kept.
    assert resolve_product_rank(1, 3, 3) == 3
    # Above the ceiling, it is clamped to x_max_L + y_max_L with a warning.
    with pytest.warns(UserWarning):
        assert resolve_product_rank(0, 3, 5) == 3
    with pytest.warns(UserWarning):
        assert resolve_product_rank(1, 1, 4) == 2


def test_resolve_atomic_moment_rank_default():
    """Atomic-moment rank defaults to max(feature, polyadics); explicit value kept."""
    assert resolve_atomic_moment_rank_default(1, 3) == 3
    assert resolve_atomic_moment_rank_default(3, 2) == 3
    assert resolve_atomic_moment_rank_default(1, 3, 2) == 2
    # First-layer style (feature = 0): bound reduces to polyadics.
    assert resolve_atomic_moment_rank_default(0, 3) == 3


def test_resolve_atomic_moment_rank_default_guard():
    """Atomic-moment rank may not exceed max(feature, polyadics)."""
    with pytest.raises(ValueError):
        resolve_atomic_moment_rank_default(1, 3, 4)  # > max(1, 3)
    with pytest.raises(ValueError):
        resolve_atomic_moment_rank_default(0, 3, 4)  # first layer: > max(0, 3)


def test_hyper_moment_iteration_ranks():
    """Each recursion step is a TP against M; the final step targets out_max_L."""
    hyper_moment_max_L, out_max_L = resolve_hyper_moment_rank_default(
        atomic_moment_max_L=3, hyper_moment_max_L=3, out_max_L=1
    )
    specs = get_hyper_moment_iteration_ranks(
        atomic_moment_max_L=3,
        hyper_moment_max_L=hyper_moment_max_L,
        out_max_L=out_max_L,
        max_degree=3,
    )
    # One tensor product per degree v = 2, 3; the second operand is always M.
    assert specs == [(3, 3, 3), (3, 3, 1)]
