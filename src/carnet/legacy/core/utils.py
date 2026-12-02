"""Utility functions for tensor shape validation."""

from torch import Tensor


def check_shape(T: Tensor, n: int = 3) -> bool:
    """Check that a tensor has shape ``(n, n, ..., n)`` for some number of dimensions.

    Args:
        T: The tensor to check.
        n: The expected size along every dimension.

    Returns:
        ``True`` if ``T`` is a scalar (0-d) or all dimensions have size ``n``;
        ``False`` otherwise.
    """
    if T.ndim == 0:
        return True
    elif set(T.shape) != {n}:
        return False
    else:
        return True
