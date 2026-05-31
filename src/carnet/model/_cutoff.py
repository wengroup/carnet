"""Helpers for normalizing public model cutoff inputs."""

import torch
from torch import Tensor


def as_cutoff_tensor(value, name: str) -> Tensor:
    """Normalize a public cutoff input to a float tensor.

    This is the float-to-tensor adapter at the public model boundary
    (``InteratomicPotential*`` / ``*TensorModel`` / ``MultiTaskModel``). Configs and
    direct callers pass plain Python numbers; the internals (backbones, bases) expect
    tensors with explicit shape semantics — a 0-D tensor for a value shared by all
    atoms, a 1-D tensor for per-species values indexed by atomic number. This helper
    coerces ``int`` / ``float`` / 0-D tensor / 1-D tensor uniformly to the model's
    default dtype, and fails fast on shapes that wouldn't dispatch correctly inside
    ``ChebyshevBasis``.

    Args:
        value: A Python scalar, 0-D tensor, or 1-D tensor of shape ``(max_Z+1,)``.
        name: Name of the parameter (used in error messages).

    Returns:
        A float tensor of the model's default dtype, with ``ndim`` ≤ 1.

    Raises:
        ValueError: if ``value`` is ``None`` or has more than one dimension.
    """
    if value is None:
        raise ValueError(f"`{name}` must be provided.")
    cutoff = torch.as_tensor(value, dtype=torch.get_default_dtype())
    if cutoff.ndim > 1:
        raise ValueError(
            f"`{name}` must be a scalar or a per-species 1-D tensor; "
            f"got shape {tuple(cutoff.shape)}."
        )

    return cutoff
