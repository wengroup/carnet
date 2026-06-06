"""Huber loss supporting a scalar or a per-element, reference-dependent ``delta``.

The central abstraction is the :class:`HuberLoss` callable, built with a ``delta`` spec
and called as ``loss(pred, ref, reduction="mean")``. The ``delta`` may be a single scalar
(standard Huber loss) or a stepwise schedule ``{"threshold": [...], "delta": [...]}`` that
assigns a different delta to each loss element based on the absolute reference value of
that element. A per-element delta is something :class:`torch.nn.HuberLoss` cannot express,
since it takes a single scalar.
"""

import torch
from torch import Tensor


class HuberLoss:
    """Huber loss with a scalar or a per-element, reference-dependent ``delta``.

    Build an instance with a ``delta`` spec and call it as
    ``loss(pred, ref, reduction="mean")``.

    Args:
        delta: Either a scalar delta, or a stepwise schedule
            ``{"threshold": [t1, ...], "delta": [d0, d1, ...]}`` where ``delta`` gives the
            absolute per-bin deltas and has exactly one more element than ``threshold``
            (the thresholds must be strictly increasing). For a stepwise schedule, each
            loss element's bin is selected by its absolute reference value using half-open
            bins ``[t_{i-1}, t_i)``.

    Raises:
        ValueError: If ``delta`` is ``None`` or a stepwise spec is malformed.
    """

    def __init__(self, delta: float | dict):
        if delta is None:
            raise ValueError("Please provide `delta` in loss params for huber loss.")

        if isinstance(delta, dict):
            # Stepwise: validate the schedule once; resolve a per-element delta per call.
            self.threshold, self.delta = self._validate_stepwise_delta(delta)
        else:
            self.threshold, self.delta = None, float(delta)
            if self.delta <= 0:
                raise ValueError(f"Huber `delta` must be positive, got {self.delta}.")

    def __call__(self, pred: Tensor, ref: Tensor, reduction: str = "mean") -> Tensor:
        delta = self.delta if self.threshold is None else self._resolve_delta(ref)

        return huber_loss(pred, ref, delta, reduction=reduction)

    def _resolve_delta(self, ref: Tensor) -> Tensor:
        """Select a per-element delta from ``|ref|`` using the stepwise schedule.

        Args:
            ref: Reference tensor; ``|ref|`` of each element selects its bin.

        Returns:
            A tensor shaped like ``ref`` holding the delta for each element, using
            half-open bins ``[t_{i-1}, t_i)`` (an element equal to a threshold falls in
            the upper bin).
        """
        boundaries = torch.as_tensor(self.threshold, device=ref.device, dtype=ref.dtype)
        deltas = torch.as_tensor(self.delta, device=ref.device, dtype=ref.dtype)
        idx = torch.bucketize(ref.abs(), boundaries, right=True)

        return deltas[idx]

    @staticmethod
    def _validate_stepwise_delta(spec: dict) -> tuple[list[float], list[float]]:
        """Validate a stepwise delta spec and return ``(threshold, delta)`` as lists.

        Raises:
            ValueError: If keys are missing, lengths are inconsistent
                (``len(delta) != len(threshold) + 1``), or thresholds are not strictly
                increasing.
        """
        if "threshold" not in spec or "delta" not in spec:
            raise ValueError(
                "A stepwise huber delta must be a dict with `threshold` and `delta` "
                f"keys, got keys {sorted(spec)}."
            )

        threshold = [float(t) for t in spec["threshold"]]
        delta = [float(d) for d in spec["delta"]]

        if len(delta) != len(threshold) + 1:
            raise ValueError(
                "Stepwise huber `delta` must have exactly one more element than "
                f"`threshold`, got len(delta)={len(delta)} and "
                f"len(threshold)={len(threshold)}."
            )

        if any(d <= 0 for d in delta):
            raise ValueError(f"Huber `delta` values must be positive, got {delta}.")

        if any(b <= a for a, b in zip(threshold, threshold[1:])):
            raise ValueError(
                "Stepwise huber `threshold` must be strictly increasing, got "
                f"{threshold}."
            )

        return threshold, delta


def huber_loss(input: Tensor, target: Tensor, delta, reduction: str = "mean") -> Tensor:
    """Huber loss that accepts a scalar or a per-element ``delta``.

    Unlike :class:`torch.nn.HuberLoss` (scalar delta only), ``delta`` here may be a
    tensor broadcastable to the error shape, enabling a different delta per loss element.

    For each element with error ``e = input - target`` the loss is ``0.5 * e**2`` when
    ``|e| <= delta`` and ``delta * (|e| - 0.5 * delta)`` otherwise.

    Args:
        input: Predicted values.
        target: Reference values, same shape as ``input``.
        delta: Scalar or tensor (broadcastable to ``input - target``) Huber delta.
        reduction: ``"mean"``, ``"sum"``, or ``"none"``.

    Returns:
        The reduced loss (a scalar for ``"mean"``/``"sum"``; elementwise for ``"none"``).

    Raises:
        ValueError: If ``reduction`` is not one of the supported values.
    """
    error = input - target
    abs_error = error.abs()
    quadratic = 0.5 * error**2
    linear = delta * (abs_error - 0.5 * delta)
    loss = torch.where(abs_error <= delta, quadratic, linear)

    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss

    raise ValueError(f"Unknown reduction: {reduction}")


def validate_huber_delta(delta: dict, keys: list[str]) -> dict:
    """Validate the huber `delta` dict and return it unchanged.

    Args:
        delta: The huber ``delta`` hyperparameter. Must be a dict keyed by property;
            each value is a scalar or a stepwise schedule (see :class:`HuberLoss`).
        keys: The property keys that must be present in ``delta`` (e.g.
            ``["energy", "forces", "stress"]``). The caller decides which to require.

    Returns:
        The same ``delta`` dict, once validated.

    Raises:
        ValueError: If ``delta`` is not a dict or a required per-property key is missing.
    """
    if not isinstance(delta, dict):
        raise ValueError(
            "For huber loss, `delta` must be a dict keyed by property "
            f"({', '.join(f'`{k}`' for k in keys)}), each a scalar or a stepwise "
            "schedule `{threshold: [...], delta: [...]}`. "
            f"Got `delta={delta}`."
        )

    for key in keys:
        if key not in delta:
            raise ValueError(
                f"Missing `{key}` in huber loss `delta` dict. Got keys {sorted(delta)}."
            )

    return delta
