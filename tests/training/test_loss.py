"""Tests for the per-property and stepwise Huber loss in `carnet.training.loss`."""

import torch
from torch import nn

from carnet.training.loss import HuberLoss, huber_loss


def test_huber_loss_scalar_matches_torch():
    """Scalar-delta huber_loss should match torch.nn.HuberLoss numerically."""
    torch.manual_seed(0)
    pred = torch.randn(50, 3)
    ref = torch.randn(50, 3)

    for delta in [0.01, 0.5, 2.0]:
        for reduction in ["mean", "sum"]:
            ref_loss = nn.HuberLoss(delta=delta, reduction=reduction)(pred, ref)
            got = huber_loss(pred, ref, delta, reduction=reduction)
            assert torch.allclose(got, ref_loss, atol=1e-7)


def test_huber_loss_per_element_delta():
    """Per-element delta tensor should equal an elementwise manual reference.

    This is the capability torch.nn.HuberLoss lacks (it takes a scalar only).
    """
    pred = torch.tensor([0.0, 0.0, 0.0, 0.0])
    ref = torch.tensor([0.05, 0.5, 1.0, 3.0])
    delta = torch.tensor([0.1, 0.1, 2.0, 0.5])

    error = (pred - ref).abs()
    quadratic = 0.5 * error**2
    linear = delta * (error - 0.5 * delta)
    expected = torch.where(error <= delta, quadratic, linear)

    got = huber_loss(pred, ref, delta, reduction="none")
    assert torch.allclose(got, expected)


def test_stepwise_delta_bins():
    """Half-open bins [t_{i-1}, t_i): a value equal to a threshold goes to upper bin."""
    spec = {"threshold": [100.0, 200.0, 300.0], "delta": [0.01, 0.007, 0.004, 0.001]}

    # signed values to also exercise the abs()
    ref = torch.tensor([99.0, 100.0, 199.0, 200.0, -300.0, 301.0])
    out = HuberLoss(spec)._resolve_delta(ref)

    expected = torch.tensor([0.01, 0.007, 0.007, 0.004, 0.001, 0.001])
    assert torch.allclose(out, expected)
    assert out.shape == ref.shape


def test_huber_loss_class_stepwise():
    """Stepwise HuberLoss should equal huber_loss with the resolved per-element delta."""
    spec = {"threshold": [100.0, 200.0, 300.0], "delta": [0.01, 0.007, 0.004, 0.001]}
    pred = torch.zeros(4)
    ref = torch.tensor([50.0, 150.0, 250.0, 350.0])

    loss = HuberLoss(spec)
    expected = huber_loss(pred, ref, loss._resolve_delta(ref))
    got = loss(pred, ref)
    assert torch.allclose(got, expected)
