"""Force-training derivatives of the selectable radial activation."""

import pytest
import torch

from carnet.backends.kernels._silu import radial_activation

pytestmark = pytest.mark.usefixtures("float64_default")


@pytest.mark.parametrize("backend", ["triton", "tilelang"])
def test_radial_derivatives_match_pytorch(backend):
    device = "cuda"
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip(backend)
    x = (
        torch.linspace(-12, 12, 514, device=device, dtype=torch.float32)
        .reshape(2, -1)
        .requires_grad_()
    )
    grad = torch.cos(x.detach()).requires_grad_()
    upstream = torch.sin(x.detach())

    def derivatives(activation):
        (first,) = torch.autograd.grad(activation(x), x, grad, create_graph=True)
        dx, dg = torch.autograd.grad(first, (x, grad), upstream)

        return first, dx, dg

    for actual, reference in zip(
        derivatives(radial_activation(backend)),
        derivatives(radial_activation("torch")),
    ):
        torch.testing.assert_close(actual, reference, rtol=2e-5, atol=1e-6)


def test_activation_selection_is_explicit():
    x = torch.ones(2, requires_grad=True)
    assert isinstance(radial_activation("torch"), torch.nn.SiLU)
    with pytest.raises(ValueError):
        radial_activation("auto")
    with pytest.raises(ValueError):
        radial_activation("triton")(x)
