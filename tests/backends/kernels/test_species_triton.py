"""Compare grouped maps and derivatives with double precision PyTorch."""

import pytest
import torch

from carnet.module.linear import SlicedLinearMap2, SlicedLinearMap3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton needs CUDA")
@pytest.mark.parametrize(
    "scaled,channels,trainable",
    [
        (False, 17, True),
        (False, 96, True),
        (False, 128, True),
        (False, 256, True),
        (True, 65, True),
        (True, 128, False),
        (True, 128, True),
        (True, 256, True),
    ],
)
def test_species_map_force_loss(scaled, channels, trainable):
    """Exercise mixed derivatives with absent species and uneven tile boundaries."""
    pytest.importorskip("triton")
    from carnet.backends.kernels._species_triton import SpeciesGroups

    torch.manual_seed(47)
    cls = SlicedLinearMap3 if scaled else SlicedLinearMap2
    layer = cls(channels, channels, [1, 3, 5], num_atom_types=9, bias=True).cuda()
    if scaled:
        layer.requires_grad_(False)
        for block in layer.linear:
            block.scale_in.normal_()
            block.scale_out.normal_()
            block.scale_in[:, ::5] = 0
            block.scale_out[:, 1::5] = 0
        layer.requires_grad_(trainable)
    types = torch.randint(1, 8, (141,), device="cuda")
    types[::2] = 2
    x = torch.randn(len(types), 2, channels, 9, device="cuda", requires_grad=True)
    groups = SpeciesGroups(types, 9)

    def derivatives(y, x):
        params = tuple(layer.parameters()) if trainable else ()
        dx = torch.autograd.grad(y.sin().sum(), x, create_graph=True)[0]
        mixed = torch.autograd.grad(dx.square().sum(), (x, *params))
        return y, dx, *mixed

    actual = derivatives(groups.apply(layer, x), x)
    xd = x.detach().double().requires_grad_()
    expected = derivatives(layer.double()(xd, types), xd)
    for a, b in zip(actual, expected, strict=True):
        assert (a.double() - b).norm() <= 1e-5 * b.norm() + 1e-7
