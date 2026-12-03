"""Compact TPs against CarNet's full-array TPs with identical parameters."""

import pytest
import torch
from natto.ops import width

import carnet.module.product as compact
from carnet.legacy.layout import to_compact
from carnet.module.harmonics import Harmonics
from tests.helpers import random_ict, scramble

pytestmark = pytest.mark.usefixtures("float64_default")


full = pytest.importorskip("carnet.legacy.product")
Polyadics = pytest.importorskip("carnet.legacy.core.unit_vector").Polyadics

E, F = 5, 3


def pair(name, *args, **kwargs):
    a = getattr(full, name)(*args, **kwargs)
    b = getattr(compact, name)(
        *args, **{k: v for k, v in kwargs.items() if k != "normalize"}
    )
    scramble(a)
    b.load_state_dict(a.state_dict(), strict=True)
    return a, b


# each sector convention and path mode, unequal input ranks and a scalar input
@pytest.mark.parametrize(
    "Nz, mode, L1, L2, L3",
    [
        (1, "full", 2, 2, 2),
        (2, "lite", 3, 3, 3),
        (2, "camp", 2, 2, 2),
        (2, "full", 2, 1, 2),
        (1, "lite", 0, 2, 2),
    ],
)
def test_atom_tp(Nz, mode, L1, L2, L3):
    a, b = pair("TensorProduct", F, L1, L2, L3, Nz=Nz, path_mode=mode)
    x, X = random_ict((E, Nz, F), L1, seed=1)
    y, Y = random_ict((E, Nz, F), L2, seed=2)
    torch.testing.assert_close(b(x, y), to_compact(a(X, Y), max(b.L3)))


# with full paths, weight 2 of 1 (x) 1 has a single path and, for Nz = 1, no
# kernel, beside the per-species kernels of the other output weights
@pytest.mark.parametrize("Nz, L1, L2, L3", [(2, 2, 2, 2), (1, 1, 1, 2)])
def test_atom_tp_species(Nz, L1, L2, L3):
    types = torch.tensor([0, 2, 1, 1, 0])
    a, b = pair(
        "TensorProduct",
        F,
        L1,
        L2,
        L3,
        Nz=Nz,
        path_mode="full",
        num_atom_types=3,
        path_weight_mode="species_full",
    )
    x, X = random_ict((E, Nz, F), L1, seed=1)
    y, Y = random_ict((E, Nz, F), L2, seed=2)
    torch.testing.assert_close(b(x, y, types), to_compact(a(X, Y, types), max(b.L3)))


@pytest.mark.parametrize("Nz", [1, 2])
@pytest.mark.parametrize("path_weight_mode", ["species_none", "species_full"])
def test_atom_tp_unbatched(Nz, path_weight_mode):
    tp = compact.TensorProduct(
        F, 2, 2, 2, Nz=Nz, num_atom_types=3, path_weight_mode=path_weight_mode
    )
    scramble(tp)
    x, _ = random_ict((Nz, F), 2, seed=1)
    y, _ = random_ict((Nz, F), 2, seed=2)
    atom_type = torch.tensor(2)
    out = tp(x, y, atom_type)
    assert out.shape == (Nz, F, width(2))
    torch.testing.assert_close(out[None], tp(x[None], y[None], atom_type[None]))


# each wrapper and its sector convention, every path mode, y wider than x, and a
# scalar x, whose output weight 0 has a single path and no learned kernel
@pytest.mark.parametrize(
    "name, Nz_in, mode, L1, L2",
    [
        ("TensorProductWeighted1", 1, "full", 2, 3),
        ("TensorProductWeighted1", 2, "lite", 2, 2),
        ("TensorProductWeighted1", 1, "camp", 0, 2),
        ("TensorProductWeighted2", 2, "full", 2, 3),
        ("TensorProductWeighted2", 2, "camp", 3, 3),
        ("TensorProductWeighted3", 1, "lite", 2, 2),
        ("TensorProductWeighted3", 1, "full", 0, 2),
    ],
)
def test_edge_tp(name, Nz_in, mode, L1, L2):
    a, b = pair(name, F, L1, L2, None, path_mode=mode)
    x, X = random_ict((E, Nz_in, F), L1, seed=3)
    n = torch.nn.functional.normalize(torch.randn(E, 3), dim=-1)
    P = sum(len(p) for p in a.paths.values())
    R = torch.randn(E, P, F)
    L3 = max(a.L3)
    torch.testing.assert_close(
        b(x, Harmonics(L2)(n), R), to_compact(a(X, Polyadics(L2)(n), R), L3)
    )


@pytest.mark.parametrize("Nz", [1, 2])
def test_tp_derivatives(Nz):
    # first and second derivatives in every input, as force training needs
    tp = compact.TensorProduct(2, 2, 2, 2, Nz=Nz, path_mode="full")
    scramble(tp)
    x, _ = random_ict((2, Nz, 2), 2, seed=4)
    y, _ = random_ict((2, Nz, 2), 2, seed=5)
    x.requires_grad_(True)
    y.requires_grad_(True)
    assert torch.autograd.gradcheck(tp, (x, y))
    assert torch.autograd.gradgradcheck(tp, (x, y))


@pytest.mark.parametrize("name", ["TensorProductWeighted1", "TensorProductWeighted2"])
def test_edge_tp_derivatives(name):
    tp = getattr(compact, name)(2, 2, 2, None, path_mode="full")
    scramble(tp)
    Nz = 1 if name.endswith("1") else 2
    x, _ = random_ict((2, Nz, 2), 2, seed=6)
    n = torch.nn.functional.normalize(torch.randn(2, 3), dim=-1)
    R = torch.randn(2, sum(len(p) for p in tp.paths.values()), 2)
    H = Harmonics(2)

    def f(x, n, R):
        return tp(x, H(n), R)

    args = tuple(t.requires_grad_(True) for t in (x, n, R))
    assert torch.autograd.gradcheck(f, args)
    assert torch.autograd.gradgradcheck(f, args)
