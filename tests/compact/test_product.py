"""Compact TPs against CarNet's full-array TPs with identical parameters."""

import pytest
import torch

import carnet.compact.product as compact
from carnet.compact.harmonics import Harmonics
from carnet.compact.operators import coupling, rank_slice, to_compact, to_full, width

from .helpers import random_ict, scramble

full = pytest.importorskip("carnet.module.product")
Polyadics = pytest.importorskip("carnet.core.unit_vector").Polyadics

MODES = ["full", "lite", "camp"]
E, F = 5, 3


def pair(name, *args, **kwargs):
    a = getattr(full, name)(*args, **kwargs)
    b = getattr(compact, name)(
        *args, **{k: v for k, v in kwargs.items() if k != "normalize"}
    )
    scramble(a)
    b.load_state_dict(a.state_dict(), strict=True)
    return a, b


@pytest.mark.parametrize("Nz", [1, 2])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("L", [1, 2, 3])
def test_atom_tp(Nz, mode, L):
    a, b = pair("TensorProduct", F, L, L, L, Nz=Nz, path_mode=mode)
    x, X = random_ict((E, Nz, F), L, seed=1)
    y, Y = random_ict((E, Nz, F), L, seed=2)
    torch.testing.assert_close(b(x, y), to_compact(a(X, Y), L))


def test_atom_tp_species():
    types = torch.tensor([0, 2, 1, 1, 0])
    a, b = pair(
        "TensorProduct",
        F,
        2,
        2,
        2,
        Nz=2,
        num_atom_types=3,
        path_weight_mode="species_full",
    )
    x, X = random_ict((E, 2, F), 2, seed=1)
    y, Y = random_ict((E, 2, F), 2, seed=2)
    torch.testing.assert_close(b(x, y, types), to_compact(a(X, Y, types), 2))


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


@pytest.mark.parametrize(
    "name, Nz_in",
    [
        ("TensorProductWeighted1", 1),
        ("TensorProductWeighted1", 2),
        ("TensorProductWeighted2", 2),
        ("TensorProductWeighted3", 1),
    ],
)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("L1, L2", [(0, 2), (2, 2), (3, 3), (2, 3)])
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


@pytest.mark.parametrize("cast", ["double", "float_double"])
def test_double_recovers_coupling(cast):
    # built under a float32 default, the cast must give natto's float64 values exactly
    torch.set_default_dtype(torch.float32)
    tp = compact.TensorProduct(2, 3, 3, 3)
    assert tp.H_combined[3].dtype == torch.float32
    if cast == "float_double":
        tp = tp.float()
        assert tp.H_combined[3].dtype == torch.float32
    tp = tp.double()
    for idx, l3 in enumerate(tp.L3):
        H = tp.H_combined[idx]
        assert H.dtype == torch.float64
        for p, (l1, l2, _) in enumerate(tp.paths[l3]):
            K = torch.tensor(coupling(l1, l2, l3))
            assert torch.equal(H[p, :, rank_slice(l1), rank_slice(l2)], K)


def test_ict_input():
    # a gather of a non-ICT does not project, so the oracle only takes ICT inputs
    q, X = random_ict((1,), 2)
    assert torch.allclose(to_compact(to_full(q, 2), 2), q)
