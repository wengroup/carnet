"""The compact interatomic potential against CarNet's full-array model.

Both models get one state dict, so every difference is the representation. The
comparison covers energies, forces, stresses, layer features and the parameter
gradient of a force loss (a double backward), in fp64 and fp32.
"""

import pytest
import torch
from natto.ops import ExactBuffers

from carnet.legacy.layout import to_compact
from carnet.model.backbone import Backbone
from carnet.model.ip import build_potential
from tests.helpers import cluster, energy_forces_stress, periodic, rotation, scramble

pytestmark = pytest.mark.usefixtures("float64_default")


full = pytest.importorskip("carnet.legacy.ip")
full_backbone = pytest.importorskip("carnet.legacy.backbone")

#: fp64 agreement; observed differences are 1e-16 to 1e-15 relative
RTOL64 = 1e-12
#: fp32 against the fp64 reference
RTOL32 = 1e-4


def config(L=2, mode="no_parity", **kwargs):
    base = dict(
        F=4,
        feature_max_L=L,
        polyadics_max_L=L,
        atomic_numbers=[1, 6, 8],
        num_layers=2,
        num_average_neigh=5.0,
        max_degree=3,
        tp_path_mode="full",
        mode=mode,
        use_linear_channel_input=True,
        use_linear_channel_hyper=True,
    )
    base.update(kwargs)
    return base


def models(r_cut=4.0, **kwargs):
    full_config = kwargs.copy()
    mode = full_config.pop("mode")
    a = full.InteratomicPotential(
        r_cut=r_cut, z2_sym_mode="none" if mode == "no_parity" else mode, **full_config
    )
    b = build_potential(r_cut=r_cut, **kwargs)
    scramble(a)
    b.load_state_dict(a.state_dict(), strict=True)
    return a, b


def relative(a, b):
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-300)).item()


def force_loss_grad(model, pos, cell, idx, shifts, types):
    e, f, s = energy_forces_stress(model, pos, cell, idx, shifts, types)
    loss = e.pow(2).sum() + f.pow(2).sum() + s.pow(2).sum()
    names, params = zip(*sorted(model.named_parameters()))
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    return e.detach(), f.detach(), s.detach(), dict(zip(names, grads))


@pytest.mark.parametrize("mode", ["no_parity", "parity"])
@pytest.mark.parametrize("L", [1, 2, 3])
def test_backbone(mode, L):
    kwargs = config(L, mode)
    kwargs["num_atom_types"] = len(kwargs.pop("atomic_numbers"))
    kwargs["z2_sym_mode"] = "none" if kwargs.pop("mode") == "no_parity" else "parity"
    a = full_backbone.Backbone(r_cut=torch.tensor(4.0), **kwargs)
    b = Backbone(r_cut=torch.tensor(4.0), **kwargs)
    scramble(a)
    b.load_state_dict(a.state_dict(), strict=True)
    pos, idx = cluster(6)
    types = torch.tensor([0, 1, 2, 0, 1, 2])
    vec = pos[idx[1]] - pos[idx[0]]
    fa = a(vec, idx, types, torch.tensor([6]), return_all=True)
    fb = b(vec, idx, types, return_all=True)
    for x, y in zip(fa, fb):
        assert relative(y, to_compact(x, L)) < RTOL64


@pytest.mark.parametrize("mode", ["no_parity", "parity"])
@pytest.mark.parametrize("L", [1, 2, 3])
def test_ip(mode, L):
    a, b = models(**config(L, mode))
    pos, cell, idx, shifts = periodic(5)
    types = torch.tensor([0, 1, 2, 0, 1])
    ra = force_loss_grad(a, pos, cell, idx, shifts, types)
    rb = force_loss_grad(b, pos, cell, idx, shifts, types)
    for x, y in zip(ra[:3], rb[:3]):
        assert relative(y, x) < RTOL64
    assert ra[3].keys() == rb[3].keys()
    for name, g in ra[3].items():
        if g is None:
            assert rb[3][name] is None
        else:
            assert relative(rb[3][name], g) < RTOL64, name


@pytest.mark.parametrize("mode", ["packed", "folded"])
def test_path_weight_modes(mode):
    cfg = config()
    original = build_potential(r_cut=4.0, **cfg)
    candidate = build_potential(r_cut=4.0, path_weight_mode=mode, **cfg)
    scramble(original)
    candidate.load_state_dict(original.state_dict())
    system = (*periodic(5), torch.tensor([0, 1, 2, 0, 1]))
    expected = force_loss_grad(original, *system)
    actual = force_loss_grad(candidate, *system)
    for x, y in zip(actual[:3], expected[:3]):
        torch.testing.assert_close(x, y, rtol=RTOL64, atol=1e-13)
    for name, grad in expected[3].items():
        torch.testing.assert_close(actual[3][name], grad, rtol=RTOL64, atol=1e-13)


@pytest.mark.parametrize(
    "options",
    [
        dict(
            atomic_moment_weight_mode="species_full",
            hyper_moment_weight_mode="species_full",
        ),
        dict(residual_weight_mode="species_lowrank_2", tp_path_mode="lite"),
        dict(atomic_moment_weight_mode="species_scale", tp_path_mode="level", level=2),
        dict(max_degree=1, residual=False),
        dict(polyadics_max_L=3, hyper_moment_max_L=3),
    ],
)
def test_ip_options(options):
    a, b = models(**config(2, "parity", **options))
    pos, cell, idx, shifts = periodic(4, seed=2)
    types = torch.tensor([0, 1, 2, 1])
    ra = energy_forces_stress(a, pos, cell, idx, shifts, types, training=False)
    rb = energy_forces_stress(b, pos, cell, idx, shifts, types, training=False)
    for x, y in zip(ra, rb):
        assert relative(y, x) < RTOL64


def test_batch():
    # two configurations of different size, one atom with no neighbor at all
    a, b = models(**config(2, "parity"))
    p1, i1 = cluster(5, seed=3)
    p2 = torch.tensor([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [21.5, 0.3, 0.0]])
    i2 = torch.tensor([[1, 2], [2, 1]])
    pos = torch.cat([p1, p2])
    idx = torch.cat([i1, i2 + 5], dim=1)
    types = torch.tensor([0, 1, 2, 0, 1, 2, 2, 0])
    num_atoms = torch.tensor([5, 3])
    batch = torch.tensor([0] * 5 + [1] * 3)
    out = []
    for m in (a, b):
        p = pos.clone().requires_grad_(True)
        e, e_atom = m(p[idx[1]] - p[idx[0]], idx, types, num_atoms, batch=batch)
        (g,) = torch.autograd.grad(e.sum(), p)
        out.append((e, e_atom, g))
    for x, y in zip(*out):
        assert relative(y, x) < RTOL64
    assert out[1][2][5].abs().max() == 0  # the isolated atom feels no force
    # each configuration on its own gives the same energy
    e1, _ = b(p1[i1[1]] - p1[i1[0]], i1, types[:5], torch.tensor([5]))
    torch.testing.assert_close(e1[0], out[1][0][0].detach())


def test_no_edges():
    a, b = models(**config(2, "parity"))
    types = torch.tensor([0, 1])
    idx = torch.zeros(2, 0, dtype=torch.long)
    vec = torch.zeros(0, 3, requires_grad=True)
    ea, _ = a(vec, idx, types, torch.tensor([2]))
    eb, _ = b(vec, idx, types, torch.tensor([2]))
    torch.testing.assert_close(eb, ea)
    assert torch.isfinite(eb).all()


@pytest.mark.parametrize(
    "mode, polar, proper",
    [
        ("no_parity", False, True),
        ("no_parity", True, True),
        ("no_parity", True, False),  # polar paths only: invariant under inversion
        ("parity", False, True),
        ("parity", False, False),  # sectors route the odd paths
    ],
)
def test_equivariance(mode, polar, proper):
    _, b = models(**config(3, mode, tp_path_polar_only=polar))
    pos, cell, idx, shifts = periodic(5, seed=4)
    types = torch.tensor([0, 1, 2, 0, 1])
    R = rotation(5, proper)
    e0, f0, s0 = energy_forces_stress(b, pos, cell, idx, shifts, types, training=False)
    e1, f1, s1 = energy_forces_stress(
        b, pos @ R.T, cell @ R.T, idx, shifts, types, training=False
    )
    torch.testing.assert_close(e1, e0)
    torch.testing.assert_close(f1, f0 @ R.T)
    torch.testing.assert_close(s1, R @ s0 @ R.T)


def test_inversion_breaks_without_sectors():
    # all SO(3) paths without a parity sector: not invariant under inversion,
    # in the full-array model as well
    a, b = models(**config(2, "no_parity"))
    # Make the parity-breaking signal resolvable with bias-free radial networks.
    scramble(a, scale=0.8)
    b.load_state_dict(a.state_dict())
    pos, cell, idx, shifts = periodic(5, seed=4)
    types = torch.tensor([0, 1, 2, 0, 1])
    for m in (a, b):
        e0 = energy_forces_stress(m, pos, cell, idx, shifts, types, training=False)[0]
        e1 = energy_forces_stress(m, -pos, -cell, idx, shifts, types, training=False)[0]
        assert not torch.allclose(e0, e1)


@pytest.mark.parametrize("mode", ["no_parity", "parity"])
def test_fp32(mode):
    _, b = models(**config(2, mode))
    pos, cell, idx, shifts = periodic(5, seed=6)
    types = torch.tensor([0, 1, 2, 0, 1])
    ref = energy_forces_stress(b, pos, cell, idx, shifts, types, training=False)
    b32 = b.float()
    low = energy_forces_stress(
        b32, pos.float(), cell.float(), idx, shifts.float(), types, training=False
    )
    for x, y in zip(ref, low):
        assert y.dtype == torch.float32
        assert relative(y.double(), x) < RTOL32


@pytest.mark.parametrize("mode", ["no_parity", "parity"])
def test_double_after_fp32_construction(mode):
    # coefficients are regenerated on the cast, so the output is that of a model
    # built in float64 and no coefficient keeps its float32 rounding
    a = build_potential(r_cut=4.0, **config(2, mode))
    scramble(a)
    torch.set_default_dtype(torch.float32)
    b = build_potential(r_cut=4.0, **config(2, mode))
    b = b.float().double()
    b.load_state_dict(a.state_dict(), strict=True)
    torch.set_default_dtype(torch.float64)

    holders = [m for m in b.modules() if isinstance(m, ExactBuffers)]
    assert holders
    for module in holders:
        for name, exact in module._exact.items():
            assert exact.dtype == torch.float64
            assert torch.equal(getattr(module, name), exact)

    pos, cell, idx, shifts = periodic(5, seed=9)
    types = torch.tensor([0, 1, 2, 0, 1])
    ra = force_loss_grad(a, pos, cell, idx, shifts, types)
    rb = force_loss_grad(b, pos, cell, idx, shifts, types)
    for x, y in zip(ra[:3], rb[:3]):
        assert relative(y, x) < RTOL64


@pytest.mark.parametrize("mode", ["no_parity", "parity"])
def test_finite_differences(mode):
    # energy against finite differences to second order in positions: forces and
    # the force Jacobian a force loss differentiates through
    model = build_potential(r_cut=4.0, **config(2, mode, F=2, num_layers=2))
    scramble(model)
    pos, idx = cluster(4, seed=9, box=2.5)
    types = torch.tensor([0, 1, 2, 0])

    def energy(p):
        return model(p[idx[1]] - p[idx[0]], idx, types, torch.tensor([4]))[0]

    p = pos.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(energy, (p,))
    assert torch.autograd.gradgradcheck(energy, (p,))


#: (mode, paths, edge, atom); together they cover every strategy, both path modes
#: and per-layer choices
STRATEGIES = [
    ("no_parity", "lite", "shared", "self"),
    ("parity", "lite", "harmonic_first", "folded"),
    ("parity", "full", ["so2_reference", "harmonic_first"], ["self_folded", "shared"]),
    # the fused message and atom TPs, with sectors and species weight tables
    ("parity", "full", "fused", "fused"),
    ("parity", "full", "fused_harmonic", "fused"),
    ("parity", "full", "so2", "fused"),
]


@pytest.mark.parametrize("mode, paths, edge, atom", STRATEGIES)
def test_strategies(mode, paths, edge, atom):
    # every strategy evaluates the same model: one state dict, the same energies,
    # forces, stresses and force-loss parameter gradients as dense
    kwargs = config(
        2, mode, tp_path_mode=paths, hyper_moment_weight_mode="species_full"
    )
    a = build_potential(r_cut=4.0, **kwargs)
    scramble(a)
    b = build_potential(
        r_cut=4.0,
        edge_strategy=edge,
        atom_strategy=atom,
        prune_final_sector=(mode, edge, atom) == ("parity", "fused", "fused"),
        **kwargs,
    )
    b.load_state_dict(a.state_dict(), strict=True)
    pos, cell, idx, shifts = periodic(5, seed=9)
    types = torch.tensor([0, 1, 2, 0, 1])
    ra = force_loss_grad(a, pos, cell, idx, shifts, types)
    rb = force_loss_grad(b, pos, cell, idx, shifts, types)
    for x, y in zip(ra[:3], rb[:3]):
        assert relative(y, x) < RTOL64
    for name, g in ra[3].items():
        if g is not None:
            assert relative(rb[3][name], g) < RTOL64, name
