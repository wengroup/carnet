"""Magnetic modes: compact backbones against CarNet's full-array backbones."""

import pytest
import torch

from carnet.legacy.layout import to_compact
from carnet.model.backbone import BackboneCollinear, BackboneMagnetic
from tests.helpers import cluster, periodic, rotation, scramble

pytestmark = pytest.mark.usefixtures("float64_default")


full = pytest.importorskip("carnet.legacy.backbone")


def config(L=2, **kwargs):
    base = dict(
        F=3,
        feature_max_L=L,
        polyadics_max_L=L,
        num_atom_types=3,
        r_cut=torch.tensor(4.0),
        num_layers=3,
        num_average_neigh=5.0,
        max_degree=2,
        tp_path_mode="full",
        tp_path_polar_only=True,
        use_linear_channel_input=True,
    )
    base.update(kwargs)
    return base


#: Moment scale m0 of each direction mode; per species, indexed by atomic number
SCALES = {
    "by_dataset": torch.tensor(1.5),
    "by_species": torch.tensor([1.0, 1.5, 2.0, 1.2]),
}


def squared_radial_input(model):
    """Give a full-array magnetic model the |m|^2 radial input of the compact model."""
    basis = model.magmom_radial_module
    forward = basis.forward
    basis.forward = lambda r, idx=None: forward(r**2, idx)


def magnetic(mode, strategies=None, **kwargs):
    if mode == "time_reversal":
        extra = dict(
            m_cut=torch.tensor(5.0),
            m_radial_basis_degree=4,
            magmom_polyadics_mode="by_species",
            magmom_scale=SCALES["by_species"],
        )
        a = full.BackboneMagnetic(
            **config(**kwargs), **{**extra, "m_cut": extra["m_cut"] ** 2}
        )
        squared_radial_input(a)
    else:
        extra = dict(
            m_cut=torch.tensor(4.0),
            magmom_scale=torch.tensor(1.5),
            magnetic_basis_weight_mode="species_scale",
        )
        a = full.BackboneCollinear(**config(**kwargs), **extra)
    backbone_cls = BackboneCollinear if mode == "collinear" else BackboneMagnetic
    b = backbone_cls(
        **config(**kwargs), z2_sym_mode=mode, **extra, **(strategies or {})
    )
    scramble(a, scale=0.4)
    b.load_state_dict(a.state_dict(), strict=True)
    return a, b


def inputs(mode, seed=0):
    pos, idx = cluster(5, seed=seed)
    g = torch.Generator().manual_seed(seed + 1)
    shape = (5, 3) if mode == "time_reversal" else (5,)
    magmom = 2 * torch.rand(shape, generator=g) + 0.5
    if mode == "collinear":
        magmom = magmom * torch.tensor([1.0, -1.0, 1.0, -1.0, -1.0])
    types = torch.tensor([0, 1, 2, 0, 1])
    return pos, idx, magmom, types


def run(model, mode, pos, idx, magmom, types, compact):
    vec = pos[idx[1]] - pos[idx[0]]
    if compact:
        return model(vec, idx, types, return_all=True, magmom=magmom)
    return model(vec, idx, types, torch.tensor([5]), magmom, return_all=True)


@pytest.mark.parametrize("mode", ["time_reversal", "collinear"])
@pytest.mark.parametrize("L", [1, 2, 3])
def test_backbone(mode, L):
    a, b = magnetic(mode, L=L, feature_max_L=L, polyadics_max_L=L)
    pos, idx, magmom, types = inputs(mode)
    fa = run(a, mode, pos, idx, magmom, types, compact=False)
    fb = run(b, mode, pos, idx, magmom, types, compact=True)
    for x, y in zip(fa, fb):
        torch.testing.assert_close(y, to_compact(x, L), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("mode", ["time_reversal", "collinear"])
def test_derivatives(mode):
    # forces and magnetic forces of a scalar, against the full-array model
    a, b = magnetic(mode)
    pos, idx, magmom, types = inputs(mode, seed=2)
    out = []
    for model, compact in ((a, False), (b, True)):
        p = pos.clone().requires_grad_(True)
        m = magmom.clone().requires_grad_(True)
        e = run(model, mode, p, idx, m, types, compact)[-1][:, 0, :, 0].pow(2).sum()
        out.append(torch.autograd.grad(e, [p, m]))
    for x, y in zip(*out):
        torch.testing.assert_close(y, x, rtol=1e-12, atol=1e-12)


def _force_loss(model, compact, system):
    pos, cell, idx, shifts, moments, types = system
    positions = pos.clone().requires_grad_()
    magmom = moments.clone().requires_grad_()
    strain = torch.zeros_like(cell, requires_grad=True)
    displacement = positions[idx[1]] + shifts @ cell - positions[idx[0]]
    vectors = displacement @ (
        torch.eye(3, dtype=cell.dtype, device=cell.device) + (strain + strain.T) / 2
    )
    if compact:
        features = model(vectors, idx, types, return_all=True, magmom=magmom)
    else:
        features = model(
            vectors, idx, types, idx.new_tensor([len(pos)]), magmom, return_all=True
        )
    # Identical time-even scalar readout for both backbone representations.
    energy = features[-1][:, 0, :, 0].square().sum()
    dp, dm, ds = torch.autograd.grad(
        energy, (positions, magmom, strain), create_graph=True
    )
    params = dict(model.named_parameters())
    grads = torch.autograd.grad(dp.square().mean(), params.values(), allow_unused=True)

    return (energy, -dp, -dm, ds / cell.det()), dict(zip(params, grads))


@pytest.mark.parametrize("edge_strategy", ["dense", "fused"])
def test_noncollinear_message_force_loss(edge_strategy):
    # The full-array oracle performs the original per-edge TP and receiver scatter.
    oracle, candidate = magnetic(
        "time_reversal",
        strategies={
            "edge_strategy": edge_strategy,
            "indexed_sender_moment": edge_strategy == "fused",
        },
    )
    pos, cell, idx, shifts = periodic(5, seed=2)
    _, _, moments, types = inputs("time_reversal", seed=2)

    system = pos, cell, idx, shifts, moments, types
    expected, expected_grads = _force_loss(oracle, False, system)
    actual, actual_grads = _force_loss(candidate, True, system)
    for x, y in zip(actual, expected):
        torch.testing.assert_close(x, y, rtol=1e-11, atol=1e-12)
    assert actual_grads.keys() == expected_grads.keys()
    for name, expected_grad in expected_grads.items():
        torch.testing.assert_close(
            actual_grads[name], expected_grad, rtol=1e-11, atol=1e-12, msg=name
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("backend", ["triton", "tilelang"])
@pytest.mark.parametrize("mode", ["time_reversal", "collinear"])
def test_magnetic_gpu_force_loss(backend, mode, monkeypatch):
    from importlib import import_module

    pytest.importorskip(backend)
    oracle, candidate = magnetic(
        mode,
        strategies=dict(
            edge_strategy="fused",
            backend=backend,
            atom_strategy="dense",
            indexed_sender_moment=mode == "time_reversal",
        ),
    )
    pos, cell, idx, shifts = periodic(5, seed=2)
    _, _, moments, types = inputs(mode, seed=2)
    system = pos, cell, idx, shifts, moments, types
    gpu_system = tuple(
        t.cuda().float() if t.is_floating_point() else t.cuda() for t in system
    )
    kernels = import_module(f"natto.ops.{backend}")
    contract = kernels.contract
    indexed_slots = set()

    tracked_rows = ("g", "y") if mode == "time_reversal" else ("g", "x")

    def tracked(op, out, tensors):
        value = contract(op, out, tensors)
        # Only the first layer also indexes the sender's magnetic harmonics (y).
        if all(isinstance(op.slots[key].rows, torch.Tensor) for key in tracked_rows):
            indexed_slots.add(out)
        return value

    monkeypatch.setattr(kernels, "contract", tracked)
    expected, ref_grads = _force_loss(oracle, False, system)
    actual, grads = _force_loss(candidate.float().cuda(), True, gpu_system)
    assert indexed_slots == {"g", "x", "y", "w"}
    assert grads.keys() == ref_grads.keys()
    for value, ref in zip(
        (*actual, *grads.values()),
        (*expected, *(ref_grads[name] for name in grads)),
        strict=True,
    ):
        if ref is None:
            assert value is None
        else:
            torch.testing.assert_close(value.cpu().double(), ref, rtol=1e-4, atol=1e-8)


@pytest.mark.parametrize("mode", ["time_reversal", "collinear"])
def test_time_reversal_symmetry(mode):
    # flipping every moment flips sector 1 and keeps sector 0; rotating positions
    # and moments together keeps the scalars
    _, b = magnetic(mode)
    pos, idx, magmom, types = inputs(mode, seed=3)
    x = run(b, mode, pos, idx, magmom, types, True)[-1]
    flipped = run(b, mode, pos, idx, -magmom, types, True)[-1]
    torch.testing.assert_close(flipped[:, 0, :, 0], x[:, 0, :, 0])
    torch.testing.assert_close(flipped[:, 1, :, 0], -x[:, 1, :, 0])
    R = rotation(4)
    m = magmom @ R.T if mode == "time_reversal" else magmom
    rotated = run(b, mode, pos @ R.T, idx, m, types, True)[-1]
    torch.testing.assert_close(rotated[..., 0], x[..., 0])


ZERO_MASK = {
    "all_zero": [0.0, 0.0, 0.0, 0.0, 0.0],
    "mixed": [1.0, 0.0, 1.0, 1.0, 0.0],
    "nonzero": [1.0, 1.0, 1.0, 1.0, 1.0],
}


@pytest.mark.parametrize(
    "polyadics, moments",
    [
        ("by_dataset", "all_zero"),
        ("by_dataset", "mixed"),
        ("by_dataset", "nonzero"),
        ("by_species", "all_zero"),
        ("by_species", "mixed"),
        ("by_species", "nonzero"),
    ],
)
def test_second_derivatives_in_moments(polyadics, moments):
    # differentiating magnetic forces, against differences of the first derivative
    model = BackboneMagnetic(
        **config(num_layers=2),
        z2_sym_mode="time_reversal",
        m_cut=torch.tensor(5.0),
        m_radial_basis_degree=4,
        magmom_polyadics_mode=polyadics,
        magmom_scale=SCALES[polyadics],
    )
    scramble(model, scale=0.4)
    pos, idx, magmom, types = inputs("time_reversal", seed=4)
    magmom = magmom * torch.tensor(ZERO_MASK[moments])[:, None]
    g = torch.Generator().manual_seed(7)
    v = torch.randn(5, 3, generator=g, dtype=pos.dtype)
    u = torch.randn(5, 3, generator=g, dtype=pos.dtype)

    def magnetic_force(p, m, create_graph=False):
        m = m.detach().requires_grad_(True) if not create_graph else m
        x = run(model, "time_reversal", p, idx, m, types, True)[-1][:, 0, :, 0]
        energy = x.pow(2).sum() + x.sum()
        assert energy.isfinite()
        (dE_dm,) = torch.autograd.grad(energy, m, create_graph=create_graph)

        return dE_dm

    p = pos.clone().requires_grad_(True)
    m = magmom.clone().requires_grad_(True)
    dE_dm = magnetic_force(p, m, create_graph=True)
    d2_mm, d2_mp = torch.autograd.grad((dE_dm * v).sum(), [m, p])
    for tensor in (dE_dm, d2_mm, d2_mp):
        assert tensor.isfinite().all()
    assert d2_mm.abs().max() > 0

    h = 1e-5
    mm = (magnetic_force(pos, magmom + h * v) - magnetic_force(pos, magmom - h * v)) / (
        2 * h
    )
    torch.testing.assert_close(d2_mm, mm, rtol=1e-6, atol=1e-8)
    mp = (magnetic_force(pos + h * u, magmom) - magnetic_force(pos - h * u, magmom)) / (
        2 * h
    )
    torch.testing.assert_close((d2_mp * u).sum(), (mp * v).sum(), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize(
    "mode, edge, atom",
    [
        ("time_reversal", "harmonic_first", "folded"),
        ("collinear", "so2_reference", "self_folded"),
        ("time_reversal", "fused", "fused"),
    ],
)
def test_strategies(mode, edge, atom):
    # the magnetic edge TPs and the atom TPs under each strategy: same parameters,
    # features, forces and magnetic forces as dense
    _, b = magnetic(mode)
    _, c = magnetic(mode, strategies=dict(edge_strategy=edge, atom_strategy=atom))
    c.load_state_dict(b.state_dict(), strict=True)
    pos, idx, magmom, types = inputs(mode, seed=2)
    out = []
    for model in (b, c):
        p = pos.clone().requires_grad_(True)
        m = magmom.clone().requires_grad_(True)
        feats = run(model, mode, p, idx, m, types, compact=True)
        e = feats[-1][:, 0, :, 0].pow(2).sum()
        out.append([*feats, *torch.autograd.grad(e, [p, m])])
    for x, y in zip(*out):
        torch.testing.assert_close(y, x, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("backend", ["triton", "tilelang"])
def test_collinear_inherited_fp64_mixing(backend):
    """FP64 models with a configured GPU backend keep the PyTorch mixer."""
    pytest.importorskip(backend)
    mode = "collinear"
    settings = dict(backend=backend, edge_strategy="dense", atom_strategy="dense")
    oracle, model = magnetic(mode, strategies=settings)
    system = inputs(mode)
    expected = run(oracle, mode, *system, compact=False)
    gpu_system = tuple(t.cuda() for t in system)
    actual = run(model.double().cuda(), mode, *gpu_system, compact=True)
    for x, y in zip(expected, actual, strict=True):
        torch.testing.assert_close(y.cpu(), to_compact(x, 2), rtol=1e-12, atol=1e-12)

    _, strict_model = magnetic(
        mode, strategies=dict(settings, collinear_mixing=backend)
    )
    with pytest.raises(ValueError, match="CUDA float32"):
        run(strict_model.double().cuda(), mode, *gpu_system, compact=True)
