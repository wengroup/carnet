"""Compact magnetic energy and its physical derivatives against full storage."""

import pytest
import torch

from carnet.legacy.ip import InteratomicPotentialCollinear, InteratomicPotentialMagnetic
from carnet.model.ip import PotentialCollinear, PotentialMagnetic
from carnet.module.reciprocal import ReciprocalEdges
from tests.helpers import periodic, scramble
from tests.legacy.helpers import squared_radial_input

pytestmark = pytest.mark.usefixtures("float64_default")


# Only vector moments have a tiled first layer.
BACKENDS = ("dense", "so2", "triton", "tilelang")
VECTOR_BACKENDS = (*BACKENDS, "triton_tiled", "tilelang_tiled")


@pytest.mark.parametrize(
    ("case", "backend"),
    [
        (case, backend)
        for case, backends in (
            ("collinear", BACKENDS),
            ("vector_constant", VECTOR_BACKENDS),
            ("vector_squared", VECTOR_BACKENDS),
        )
        for backend in backends
    ],
)
@pytest.mark.usefixtures("legacy_couplings")
def test_magnetic_energy_and_force_loss(backend, case):
    tiled = backend.endswith("_tiled")
    backend = backend.removesuffix("_tiled")
    gpu = backend in ("triton", "tilelang")
    if gpu:
        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        pytest.importorskip(backend)

    config = dict(
        F=4,
        feature_max_L=2,
        polyadics_max_L=2,
        atomic_numbers=[1, 6, 8],
        num_layers=2,
        num_average_neigh=5.0,
        r_cut=4.0,
        magnetic_basis_weight_mode="species_scale",
        m_cut=torch.linspace(3.0, 5.0, 9),
        magmom_scale=torch.linspace(1.0, 2.0, 9),
        atomic_energy_shift={1: [0.3, 0.2], 6: [0.1, -0.4], 8: [0.2, 0.1]},
        atomic_energy_shift_basis_degree=1,
        num_prediction_heads=2,
        use_zbl=True,
    )
    vector = case != "collinear"
    if vector:
        config.pop("magnetic_basis_weight_mode")
        config.update(
            magmom_polyadics_mode="by_species",
            m_radial_basis_degree=0 if case == "vector_constant" else 2,
        )
        full = InteratomicPotentialMagnetic(**config)
        if case == "vector_squared":
            # Match only the backbone radial convention. Keep the physical shift
            # and its cutoff identical in the two potential readouts.
            basis = full.backbone.magmom_radial_module
            basis.r_max = basis.r_max.square()
            squared_radial_input(full.backbone)
    else:
        full = InteratomicPotentialCollinear(**config)
    model_cls = PotentialMagnetic if vector else PotentialCollinear
    compact = model_cls(
        **config,
        indexed_sender_moment=vector and gpu and not tiled,
        tiled_first_layer=tiled,
        moment_tp_strategy="sparse" if case == "vector_squared" else "dense",
        edge_strategy="fused" if gpu else backend,
        backend=backend if gpu else "torch",
        path_weight_mode="folded" if backend != "so2" else "original",
    )
    scramble(full, scale=0.3)
    if gpu:
        # Use identical FP32-representable learned weights for the FP64 oracle.
        with torch.no_grad():
            for param in full.parameters():
                param.copy_(param.float())
        compact.float().cuda()
    compact.load_state_dict(full.state_dict(), strict=True)

    pos, cell, idx, shifts = periodic(5, seed=2)
    moments = torch.tensor([-1.3, 0.0, 0.7, -0.4, 1.1])
    if vector:
        moments = torch.randn(5, 3, generator=torch.Generator().manual_seed(9))
    types = torch.tensor([0, 1, 2, 0, 1])

    def evaluate(model):
        like = next(model.parameters())
        p = pos.to(like).detach().requires_grad_()
        m = moments.to(like).detach().requires_grad_()
        strain = p.new_zeros(3, 3, requires_grad=True)
        edges = idx.to(p.device)
        vectors = p[edges[1]] + shifts.to(like) @ cell.to(like) - p[edges[0]]
        vectors = vectors @ (
            torch.eye(3, device=p.device, dtype=p.dtype) + (strain + strain.T) / 2
        )
        energy, atomic = model(
            vectors,
            edges,
            types.to(p.device),
            edges.new_tensor([len(p)]),
            magmom=m,
            prediction_head=1,
            **(
                {"reciprocal": ReciprocalEdges.from_graph(edges, shifts.long())}
                if model is compact
                else {}
            ),
        )
        dp, dm, ds = torch.autograd.grad(
            energy.sum(), (p, m, strain), create_graph=True
        )
        params = dict(model.named_parameters())
        grads = torch.autograd.grad(
            dp.square().mean() + dm.square().mean(), params.values(), allow_unused=True
        )

        return dict(
            energy=energy,
            atomic=atomic,
            forces=-dp,
            magnetic_forces=-dm,
            stress=ds / cell.det().to(like),
            **dict(zip(params, grads, strict=True)),
        )

    expected, actual = evaluate(full), evaluate(compact)
    assert actual.keys() == expected.keys()
    for key, ref in expected.items():
        if ref is None:
            assert actual[key] is None
        else:
            torch.testing.assert_close(
                actual[key].detach().cpu().double(),
                ref.detach(),
                atol=2e-6 if gpu else 1e-11,
                rtol=1e-4 if gpu else 1e-10,
                msg=lambda msg: f"{key}: {msg}",
            )


@pytest.mark.parametrize("compact", [False, True], ids=["full", "compact"])
@pytest.mark.usefixtures("legacy_couplings")
def test_zero_moment_one_body_curvature(compact):
    config = dict(
        F=2,
        feature_max_L=1,
        polyadics_max_L=1,
        atomic_numbers=[1],
        num_layers=1,
        num_average_neigh=1.0,
        r_cut=4.0,
        m_cut=torch.tensor(2.0),
        atomic_energy_shift={1: [0.0, 1.0]},
        atomic_energy_shift_basis_degree=1,
    )
    model = (
        PotentialCollinear(**config)
        if compact
        else InteratomicPotentialCollinear(**config)
    )
    # Isolate the fixed one-body shift from the learned energy.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    moment = torch.zeros(2, requires_grad=True)
    energy, _ = model(
        torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
        torch.tensor([[0, 1], [1, 0]]),
        torch.tensor([0, 0]),
        torch.tensor([2]),
        magmom=moment,
    )
    (slope,) = torch.autograd.grad(energy.sum(), moment, create_graph=True)
    (curvature,) = torch.autograd.grad(slope[0], moment)
    # For T1(m² / 2²), the diagonal curvature is 1/2, with no cross-atom term.
    torch.testing.assert_close(curvature, moment.new_tensor([0.5, 0.0]))


def test_vector_zero_moment_one_body_curvature():
    model = PotentialMagnetic(
        F=2,
        feature_max_L=1,
        polyadics_max_L=1,
        atomic_numbers=[1],
        num_layers=1,
        num_average_neigh=1.0,
        r_cut=4.0,
        m_cut=torch.tensor(2.0),
        magmom_scale=torch.tensor(1.0),
        atomic_energy_shift={1: [0.0, 1.0]},
        atomic_energy_shift_basis_degree=1,
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

    def energy(moment):
        m = torch.stack((moment, torch.zeros_like(moment)))

        return model(
            torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
            torch.tensor([[0, 1], [1, 0]]),
            torch.tensor([0, 0]),
            torch.tensor([2]),
            magmom=m,
        )[0].sum()

    for moment in (torch.zeros(3), torch.tensor([-0.1, 0.2, 0.3])):
        moment.requires_grad_()
        value = energy(moment)
        torch.testing.assert_close(value, moment.dot(moment) / 4)
        torch.testing.assert_close(torch.autograd.grad(value, moment)[0], moment / 2)
        torch.testing.assert_close(
            torch.autograd.functional.hessian(energy, moment), torch.eye(3) / 2
        )
