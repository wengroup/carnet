"""Physical derivative equivalence on reciprocal periodic graphs."""

from functools import partial

import pytest
import torch

from carnet.model.ip import build_potential
from carnet.module.reciprocal import ReciprocalEdges
from tests.helpers import energy_forces_stress, periodic, potential_config

pytestmark = pytest.mark.usefixtures("float64_default")


@pytest.mark.parametrize(
    ("backend", "symmetry"),
    [
        ("torch", "no_parity"),
        ("torch", "parity"),
        ("triton", "no_parity"),
        ("tilelang", "no_parity"),
    ],
)
def test_reciprocal_periodic_energy_and_derivatives(backend, symmetry):
    if backend != "torch":
        if not torch.cuda.is_available():
            pytest.skip("CUDA required")
        pytest.importorskip(backend)
    device = "cpu" if backend == "torch" else "cuda"
    dtype = torch.float64 if backend == "torch" else torch.float32
    pos, cell, idx, shifts = periodic(5)
    perm = torch.randperm(idx.shape[1], generator=torch.Generator().manual_seed(7))
    idx, shifts = idx[:, perm], shifts[perm]
    mapping = ReciprocalEdges.from_graph(idx, shifts.long()).to(device)
    assert 2 * len(mapping.representative_edge) == idx.shape[1]
    pos, cell, idx, shifts = (
        pos.to(device, dtype),
        cell.to(device, dtype),
        idx.to(device),
        shifts.to(device, dtype),
    )
    types = torch.tensor([0, 1, 2, 0, 1], device=device)
    kwargs = potential_config(
        mode=symmetry,
        backend=backend,
        edge_strategy="fused",
        atom_strategy="fused",
        path_weight_mode="original" if symmetry == "parity" else "folded",
    )
    torch.manual_seed(83)
    model = build_potential(r_cut=4.0, **kwargs).to(device, dtype)
    directed = build_potential(r_cut=4.0, radial_sharing="directed", **kwargs).to(
        device, dtype
    )
    directed.load_state_dict(model.state_dict())

    def evaluate(m):
        energy, forces, stress = energy_forces_stress(
            partial(m, reciprocal=mapping), pos, cell, idx, shifts, types
        )
        gradients = torch.autograd.grad(
            energy.square().sum() + forces.square().sum() + stress.square().sum(),
            tuple(m.parameters()),
            allow_unused=True,
        )
        return [energy, forces, stress, *gradients]

    radial_counts = []
    model.backbone.radial_module.register_forward_pre_hook(
        lambda _, inputs: radial_counts.append(len(inputs[0]))
    )
    for actual, reference in zip(evaluate(model), evaluate(directed), strict=True):
        if reference is None:
            assert actual is None
        else:
            torch.testing.assert_close(
                actual,
                reference,
                rtol=5e-6 if backend != "torch" else 1e-10,
                atol=1e-7 if backend != "torch" else 1e-12,
            )
    assert radial_counts == [len(mapping.representative_edge)]


def test_batched_reciprocal_training(tmp_path, monkeypatch, processed_file):
    import json

    from carnet.data.dataset import DatasetIP
    from carnet.training.pl_ip import PotentialLightningModule
    from carnet.training.run import get_dataloaders

    source = tmp_path / "structures.json"
    source.write_text(
        json.dumps(
            [
                dict(
                    atomic_number=[14],
                    coords=[[0, 0, 0]],
                    cell=[[2, 0, 0], [0, 4, 0], [0, 0, 4]],
                    pbc=[True, False, False],
                    energy=0.0,
                ),
                dict(
                    atomic_number=[14, 14],
                    coords=[[0, 0, 0], [1.5, 0.2, 0]],
                    energy=0.0,
                ),
                dict(atomic_number=[14], coords=[[0, 0, 0]], energy=0.0),
            ]
        )
    )
    DatasetIP(source, ["energy"], r_cut=3.0, save_processed=True)

    def unexpected(*args, **kwargs):
        pytest.fail("stored graph was paired again")

    monkeypatch.setattr(ReciprocalEdges, "graph_indices", unexpected)
    processed = processed_file("structures")
    model_config = potential_config(L=1, atomic_numbers=[14], r_cut=3.0)
    loader_args = dict(
        atomic_number=[14],
        r_cut=3.0,
        trainset_filename=processed,
        valset_filename=processed,
        testset_filename=processed,
        train_batch_size=3,
        val_batch_size=3,
        test_batch_size=3,
        target_names=["energy"],
    )
    unpaired_source = tmp_path / "unpaired.json"
    unpaired_source.write_bytes(source.read_bytes())
    DatasetIP(
        unpaired_source, ["energy"], r_cut=3.0, reciprocal=False, save_processed=True
    )
    with pytest.raises(ValueError, match="Missing reciprocal indices"):
        get_dataloaders(
            **(loader_args | {"trainset_filename": processed_file("unpaired")}),
            radial_sharing="reciprocal",
        )

    _, paired, _ = get_dataloaders(**loader_args)
    _, directed, _ = get_dataloaders(**loader_args, radial_sharing="directed")

    batch = next(iter(paired))
    assert batch.reciprocal.reverse_edge.numel() == 2
    reference = next(iter(directed))
    model = build_potential(**model_config)
    module = PotentialLightningModule(
        model,
        loss_hparams=dict(
            type="mse",
            normalize=True,
            energy_ratio=1.0,
            forces_ratio=1.0,
            stress_ratio=1.0,
        ),
        metrics_hparams=dict(type="mae", normalize=True),
        ema_hparams=dict(beta=0.9),
    )
    counts = []
    model.backbone.radial_module.register_forward_pre_hook(
        lambda _, inputs: counts.append(len(inputs[0]))
    )

    def evaluate(data):
        e, f, s, _ = module(data)
        grads = torch.autograd.grad(
            e.square().sum() + f.square().sum() + s.square().sum(),
            tuple(model.parameters()),
            allow_unused=True,
        )

        return (e, f, s, *grads)

    for actual, expected in zip(evaluate(batch), evaluate(reference), strict=True):
        if expected is None:
            assert actual is None
        else:
            torch.testing.assert_close(actual, expected)
    assert counts == [2, 4]
    torch.testing.assert_close(
        module.forward_ema(batch)[0], module.forward_ema(reference)[0]
    )


def test_reciprocal_training_rejects_unpaired_edges():
    from carnet.data.data import Config, add_reciprocal_indices

    graph = Config(
        pos=torch.zeros(3, 3),
        edge_index=torch.tensor([[0, 1, 0], [1, 0, 2]]),
        shift_vector=torch.zeros(3, 3).numpy(),
    )
    with pytest.raises(ValueError, match="unique reverse"):
        add_reciprocal_indices(graph)


def test_periodic_images_keep_first_seen_order():
    # Two images of the same bond and a self-image pair, interleaved.
    edges = torch.tensor([[0, 1, 1, 0, 1, 1], [1, 1, 0, 1, 0, 1]])
    shifts = torch.tensor(
        [[1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0], [-1, 0, 0], [0, -1, 0]]
    )
    pairs, rows = ReciprocalEdges.graph_indices(edges, shifts)
    assert pairs.tolist() == [[0, 1, 2], [4, 5, 3]]
    assert rows.tolist() == [0, 1, 2, 2, 0, 1]
    with pytest.raises(ValueError):
        ReciprocalEdges.graph_indices(edges.repeat(1, 2), shifts.repeat(2, 1))
