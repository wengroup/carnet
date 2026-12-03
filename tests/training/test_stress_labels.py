"""Regression coverage for partially labeled stress datasets."""

import pytest
import torch
from ase import Atoms
from lightning import Trainer
from torch import nn
from torch_geometric.loader import DataLoader

from carnet.data.data import Config
from carnet.data.species import SpeciesMap
from carnet.training.pl_ip import InteratomicPotentialLitModule


class _PairEnergy(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, edge_vector, edge_idx, batch, num_atoms, **kwargs):
        pair_energy = self.weight * edge_vector.square().sum(-1)
        energy = pair_energy.new_zeros(len(num_atoms)).index_add(
            0, batch[edge_idx[0]], pair_energy
        )

        if "magmom" in kwargs:
            energy = energy.index_add(0, batch, kwargs["magmom"].square().sum(-1))

        return energy, None


def _module(stress_ratio=1.0, forces_ratio=1.0, magnetic_forces_ratio=0.0):
    pair_energy = _PairEnergy()
    pair_energy.backbone = nn.Identity()
    pair_energy.backbone.z2_sym_mode = (
        "time_reversal" if magnetic_forces_ratio else "none"
    )

    return InteratomicPotentialLitModule(
        pair_energy,
        loss_hparams=dict(
            type="mse",
            normalize=True,
            energy_ratio=1.0,
            forces_ratio=forces_ratio,
            magnetic_forces_ratio=magnetic_forces_ratio,
            stress_ratio=stress_ratio,
        ),
        metrics_hparams=dict(type="mae", normalize=True),
        ema_hparams=dict(beta=0.9, update_after_step=0, update_every=1),
        optimizer_hparams=dict(class_path="torch.optim.SGD", init_args=dict(lr=0.001)),
    )


def _data(labeled):
    atoms = Atoms("Si2", positions=[[0, 0, 0], [1, 0, 0]], cell=[5, 5, 5], pbc=True)
    data = Config.from_ase(atoms, r_cut=2.0)
    data.atom_type = SpeciesMap([14]).to_atom_type(data.atomic_number)
    data.y = dict(energy=torch.zeros(1), forces=torch.zeros_like(data.pos))
    if labeled is not None:
        data.y.update(
            stress=torch.zeros(3, 3), has_stress_label=torch.tensor([labeled])
        )

    return data


def _trainer(tmp_path):
    return Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        default_root_dir=tmp_path,
        inference_mode=False,
    )


@pytest.mark.parametrize("labeled", [False, None])
def test_stress_requested_without_training_labels_errors(tmp_path, labeled):
    model = _module()
    trainer = _trainer(tmp_path)
    initial = model.model.weight.detach().clone()
    with pytest.raises(ValueError, match="no stress labels"):
        trainer.fit(model, train_dataloaders=DataLoader([_data(labeled)], batch_size=1))
    assert trainer.global_step == 0
    assert torch.equal(model.model.weight, initial)


def test_no_stress_objective_accepts_unlabeled_dataset(tmp_path):
    trainer = _trainer(tmp_path)
    trainer.fit(_module(0.0), train_dataloaders=DataLoader([_data(None)], batch_size=1))
    assert trainer.global_step == 1


def test_mixed_dataset_trains_with_unlabeled_batches(tmp_path):
    model = _module()
    trainer = _trainer(tmp_path)
    loader = DataLoader([_data(False), _data(True)], batch_size=1)
    initial = model.model.weight.detach().clone()
    trainer.fit(model, train_dataloaders=loader, val_dataloaders=loader)
    trainer.test(model, dataloaders=loader)
    assert trainer.global_step == 2
    assert torch.isfinite(model.model.weight)
    assert not torch.equal(model.model.weight, initial)
    assert all(torch.isfinite(value) for value in trainer.callback_metrics.values())


def test_empty_stress_does_not_update_metrics_or_loss():
    mode = "train"
    model = _module()
    energy = torch.ones(1, requires_grad=True)
    forces = torch.ones(2, 3, requires_grad=True)
    empty = torch.empty(0, 3, 3)
    args = (
        energy,
        forces,
        empty,
        torch.zeros(1),
        torch.zeros(2, 3),
        empty,
        torch.tensor([2]),
    )
    losses = model.compute_loss(*args)
    assert "train/loss_stress" not in losses
    assert torch.isfinite(losses["train/loss_total"])
    losses["train/loss_total"].backward()
    assert energy.grad.abs().sum() > 0
    assert forces.grad.abs().sum() > 0
    metric = model.stress_metric[f"metrics_{mode}"]
    metrics = model.compute_metrics(*args, mode)
    assert f"{mode}/mae_s" not in metrics
    assert not metric.update_called
    # A later labeled batch must still update the stress metric normally.
    args = list(args)
    args[2], args[5] = torch.ones(1, 3, 3), torch.zeros(1, 3, 3)
    model.compute_metrics(*args, mode)
    assert metric.compute() == 1


def _json_dataset(tmp_path, stress, cell=None, omit_stress=False):
    import json

    from carnet.data.dataset import DatasetIP

    source = tmp_path / "data.json"
    row = dict(
        coords=[[0, 0, 0], [1, 0, 0]],
        atomic_number=[14, 14],
        energy=0.0,
        forces=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        stress=stress,
        cell=cell,
    )
    if omit_stress:
        del row["stress"]
    source.write_text(json.dumps([row, row]))

    return DatasetIP(
        source, ["energy", "forces", "stress"], species_map=SpeciesMap([14])
    )


def test_integer_zero_stress_trains(tmp_path):
    dataset = _json_dataset(tmp_path, [[0, 0, 0]] * 3, cell=torch.eye(3).tolist())
    batch = next(iter(DataLoader(dataset, batch_size=2)))
    assert batch.y["stress"].dtype == batch.pos.dtype
    assert batch.y["has_stress_label"].all()
    model = _module()
    model.log_dict = lambda *args, **kwargs: None
    model.training_step(batch, 0).backward()
    assert torch.isfinite(model.model.weight.grad)


@pytest.mark.parametrize("omit_stress", [False, True])
def test_missing_json_stress_reaches_startup_error(tmp_path, omit_stress):
    with pytest.warns(UserWarning):
        dataset = _json_dataset(tmp_path, None, omit_stress=omit_stress)
    assert not dataset[0].y["has_stress_label"].any()
    trainer = _trainer(tmp_path)
    with pytest.raises(ValueError, match="no stress labels"):
        trainer.fit(_module(), train_dataloaders=DataLoader(dataset, batch_size=1))
    assert trainer.global_step == 0


def test_unlabeled_json_validation_without_cell(tmp_path):
    with pytest.warns(UserWarning):
        dataset = _json_dataset(tmp_path, None)
    model = _module()
    trainer = _trainer(tmp_path)
    trainer.fit(
        model,
        train_dataloaders=DataLoader([_data(True)], batch_size=1),
        val_dataloaders=DataLoader(dataset, batch_size=1),
    )
    assert all(torch.isfinite(value) for value in trainer.callback_metrics.values())
    assert "val/mae_s" not in trainer.callback_metrics
    assert "val_ema/mae_s" not in trainer.callback_metrics


@pytest.mark.parametrize("malformed", [1.0, [0, 0, 0]])
def test_json_rejects_malformed_stress(tmp_path, malformed):
    with pytest.raises(ValueError, match="Stress should"):
        _json_dataset(tmp_path, malformed)


@pytest.mark.parametrize("cell", [None, [[0, 0, 0]] * 3])
def test_stress_label_requires_valid_reference_cell(tmp_path, cell):
    with pytest.raises(ValueError, match="cell"):
        _json_dataset(tmp_path, torch.zeros(3, 3).tolist(), cell=cell)


@pytest.mark.parametrize("mode", ["graph", "edge"])
@pytest.mark.parametrize("disabled_source", ["primary", "replay"])
def test_zero_quota_stress_source_does_not_satisfy_startup(
    tmp_path, mode, disabled_source
):
    from torch.utils.data import ConcatDataset

    from carnet.data.sampler import ReplaySampler
    from carnet.training.run import build_dataloader

    primary_labeled = disabled_source == "primary"
    dataset = ConcatDataset([[_data(primary_labeled)], [_data(not primary_labeled)]])
    sampler = ReplaySampler(
        1,
        1,
        primary_samples_per_epoch=int(not primary_labeled),
        replay_samples_per_epoch=int(primary_labeled),
    )
    loader = build_dataloader(
        dataset, batch_size=2, batch_size_mode=mode, sampler=sampler
    )
    trainer = _trainer(tmp_path)
    with pytest.raises(ValueError, match="no stress labels"):
        trainer.fit(_module(), train_dataloaders=loader)
    assert trainer.global_step == 0


@pytest.mark.parametrize("ema", [False, True])
def test_public_stress_prediction_does_not_require_labels(ema):
    model = _module().eval()
    batch = next(iter(DataLoader([_data(True)], batch_size=1)))
    predict = model.forward_ema if ema else model.forward
    expected = predict(batch.clone())
    unlabeled = batch.clone()
    del unlabeled.y
    actual = predict(unlabeled)
    assert expected[2].abs().sum() > 0
    for index in (0, 1, 2):
        torch.testing.assert_close(actual[index], expected[index])
    masked = batch.clone()
    masked.y["has_stress_label"][:] = False
    torch.testing.assert_close(predict(masked)[2], expected[2])


@pytest.mark.parametrize("molecule_first", [False, True])
def test_mixed_json_periodic_and_missing_cell_batches_and_trains(
    tmp_path, molecule_first
):
    import json

    from carnet.data.dataset import DatasetIP

    periodic = dict(
        coords=[[0, 0, 0], [1, 0, 0]],
        atomic_number=[14, 14],
        energy=-0.25,
        forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]],
        cell=[[5, 0, 0], [0, 5, 0], [0, 0, 5]],
        pbc=True,
        stress=[[0.0, 0.0, 0.0]] * 3,
    )
    molecule = {
        key: value for key, value in periodic.items() if key not in ("cell", "pbc")
    }
    del molecule["stress"]
    rows = [molecule, periodic] if molecule_first else [periodic, molecule]
    rows.extend(
        [
            dict(molecule, cell=torch.zeros(3, 3).tolist()),
            dict(molecule, cell=torch.eye(3).tolist()),
        ]
    )
    source = tmp_path / "mixed.json"
    source.write_text(json.dumps(rows))
    with pytest.warns(UserWarning):
        dataset = DatasetIP(
            source,
            ["energy", "forces", "stress"],
            r_cut=2.0,
            save_processed=True,
            species_map=SpeciesMap([14]),
        )
    processed = source.with_suffix(".pt")
    loaded = DatasetIP(
        processed,
        ["energy", "forces", "stress"],
        r_cut=2.0,
        species_map=SpeciesMap([14]),
    )
    model = _module()
    model.log_dict = lambda *args, **kwargs: None
    for graphs in (dataset, loaded):
        batch = next(iter(DataLoader(graphs, batch_size=4)))
        assert batch.y["has_stress_label"].tolist() == [
            not molecule_first,
            molecule_first,
            False,
            False,
        ]
        assert batch.has_input_volume.tolist() == [
            not molecule_first,
            molecule_first,
            False,
            True,
        ]
        for predict in (model, model.forward_ema):
            model.need_stress = False
            energy, forces, stress, _ = predict(batch.clone())
            model.need_stress = True
            assert stress is None
            assert torch.isfinite(energy).all() and torch.isfinite(forces).all()
            boxed = next(iter(DataLoader([graphs[3]], batch_size=1)))
            torch.testing.assert_close(predict(boxed)[2][0, 0, 0], torch.tensor(4.0))
        loss = model.training_step(batch, 0)
        assert torch.isfinite(loss)
        loss.backward()
        assert torch.isfinite(model.model.weight.grad)
    payload = DatasetIP.read_processed(processed)
    start = 3 * int(molecule_first)
    payload["data"]["cell"][start : start + 3].zero_()
    torch.save(payload, processed)
    with pytest.raises(ValueError, match="Regenerate"):
        DatasetIP(processed, ["energy", "forces", "stress"], r_cut=2.0)
    # Missing periodic cells must still be rejected, not silently made molecular.
    molecule["pbc"] = True
    source.write_text(json.dumps([molecule]))
    with pytest.raises(ValueError, match="cell"):
        DatasetIP(source, ["energy", "forces"], r_cut=2.0)


def test_ema_magnetic_forces_without_stress_or_force_objective():
    model = _module(forces_ratio=0.0, magnetic_forces_ratio=1.0).eval()
    data = _data(True)
    data.y["magmom"] = torch.ones_like(data.pos)
    batch = next(iter(DataLoader([data])))
    with_stress = model.forward_ema(batch.clone())
    model.need_stress = False
    energy, forces, stress, magnetic_forces = model.forward_ema(batch)
    assert stress is None
    torch.testing.assert_close(energy, with_stress[0])
    assert forces is None
    torch.testing.assert_close(magnetic_forces, -2 * data.y["magmom"])
