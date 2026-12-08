from pathlib import Path

import pytest
import torch

import carnet
from carnet.data.dataset import (
    DatasetIP,
    DatasetIPMagnetic,
    DatasetMultiTask,
    DatasetTensor,
)
from carnet.data.species import SpeciesMap


def test_sic_dataset_statistics():
    filename = Path(carnet.__file__).parents[2] / "examples" / "dataset" / "SiC.json"

    dataset = DatasetIP(
        filename=filename,
        target_names=("energy", "forces"),
        species_map=SpeciesMap([14, 6]),
        log=False,
    )

    assert dataset.get_atomic_number() == [6, 14]

    assert torch.allclose(dataset.get_mean_atomic_energy(), torch.tensor(-4.2591))

    assert torch.allclose(
        dataset.get_root_mean_square_force(), torch.tensor(0.6932), atol=1e-4
    )

    assert torch.allclose(dataset.get_num_average_neigh(), torch.tensor(28.0))


def test_integer_energy_and_forces_support_backward(tmp_path, processed_file):
    source = tmp_path / "dimer.json"
    source.write_text(
        '[{"atomic_number":[14,14],"coords":[[0,0,0],[2,0,0]],'
        '"energy":-1,"forces":[[0,0,0],[0,0,0]]}]'
    )
    targets = ["energy", "forces"]
    raw = DatasetIP(source, targets, save_processed=True)
    restored = DatasetIP(processed_file("dimer"), targets)
    for dataset in (raw, restored):
        for label in dataset[0].y.values():
            assert label.dtype == torch.get_default_dtype()
            prediction = torch.ones_like(label, requires_grad=True)
            torch.nn.functional.mse_loss(prediction, label).backward()
            assert torch.isfinite(prediction.grad).all()


def test_dataset_ip_reads_mapped_json_columns(tmp_path):
    filename = tmp_path / "mapped.json"
    filename.write_text(
        """
[
  {
    "positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
    "atomic_number": [26, 26],
    "energy": -1.0,
    "magmom_ddec6": [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]
  }
]
""",
        encoding="utf-8",
    )

    dataset = DatasetIPMagnetic(
        filename=filename,
        target_names=("energy",),
        root=tmp_path / "dataset",
        log=False,
        column_names={"coords": "positions", "magmom": "magmom_ddec6"},
    )

    config = dataset[0]

    assert torch.allclose(config.pos, torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    assert torch.allclose(
        config.magmom, torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    )


def test_collinear_input_component_survives_processed_roundtrip(
    tmp_path, processed_file
):
    import json

    source = tmp_path / "moments.json"
    source.write_text(
        json.dumps(
            [
                dict(
                    coords=[[0, 0, 0], [1, 0, 0]],
                    atomic_number=[26, 26],
                    energy=0,
                    magmom=[[1, 2, -3], [4, 5, 6]],
                    magnetic_forces=[[7, 8, 9], [10, 11, -12]],
                )
            ]
        )
    )
    options = dict(
        target_names=["energy", "magnetic_forces"],
        collinear=True,
        magmom_format="z",
        magnetic_forces_format="z",
    )
    raw = DatasetIPMagnetic(source, save_processed=True, **options)
    loaded = DatasetIPMagnetic(processed_file("moments"), **options)
    for dataset in (raw, loaded):
        graph = dataset[0]
        assert set(graph.y) == {"energy", "magnetic_forces"}
        torch.testing.assert_close(graph.magmom, torch.tensor([-3.0, 6.0]))
        torch.testing.assert_close(
            graph.y["magnetic_forces"], torch.tensor([9.0, -12.0])
        )
    with pytest.raises(ValueError):
        DatasetIPMagnetic(source, **(options | {"magmom_format": "scalar"}))
    with pytest.raises(ValueError):
        DatasetIPMagnetic(
            processed_file("moments"),
            **(options | {"magmom_format": "x", "magnetic_forces_format": "x"}),
        )


def test_dataset_rejects_unknown_column_name_key(tmp_path):
    filename = tmp_path / "mapped.json"
    filename.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported keys"):
        DatasetIP(
            filename=filename,
            target_names=("energy",),
            root=tmp_path / "dataset",
            log=False,
            column_names={"magmmo": "magmom_ddec6"},
        )


def _write_source(path, energy=1.0):
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            [
                {
                    "coords": [[0, 0, 0], [1, 0, 0], [3, 0, 0]],
                    "atomic_number": [26, 26, 26],
                    "energy": energy,
                    "other_energy": 9.0,
                }
            ]
        )
    )


def test_json_always_reprocesses_source_and_settings(tmp_path, processed_file):
    source = tmp_path / "train.json"
    _write_source(source)
    first = DatasetIP(source, ["energy"], r_cut=2.1, save_processed=True)
    assert first[0].edge_index.shape[1] == 4
    _write_source(source, energy=5.0)
    changed = DatasetIP(source, ["energy"], r_cut=4.0)
    assert changed[0].edge_index.shape[1] == 6
    assert changed[0].y["energy"].item() == 5.0
    mapped = DatasetIP(source, ["energy"], column_names={"energy": "other_energy"})
    assert mapped[0].y["energy"].item() == 9.0
    other = tmp_path / "other" / "train.json"
    _write_source(other, energy=7.0)
    assert DatasetIP(other, ["energy"])[0].y["energy"].item() == 7.0
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "other",
        "processed",
        "train.json",
    ]


def test_processed_roundtrip_with_model_species(tmp_path, processed_file):
    from torch_geometric.loader import DataLoader

    from carnet.training.config import _read_atomic_numbers

    source = tmp_path / "train.json"
    _write_source(source)
    original = DatasetIP(source, ["energy"], save_processed=True)
    output = processed_file("train")
    source.unlink()
    assert "atom_type" not in DatasetIP.read_processed(output)["data"]
    restored = DatasetIP(output, ["energy"], species_map=SpeciesMap([26, 6]))
    assert restored[0].atom_type.tolist() == [1, 1, 1]
    assert _read_atomic_numbers(output, "atomic_number") == [26]
    assert torch.equal(restored[0].edge_index, original[0].edge_index)
    assert torch.equal(restored[0].y["energy"], original[0].y["energy"])
    assert next(iter(DataLoader(restored, batch_size=1))).num_graphs == 1
    with pytest.raises(ValueError):
        DatasetIP(output, ["energy"], r_cut=4.0)
    with pytest.raises(ValueError):
        DatasetIP(output, ["energy", "forces"])
    saved_bytes = output.read_bytes()
    with pytest.warns(UserWarning, match="already processed"):
        loaded = DatasetIP(output, ["energy"], save_processed=True)
    assert loaded[0].y["energy"].item() == original[0].y["energy"].item()
    assert output.read_bytes() == saved_bytes


def test_saving_never_overwrites_and_rejects_legacy_files(tmp_path, processed_file):
    source = tmp_path / "train.json"
    _write_source(source)
    DatasetIP(source, ["energy"], save_processed=True)
    output = processed_file("train")
    output.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        DatasetIP(source, ["energy"], save_processed=True)
    assert output.read_bytes() == b"existing"
    torch.save(({}, {}), output)
    with pytest.raises(ValueError):
        DatasetIP(output, ["energy"])
    with pytest.raises(ValueError):
        DatasetIP(tmp_path / "train.csv", ["energy"])


class _FakeConfig:
    """Minimal stand-in exposing the attributes get_magmom_value_range reads."""

    def __init__(self, atomic_number, magmom):
        self._atomic_number = torch.tensor(atomic_number)
        self.magmom = torch.tensor(magmom)

    def __getitem__(self, key):
        assert key == "atomic_number"
        return self._atomic_number


@pytest.mark.parametrize("collinear", [False, True])
def test_magnetic_one_body_fit(tmp_path, collinear):
    import json

    # Known degree-one energies: oxygen 1 + 4x, iron -2 + 8x,
    # where x is the squared moment in units of the species cutoff.
    rows = []
    for z, magnitude, energy in [
        (8, 0, 1),
        (8, 1, 2),
        (8, 2, 5),
        (26, 0, -2),
        (26, 2, 0),
        (26, 4, 6),
    ]:
        moment = -magnitude if collinear else [0.6 * magnitude, -0.8 * magnitude, 0]
        rows.append(
            dict(atomic_number=[z], coords=[[0, 0, 0]], magmom=[moment], energy=energy)
        )
    source = tmp_path / "moments.json"
    source.write_text(json.dumps(rows))
    dataset = DatasetIPMagnetic(
        source,
        ["energy"],
        collinear=collinear,
        magmom_format="scalar" if collinear else None,
    )
    cutoffs = torch.ones(27)
    cutoffs[8], cutoffs[26] = 2, 4
    weights, energies = dataset.get_linear_fit_atomic_energy_magnetic(1, cutoffs)

    torch.testing.assert_close(torch.tensor(weights[8]), torch.tensor([1.0, 4.0]))
    torch.testing.assert_close(torch.tensor(weights[26]), torch.tensor([-2.0, 8.0]))
    torch.testing.assert_close(
        energies, torch.tensor([row["energy"] for row in rows], dtype=energies.dtype)
    )


def test_get_magmom_value_range_vector():
    """Non-collinear (3-vector) magmom → range over the magnitude ‖m‖."""
    configs = [
        _FakeConfig([26, 26, 13], [[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 0.0]]),
    ]
    stats = DatasetIPMagnetic.get_magmom_value_range(configs, atomic_numbers=[13, 26])

    assert stats["per_species_max"].shape == (27,)
    assert stats["per_species_min"].shape == (27,)
    assert stats["per_species_max"][13] == 0.0
    assert stats["per_species_max"][26] == 4.0
    assert stats["per_species_min"][13] == 0.0
    assert stats["per_species_min"][26] == 3.0
    assert stats["global_max"] == 4.0
    assert stats["global_min"] == 0.0


def test_get_magmom_rms_per_species_is_atomic_number_indexed():
    configs = [
        _FakeConfig([26, 26, 13], [[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 0.0]]),
    ]
    rms = DatasetIPMagnetic.get_magmom_rms_per_species(
        configs, atomic_numbers=[8, 13, 26], floor_fraction=0.1
    )

    assert rms.shape == (27,)
    assert torch.allclose(rms[13], 0.1 * torch.sqrt(torch.tensor(25.0 / 3)))
    assert torch.allclose(rms[26], torch.sqrt(torch.tensor(12.5)))


def test_get_magmom_value_range_fill_absent_with_global():
    """The ``fill_absent_with_global`` flag controls how slots for species not seen
    in the data are populated: ``-inf``/``+inf`` sentinels (default) or the global
    extreme (opt-in, used downstream as model buffers)."""
    configs = [
        _FakeConfig([26, 26, 13], [[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 0.0]]),
    ]
    # Z=14 (Si) is absent from the data.
    sentinels = DatasetIPMagnetic.get_magmom_value_range(
        configs, atomic_numbers=[13, 26]
    )
    assert sentinels["per_species_max"][14].isneginf()
    assert sentinels["per_species_min"][14].isposinf()

    filled = DatasetIPMagnetic.get_magmom_value_range(
        configs, atomic_numbers=[13, 26], fill_absent_with_global=True
    )
    assert filled["per_species_max"][14] == filled["global_max"]
    assert filled["per_species_min"][14] == filled["global_min"]


def test_get_magmom_value_range_collinear():
    """Collinear (1-D) magmom → range over the magnitude |m|."""
    configs = [
        _FakeConfig([26, 26, 13], [2.0, -3.0, 0.5]),
    ]
    stats = DatasetIPMagnetic.get_magmom_value_range(configs, atomic_numbers=[13, 26])

    assert stats["per_species_max"][26] == 3.0
    assert stats["per_species_min"][26] == 2.0
    assert stats["global_max"] == 3.0


def test_training_loaders_save_and_reload_processed_splits(tmp_path, processed_file):
    import json

    from carnet.training.config import _resolve_data_from_scratch
    from carnet.training.run import get_dataloaders

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    source = raw_dir / "train.json"
    _write_source(source)
    rows = json.loads(source.read_text())
    source.write_text(json.dumps(rows * 2))
    settings = dict(
        atomic_number=[26],
        r_cut=5.0,
        target_names=["energy"],
        train_batch_size=2,
        val_batch_size=2,
        test_batch_size=2,
    )
    val_source, test_source = raw_dir / "val.json", raw_dir / "test.json"
    val_source.write_text(source.read_text())
    test_source.write_text(source.read_text())
    original = get_dataloaders(
        trainset_filename=source,
        valset_filename=val_source,
        testset_filename=test_source,
        save_processed=True,
        **settings,
    )
    assert sorted(p.name for p in raw_dir.iterdir()) == [
        "test.json",
        "train.json",
        "val.json",
    ]
    paths = {split: processed_file(split) for split in ("train", "val", "test")}
    source.unlink()
    config = {"data": {"trainset_filename": paths["train"]}}
    assert _resolve_data_from_scratch(config)["data"]["atomic_number"] == [26]
    restored = get_dataloaders(
        trainset_filename=paths["train"],
        valset_filename=paths["val"],
        testset_filename=paths["test"],
        **settings,
    )
    for before, after in zip(original, restored):
        batch_before, batch_after = next(iter(before)), next(iter(after))
        assert batch_after.num_graphs == 2
        assert torch.equal(batch_before.edge_index, batch_after.edge_index)
        assert torch.equal(batch_before.atom_type, batch_after.atom_type)
        assert torch.equal(batch_before.y["energy"], batch_after.y["energy"])


def test_training_loaders_mix_json_and_processed_inputs(tmp_path, processed_file):
    from carnet.training.run import get_dataloaders

    train = tmp_path / "train.json"
    val = tmp_path / "val.json"
    test = tmp_path / "test.json"
    for source in (train, val, test):
        _write_source(source)
    DatasetIP(val, ["energy"], save_processed=True)
    val_pt = processed_file("val")
    saved_bytes = val_pt.read_bytes()
    with pytest.warns(UserWarning, match="already processed"):
        loaders = get_dataloaders(
            atomic_number=[26],
            r_cut=5.0,
            target_names=["energy"],
            trainset_filename=train,
            valset_filename=val_pt,
            testset_filename=test,
            train_batch_size=1,
            val_batch_size=1,
            test_batch_size=1,
            save_processed=True,
        )
    assert all(next(iter(loader)).num_graphs == 1 for loader in loaders)
    assert processed_file("train").exists()
    assert processed_file("test").exists()
    assert val_pt.read_bytes() == saved_bytes


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("targets", [["energy"], ["energy", "stress"]])
def test_processed_target_subset_matches_json(tmp_path, processed_file, count, targets):
    import json

    from torch_geometric.loader import DataLoader

    source = tmp_path / "train.json"
    _write_source(source)
    rows = json.loads(source.read_text())
    rows[0].update(
        cell=torch.eye(3).tolist(), magmom=[[1, 0, 0]] * 3, stress=[[0, 0, 0]] * 3
    )
    source.write_text(json.dumps(rows * count))
    DatasetIPMagnetic(source, ["energy", "stress"], save_processed=True)
    raw = DatasetIPMagnetic(source, targets)
    loaded = DatasetIPMagnetic(processed_file("train"), targets)
    for dataset in (raw, loaded):
        batch = next(iter(DataLoader(dataset, batch_size=count)))
        expected = set(targets) | (
            {"has_stress_label"} if "stress" in targets else set()
        )
        torch.testing.assert_close(
            batch.magmom, torch.tensor([[1.0, 0.0, 0.0]] * (3 * count))
        )
        assert set(batch.y) == expected
        assert set(dataset[0].y) == expected
    for key in raw[0].y:
        assert torch.equal(raw[0].y[key], loaded[0].y[key])


def test_repeated_source_saves_once_and_protects_existing_output(
    tmp_path, processed_file
):
    from carnet.training.run import get_dataloaders

    source = tmp_path / "train.json"
    _write_source(source)
    replay = tmp_path / "replay" / "train.json"
    _write_source(replay, energy=7.0)
    settings = dict(
        atomic_number=[26],
        r_cut=5.0,
        target_names=["energy"],
        trainset_filename=source,
        valset_filename=source,
        testset_filename=source.parent / "." / source.name,
        train_batch_size=1,
        val_batch_size=1,
        test_batch_size=1,
        save_processed=True,
        sampling={"mode": "replay", "replay_trainset_filename": str(replay)},
    )
    loaders = get_dataloaders(**settings)
    assert all(next(iter(loader)).num_graphs == 1 for loader in loaders)
    outputs = sorted((tmp_path / "processed").glob("train_processed_*.pt"))
    energies = [DatasetIP(path, ["energy"])[0].y["energy"].item() for path in outputs]
    assert sorted(energies) == [1.0, 7.0]
    saved_bytes = [path.read_bytes() for path in outputs]
    with pytest.raises(FileExistsError):
        get_dataloaders(**settings)
    assert [path.read_bytes() for path in outputs] == saved_bytes


def test_failed_save_leaves_no_final_file_and_can_retry(
    tmp_path, processed_file, monkeypatch
):
    source = tmp_path / "train.json"
    _write_source(source)

    def interrupted_save(payload, stream):
        stream.write(b"partial")
        raise OSError("injected write failure")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", interrupted_save)
        with pytest.raises(OSError):
            DatasetIP(source, ["energy"], save_processed=True)
    assert list((tmp_path / "processed").iterdir()) == []
    DatasetIP(source, ["energy"], save_processed=True)
    assert DatasetIP(processed_file("train"), ["energy"])[0].y["energy"].item() == 1.0


@pytest.mark.parametrize("dataset_cls", [DatasetTensor, DatasetMultiTask])
def test_cellless_tensor_stress_round_trip(tmp_path, processed_file, dataset_cls):
    import json

    source = tmp_path / "tensor.json"
    row = dict(
        coords=[[0, 0, 0], [1, 0, 0]], atomic_number=[14, 14], stress=[[1, 0, 0]] * 3
    )
    source.write_text(json.dumps([row]))
    raw = dataset_cls(
        source, ["stress"], save_processed=True, species_map=SpeciesMap([14])
    )
    loaded = dataset_cls(
        processed_file("tensor"),
        ["stress"],
        species_map=SpeciesMap([14, 6]),
    )
    assert raw[0].atom_type.tolist() == [0, 0]
    assert loaded[0].atom_type.tolist() == [1, 1]
    assert set(loaded[0].y) == {"stress"}
    torch.testing.assert_close(loaded[0].y["stress"], raw[0].y["stress"])


def test_left_handed_cell_rejected_in_json_and_processed_graph(
    tmp_path, processed_file
):
    import json

    source = tmp_path / "geometry.json"
    row = dict(
        coords=[[0, 0, 0], [1, 0, 0]],
        atomic_number=[1, 1],
        energy=0.0,
        cell=[[4, 0, 0], [0, 4, 0], [0, 0, 4]],
        pbc=True,
    )
    source.write_text(json.dumps([row]))
    DatasetIP(source, ["energy"], save_processed=True)
    processed = processed_file("geometry")
    payload = DatasetIP.read_processed(processed)
    payload["data"]["cell"][0, 0] = -4
    torch.save(payload, processed)
    row["cell"][0][0] = -4
    source.write_text(json.dumps([row]))
    for path in (source, processed):
        with pytest.raises(ValueError, match="determinant"):
            DatasetIP(path, ["energy"])


def test_periodic_slab_requires_full_rank_cell(tmp_path):
    import json

    slab = dict(
        coords=[[0, 0, 0], [0.8, 0, 0]],
        atomic_number=[1, 1],
        energy=-1.0,
        forces=[[0.1, 0, 0], [-0.1, 0, 0]],
        stress=None,
        cell=[[2, 0, 0], [0, 2, 0], [0, 0, 0]],
        pbc=[True, True, False],
    )
    source = tmp_path / "slab.json"
    source.write_text(json.dumps([slab]))
    targets = ["energy", "forces"]
    with pytest.raises(ValueError, match="cell"):
        DatasetIP(source, targets, r_cut=1.5)

    slab["cell"][2][2] = 10
    source.write_text(json.dumps([slab]))
    boxed = DatasetIP(source, [*targets, "stress"], r_cut=1.5)[0]
    assert not boxed.y["has_stress_label"].item()
    assert boxed.shift_vector.any()


def test_atomic_scalar_labels_and_species_normalization(tmp_path):
    """Flat labels keep atom order and use independent statistics for each species."""
    import json

    from carnet.data.dataset import DatasetAtomicScalar

    path = tmp_path / "scalar.json"
    rows = [
        dict(atomic_number=[8, 1], coords=[[0, 0, 0], [1, 0, 0]], charge=[9, 1e-8]),
        dict(atomic_number=[1, 1], coords=[[0, 0, 0], [2, 0, 0]], charge=[3e-8, 5e-8]),
    ]
    path.write_text(json.dumps(rows))
    dataset = DatasetAtomicScalar(path, "charge", SpeciesMap([1, 8]), log=False)
    shift, scale = dataset.get_shift_and_scale_tensors()
    torch.testing.assert_close(
        dataset[0].y["charge_natural"]["0"].flatten(),
        torch.tensor([9.0, 1e-8]),
        atol=0,
        rtol=1e-6,
    )
    torch.testing.assert_close(
        shift[0].flatten(), torch.tensor([3e-8, 9.0]), atol=0, rtol=1e-6
    )
    torch.testing.assert_close(
        scale[0].flatten(),
        torch.tensor([(8 / 3) ** 0.5 * 1e-8, 1.0]),
        atol=0,
        rtol=1e-6,
    )
