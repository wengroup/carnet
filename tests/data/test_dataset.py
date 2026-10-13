import pytest
import torch

from carnet.data.dataset import DatasetIP


def test_get_atomic_number(dataset):
    assert dataset.get_atomic_number() == [6, 14]

    assert torch.allclose(dataset.get_mean_atomic_energy(), torch.tensor(-4.2591))

    assert torch.allclose(
        dataset.get_root_mean_square_force(), torch.tensor(0.6932), atol=1e-4
    )

    assert torch.allclose(dataset.get_num_average_neigh(), torch.tensor(28.0))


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

    dataset = DatasetIP(
        filename=filename,
        target_names=("energy", "magmom"),
        root=tmp_path / "dataset",
        log=False,
        column_names={"coords": "positions", "magmom": "magmom_ddec6"},
    )

    config = dataset[0]

    assert torch.allclose(config.pos, torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    assert torch.allclose(
        config.y["magmom"], torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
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


def test_processed_prefix_separates_same_basename_caches(tmp_path):
    first_source = tmp_path / "first" / "train.json"
    second_source = tmp_path / "second" / "train.json"
    first_source.parent.mkdir()
    second_source.parent.mkdir()
    row = """
  {
    "coords": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
    "atomic_number": [26, 26],
    "energy": -1.0
  }
"""
    first_source.write_text(f"[{row}]", encoding="utf-8")
    second_source.write_text(f"[{row}, {row}]", encoding="utf-8")
    cache_root = tmp_path / "cache"

    primary = DatasetIP(
        filename=first_source,
        target_names=("energy",),
        root=cache_root,
        log=False,
        processed_prefix="primary",
    )
    replay = DatasetIP(
        filename=second_source,
        target_names=("energy",),
        root=cache_root,
        log=False,
        processed_prefix="replay",
    )

    assert primary.processed_paths[0] != replay.processed_paths[0]
    assert len(primary) == 1
    assert len(replay) == 2


class _FakeConfig:
    """Minimal stand-in exposing the attributes get_magmom_value_range reads."""

    def __init__(self, atomic_number, magmom):
        self._atomic_number = torch.tensor(atomic_number)
        self.y = {"magmom": torch.tensor(magmom)}

    def __getitem__(self, key):
        assert key == "atomic_number"
        return self._atomic_number


def test_get_magmom_value_range_vector():
    """Non-collinear (3-vector) magmom → range over the magnitude ‖m‖."""
    configs = [
        _FakeConfig([26, 26, 13], [[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 0.0]]),
    ]
    stats = DatasetIP.get_magmom_value_range(configs, atomic_numbers=[13, 26])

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
        _FakeConfig([26, 26, 13], [[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 2.0]]),
    ]
    rms = DatasetIP.get_magmom_rms_per_species(
        configs, atomic_numbers=[13, 26], floor_fraction=0.0
    )

    assert rms.shape == (27,)
    assert torch.allclose(rms[13], torch.tensor(2.0))
    assert torch.allclose(rms[26], torch.sqrt(torch.tensor(12.5)))


def test_get_magmom_value_range_fill_absent_with_global():
    """The ``fill_absent_with_global`` flag controls how slots for species not seen
    in the data are populated: ``-inf``/``+inf`` sentinels (default) or the global
    extreme (opt-in, used downstream as model buffers)."""
    configs = [
        _FakeConfig([26, 26, 13], [[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 0.0]]),
    ]
    # Z=14 (Si) is absent from the data.
    sentinels = DatasetIP.get_magmom_value_range(configs, atomic_numbers=[13, 26])
    assert sentinels["per_species_max"][14].isneginf()
    assert sentinels["per_species_min"][14].isposinf()

    filled = DatasetIP.get_magmom_value_range(
        configs, atomic_numbers=[13, 26], fill_absent_with_global=True
    )
    assert filled["per_species_max"][14] == filled["global_max"]
    assert filled["per_species_min"][14] == filled["global_min"]


def test_get_magmom_value_range_collinear():
    """Collinear (1-D) magmom → range over the magnitude |m|."""
    configs = [
        _FakeConfig([26, 26, 13], [2.0, -3.0, 0.5]),
    ]
    stats = DatasetIP.get_magmom_value_range(configs, atomic_numbers=[13, 26])

    assert stats["per_species_max"][26] == 3.0
    assert stats["per_species_min"][26] == 2.0
    assert stats["global_max"] == 3.0
