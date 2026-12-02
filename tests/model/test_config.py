import pandas as pd
import pytest
import torch

from carnet.data.data import get_edge_vec_single
from carnet.data.dataset import DatasetIP
from carnet.data.species import SpeciesMap
from carnet.legacy.ip import InteratomicPotential
from carnet.training.config import (
    _build_atomic_energy_shift_from_file,
    check_config,
)
from carnet.training.config_ip import resolve_model_config as resolve_model_config_ip
from carnet.training.config_ip_magnetic import (
    _resolve_magmom_scale_from_scratch,
    resolve_model_config,
)


def test_check_config_rejects_ratio_without_target():
    config = {
        "loss": {"stress_ratio": 1.0},
        "data": {"target_names": ["energy", "forces"]},
    }
    with pytest.raises(ValueError, match="stress_ratio"):
        check_config(config)


def test_auto_shift_warns_and_fills_absent_elements(tmp_path):
    path = tmp_path / "carbon.json"
    pd.DataFrame(
        [{"atomic_number": [6], "coords": [[0, 0, 0]], "energy": 0.0}]
    ).to_json(path)
    config = {
        "data": {"atomic_number": [6, 26], "r_cut": 5.0},
        "model": {"atomic_energy_shift": "auto", "num_average_neigh": 1.0},
    }
    with pytest.warns(UserWarning, match=r"\[26\].*absent"):
        params = resolve_model_config_ip(config, DatasetIP(path, ["energy"]))["model"]
    assert params["atomic_energy_shift"] == {6: 0.0, 26: 0.0}
    model = InteratomicPotential(
        F=2, feature_max_L=0, polyadics_max_L=0, num_layers=1, **params
    )
    torch.testing.assert_close(model.readout.atomic_shift, torch.tensor([0.0, 0.0]))


def test_shift_file_from_scratch_builds_full_tensor(tmp_path):
    shift_path = tmp_path / "shift.json"
    pd.DataFrame({"atomic_number": [13, 26], "energy": [-5.0, -3.0]}).to_json(
        shift_path
    )
    config = {
        "data": {"atomic_number": [13, 26], "r_cut": 5.0},
        "model": {
            "atomic_energy_shift": str(shift_path),
            "atomic_energy_scale": None,
            "num_average_neigh": None,
        },
    }

    updated = resolve_model_config_ip(config, dataset=None)
    shift = updated["model"]["atomic_energy_shift"]

    assert set(shift) == {13, 26}
    assert shift[13] == -5.0
    assert shift[26] == -3.0


def test_shift_file_from_scratch_requires_all_species(tmp_path):
    shift_path = tmp_path / "shift.json"
    pd.DataFrame({"atomic_number": [13], "energy": [-5.0]}).to_json(shift_path)
    config = {
        "data": {"atomic_number": [13, 26], "r_cut": 5.0},
        "model": {
            "atomic_energy_shift": str(shift_path),
            "atomic_energy_scale": None,
            "num_average_neigh": None,
        },
    }

    with pytest.raises(ValueError, match=r"does not provide values.*\[26\]"):
        resolve_model_config_ip(config, dataset=None)


def test_shift_file_finetune_requires_all_dataset_species(tmp_path):
    class Dataset:
        def get_atomic_number(self):
            return [13, 26]

    shift_path = tmp_path / "shift.json"
    pd.DataFrame({"atomic_number": [13], "energy": [-5.0]}).to_json(shift_path)
    base_config = {
        "model": {
            "atomic_energy_shift": {13: 1.0, 26: 1.0},
            "atomic_energy_scale": torch.tensor(1.0),
            "num_average_neigh": torch.tensor(4.0),
        }
    }
    config = {
        "data": {"atomic_number": [13, 26], "r_cut": 5.0},
        "model": {
            "atomic_energy_shift": str(shift_path),
            "atomic_energy_scale": None,
            "num_average_neigh": None,
        },
    }

    with pytest.raises(ValueError, match=r"dataset species.*\[26\]"):
        resolve_model_config_ip(config, dataset=Dataset(), base_config=base_config)


def test_resolve_with_base_overrides_magnetic_shift(tmp_path):
    """Fine-tuning recomputes a global cutoff and replaces the magnetic shift."""

    class Dataset:
        def get_atomic_number(self):
            return [13]

        def get_magmom_value_range(self, atomic_numbers, fill_absent_with_global=False):
            return {"global_max": 2.0}

    shift_path = tmp_path / "shift.json"
    pd.DataFrame({"atomic_number": [13, 26], "energy": [-5.0, -9.0]}).to_json(
        shift_path
    )
    pretrained_shift = {13: [1.0], 26: [1.0]}
    config_ckpt = {
        "model": {
            "m_cut": torch.tensor(3.0),
            "atomic_energy_shift_basis_degree": 0,
            "atomic_energy_shift": pretrained_shift,
            "atomic_energy_scale": torch.tensor(1.0),
            "num_average_neigh": torch.tensor(4.0),
        }
    }
    config = {
        "data": {"atomic_number": [13, 26], "r_cut": 5.0},
        "model": {
            "m_cut": "auto_global",
            "atomic_energy_shift": str(shift_path),
            "atomic_energy_scale": None,
            "num_average_neigh": None,
        },
    }

    updated = resolve_model_config(config, dataset=Dataset(), base_config=config_ckpt)
    shift = updated["model"]["atomic_energy_shift"]

    torch.testing.assert_close(updated["model"]["m_cut"], torch.tensor(2.3))
    assert set(shift) == {13, 26}
    assert shift[13] == [-5.0]
    assert shift[26] == pretrained_shift[26]


def test_resolve_with_base_recomputes_per_species_m_cut():
    class Dataset:
        def get_atomic_number(self):
            return [13]

        def get_magmom_value_range(self, atomic_numbers):
            per_species_max = torch.full((27,), 2.0)
            per_species_max[13] = 1.0
            per_species_max[26] = 2.0

            return {"per_species_max": per_species_max}

        def get_root_mean_square_force(self):
            return torch.tensor(0.5)

    checkpoint_cutoff = torch.ones(27)
    base_config = {
        "model": {
            "m_cut": checkpoint_cutoff,
            "atomic_energy_shift": {13: 0.0, 26: 0.0},
            "atomic_energy_scale": torch.tensor(1.0),
            "num_average_neigh": torch.tensor(4.0),
        }
    }
    config = {
        "data": {
            "atomic_number": [13, 26],
            "r_cut": 5.0,
            "target_names": ["energy", "forces"],
        },
        "model": {
            "m_cut": "auto_per_species",
            "atomic_energy_shift": None,
            "atomic_energy_scale": "auto",
            "num_average_neigh": None,
        },
    }

    updated = resolve_model_config(config, dataset=Dataset(), base_config=base_config)

    expected = torch.ones(27)
    expected[13] = 1.2
    torch.testing.assert_close(updated["model"]["m_cut"], expected)
    torch.testing.assert_close(
        updated["model"]["atomic_energy_scale"], torch.tensor(0.5)
    )


def test_resolve_with_base_recomputes_magmom_scale():
    """`magmom_scale: auto` recomputes the scale from the finetuning dataset using the
    checkpoint's `magmom_polyadics_mode`; `m_cut: null` reuses the checkpoint."""

    class Dataset:
        def get_atomic_number(self):
            return [13]

        def get_magmom_rms_per_species(self, atomic_numbers):
            scale = torch.zeros(27)
            scale[13] = 1.5
            scale[26] = 2.5

            return scale

    base_config = {
        "model": {
            "m_cut": torch.ones(27),
            "magmom_scale": torch.zeros(27),
            "magmom_polyadics_mode": "by_species",
            "atomic_energy_shift": {13: 0.0, 26: 0.0},
            "atomic_energy_scale": torch.tensor(1.0),
            "num_average_neigh": torch.tensor(4.0),
        }
    }
    config = {
        "data": {
            "atomic_number": [13, 26],
            "r_cut": 5.0,
            "target_names": ["energy", "forces"],
        },
        "model": {
            "m_cut": None,
            "magmom_scale": "auto",
            "atomic_energy_shift": None,
            "atomic_energy_scale": None,
            "num_average_neigh": None,
        },
    }

    updated = resolve_model_config(config, dataset=Dataset(), base_config=base_config)

    expected = torch.zeros(27)
    expected[13] = 1.5
    torch.testing.assert_close(updated["model"]["magmom_scale"], expected)
    torch.testing.assert_close(updated["model"]["m_cut"], torch.ones(27))


def test_from_scratch_numeric_magmom_scale_skips_dataset_statistics():
    """A numeric `magmom_scale` is used as given; all-zero moments would give scale 0."""

    class ZeroMagmomDataset:
        def get_magmom_rms(self):
            raise ValueError("All magnetic moments in the dataset are zero")

    scale = _resolve_magmom_scale_from_scratch(
        1.0, "by_dataset", ZeroMagmomDataset(), [26]
    )
    torch.testing.assert_close(scale, torch.tensor(1.0))


def test_shift_file_reads_magnetic_coefficients(tmp_path):
    """A degree-1 magnetic shift file supplies the linear coefficient of each element."""
    shift_path = tmp_path / "shift.json"
    pd.DataFrame({"atomic_number": [26], "energy": [-7.0], "energy_1": [0.5]}).to_json(
        shift_path
    )

    shift = _build_atomic_energy_shift_from_file(
        str(shift_path), [13, 26], [26], True, 1
    )

    assert set(shift) == {13, 26}
    assert shift[26] == [-7.0, 0.5]
    assert shift[13] == [0.0, 0.0]

    with pytest.raises(ValueError, match="energy_1"):
        _build_atomic_energy_shift_from_file(str(shift_path), [13, 26], [26], True, 0)


def test_resolve_with_base_numeric_magmom_scale_skips_dataset():
    """A numeric `magmom_scale` replaces the shared checkpoint scale and the dataset
    is not read."""

    class Dataset:
        def get_atomic_number(self):
            return [26]

    base_config = {
        "model": {
            "m_cut": torch.ones(27),
            "magmom_scale": torch.tensor(1.0),
            "magmom_polyadics_mode": "by_dataset",
            "atomic_energy_shift": {13: 0.0, 26: 0.0},
            "atomic_energy_scale": torch.tensor(1.0),
            "num_average_neigh": torch.tensor(4.0),
        }
    }
    config = {
        "data": {"atomic_number": [26], "r_cut": 5.0, "target_names": ["energy"]},
        "model": {
            "m_cut": None,
            "magmom_scale": 1.0413,
            "atomic_energy_shift": None,
            "atomic_energy_scale": None,
            "num_average_neigh": None,
        },
    }

    updated = resolve_model_config(config, dataset=Dataset(), base_config=base_config)

    torch.testing.assert_close(updated["model"]["magmom_scale"], torch.tensor(1.0413))


def test_zero_force_auto_scale_preserves_energy_gradient(tmp_path):
    path = tmp_path / "dimers.json"
    targets = ["energy", "forces"]
    pd.DataFrame(
        [
            dict(
                atomic_number=[14, 14],
                coords=[[0.0, 0.0, 0.0], [r, 0.0, 0.0]],
                energy=e,
                forces=[[0.0, 0.0, 0.0]] * 2,
            )
            for r, e in [(1.5, -1.0), (2.0, 1.0)]
        ]
    ).to_json(path)
    dataset = DatasetIP(path, targets, r_cut=3.0, species_map=SpeciesMap([14]))
    config = dict(
        data=dict(atomic_number=[14], r_cut=3.0, target_names=targets),
        model=dict(
            F=4,
            feature_max_L=1,
            polyadics_max_L=1,
            num_layers=1,
            atomic_energy_scale="auto",
        ),
    )
    params = resolve_model_config_ip(config, dataset)["model"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        model = InteratomicPotential(**params)
    energies = []
    for graph in dataset:
        energy, _ = model(
            get_edge_vec_single(
                graph.pos, graph.shift_vector, graph.cell, graph.edge_index
            ),
            graph.edge_index,
            graph.atom_type,
            graph.num_atoms,
        )
        energies.append(energy)
    gap = energies[1] - energies[0]
    target = dataset[1].y["energy"] - dataset[0].y["energy"]
    (gap - target).square().backward()
    grads = torch.cat(
        [p.grad.flatten() for p in model.backbone.parameters() if p.grad is not None]
    )
    assert torch.isfinite(grads).all()
    assert grads.abs().max() > 0
    assert params["atomic_energy_scale"].item() == 1.0
