"""Check Cartesian labels, derived representations and atom ordering."""

import json

import numpy as np
import pytest
import torch
from pymatgen.core.elasticity.elastic import ElasticTensor

from carnet.data.dataset_phys_tensor import (
    DatasetAtomicScalar,
    DatasetStructureTensor,
    TensorConverter,
)
from carnet.data.species import SpeciesMap
from carnet.training.run_phys_tensor import get_dataloaders, get_dataset


def test_elastic_representations(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Distinct normal and shear couplings expose index permutations and shear factors.
    matrix = np.arange(36.0).reshape(6, 6)
    voigt = matrix + matrix.T + 200 * np.eye(6)
    full = np.asarray(ElasticTensor.from_voigt(voigt))
    symmetry = "ijkl=jikl=klij"
    converter = TensorConverter(symmetry)
    cartesian = torch.as_tensor(full, dtype=torch.get_default_dtype()).unsqueeze(0)
    row = {
        "coords": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        "atomic_number": [14, 14],
        "elastic_tensor": full.tolist(),
        "elastic_tensor_natural": {"0": [[[999.0]]]},
    }
    path = tmp_path / "elastic.json"
    path.write_text(json.dumps([row, row]))
    data = dict(
        target_name="elastic_tensor",
        target_symmetry=symmetry,
        r_cut=3.0,
        train_batch_size=2,
        val_batch_size=2,
        test_batch_size=2,
    )

    invalid = tmp_path / "matrix.json"
    invalid.write_text(json.dumps([dict(row, elastic_tensor=voigt.tolist())]))
    with pytest.raises(ValueError) as error:
        get_dataset(invalid, data, atomic=False)
    assert "(3, 3, 3, 3)" in str(error.value) and "(6, 6)" in str(error.value)

    for save in (True, False):
        train, val, _ = get_dataloaders(
            dict(
                data,
                trainset_filename=path,
                valset_filename=path.relative_to(tmp_path),
                testset_filename=path,
                save_processed=save,
            )
        )
        assert train.dataset is val.dataset
        batch = next(iter(train))
        assert train.dataset.signature == {0: 2, 2: 2, 4: 1}
        assert batch.atom_type.tolist() == [0, 0, 0, 0]
        natural = {int(k): v for k, v in batch.y["elastic_tensor_natural"].items()}
        expected = cartesian.expand(2, -1, -1, -1, -1)
        torch.testing.assert_close(
            converter.to_cartesian_tensor(natural), expected, atol=5e-5, rtol=1e-5
        )
        torch.testing.assert_close(batch.y["elastic_tensor"], expected)
        torch.testing.assert_close(
            batch.y["elastic_tensor_voigt"].reshape(2, 6, 6),
            torch.as_tensor(voigt, dtype=cartesian.dtype).expand(2, -1, -1),
        )
        path = next((tmp_path / "processed").glob("*.pt"))


@pytest.mark.parametrize("selector", [[False, True, True], [0, 1, 1]])
def test_shielding_atom_order_and_antisymmetric_part(tmp_path, selector):
    # Distinct off-diagonal entries exercise the rank-one component of shielding.
    tensors = np.arange(36.0).reshape(4, 3, 3)
    rows = [
        dict(
            atomic_number=[8, 1, 1],
            coords=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            atomic_selector=selector,
            shielding_tensor=tensors[:2].tolist(),
        ),
        dict(
            atomic_number=[1, 8],
            coords=[[0, 0, 0], [0, 0, 1]],
            # A missing selector means both atoms have labels.
            shielding_tensor=tensors[2:].tolist(),
        ),
    ]
    path = tmp_path / "shielding.json"
    path.write_text(json.dumps(rows))
    data = dict(
        target_name="shielding_tensor",
        target_symmetry="ij",
        trainset_filename=path,
        valset_filename=path,
        testset_filename=path,
        r_cut=3.0,
        train_batch_size=2,
        val_batch_size=2,
        test_batch_size=2,
    )
    data.update(
        batch_size_mode="edge", train_batch_size=6, eval_batch_size_mode="graph"
    )
    train, val, _ = get_dataloaders(data, atomic=True)
    assert sorted(batch.num_edges for batch in train) == [2, 6]
    batch = next(iter(val))
    pairs = batch.reciprocal
    torch.testing.assert_close(
        batch.edge_vector[pairs.representative_edge],
        -batch.edge_vector[pairs.reverse_edge],
    )
    assert batch.y["atomic_selector"].dtype == torch.bool
    assert batch.y["atomic_selector"].tolist() == [False, True, True, True, True]
    blocks = {int(k): v for k, v in batch.y["shielding_tensor_natural"].items()}
    expected = torch.as_tensor(tensors, dtype=torch.get_default_dtype())
    torch.testing.assert_close(batch.y["shielding_tensor"], expected)
    torch.testing.assert_close(
        TensorConverter("ij").to_cartesian_tensor(blocks), expected
    )

    # A missing tensor must not be broadcast onto the other selected atom.
    rows[0]["shielding_tensor"].pop()
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError):
        get_dataset(path, data, atomic=True)


def test_cellless_tensor_stress_round_trip(tmp_path, processed_file):
    source = tmp_path / "tensor.json"
    row = dict(
        coords=[[0, 0, 0], [1, 0, 0]], atomic_number=[14, 14], stress=[[1, 0, 0]] * 3
    )
    source.write_text(json.dumps([row]))
    raw = DatasetStructureTensor(
        source, "stress", "ij", save_processed=True, species_map=SpeciesMap([14])
    )
    loaded = DatasetStructureTensor(
        processed_file("tensor"),
        "stress",
        "ij",
        species_map=SpeciesMap([14, 6]),
    )
    assert raw[0].atom_type.tolist() == [0, 0]
    assert loaded[0].atom_type.tolist() == [1, 1]
    assert set(loaded[0].y) == {"stress", "stress_natural"}
    torch.testing.assert_close(loaded[0].y["stress"], raw[0].y["stress"])


def test_atomic_scalar_labels_and_species_normalization(tmp_path):
    """Flat labels keep atom order and use independent statistics for each species."""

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
