import pytest
import torch
from lightning import seed_everything
from natto.ops import lift
from natto.utils import is_symmetric, is_traceless

from carnet.data.dataset_phys_tensor import TensorConverter
from carnet.model.phys_tensor import AtomicTensorModel, StructureTensorModel
from carnet.utils import get_rotation_matrix
from tests.helpers import cluster, scramble


def test_AtomicTensorModel(batched_config_info):
    (
        coords,
        atom_type,
        edge_vector,
        edge_idx,
        num_atoms,
        num_atom_types,
    ) = batched_config_info
    total_num_atoms = num_atoms.sum()

    F = 5
    max_L = 4

    model = AtomicTensorModel(
        F=F,
        max_L=max_L,
        num_atom_types=num_atom_types,
        r_cut=5.0,
        num_layers=2,
        num_average_neigh=1.0,
        output_signature={0: 1, 1: 2, 2: 1},
    )

    atomic_tensor = model(edge_vector, edge_idx, atom_type, num_atoms)
    assert list(atomic_tensor.keys()) == [0, 1, 2]

    assert atomic_tensor[0].shape == (total_num_atoms, 1, 1)

    assert atomic_tensor[1].shape == (total_num_atoms, 2, 3)

    assert atomic_tensor[2].shape == (total_num_atoms, 1, 5)
    physical = (
        (atomic_tensor[2] @ atomic_tensor[2].new_tensor(lift(2)).T)
        .unflatten(-1, (3,) * 2)
        .detach()
        .numpy()
    )
    assert is_symmetric(physical, start_dim=2)
    assert is_traceless(physical, start_dim=2)


def test_StructureTensorModel(batched_config_info):
    (
        coords,
        atom_type,
        edge_vector,
        edge_idx,
        num_atoms,
        num_atom_types,
    ) = batched_config_info
    num_configs = len(num_atoms)

    F = 5
    max_L = 4

    model = StructureTensorModel(
        F=F,
        max_L=max_L,
        num_atom_types=num_atom_types,
        r_cut=5.0,
        num_layers=2,
        num_average_neigh=1.0,
        output_signature={0: 2, 2: 2, 4: 1},
    )

    structure_tensor = model(edge_vector, edge_idx, atom_type, num_atoms)
    assert list(structure_tensor.keys()) == [0, 2, 4]

    assert structure_tensor[0].shape == (num_configs, 2, 1)

    assert structure_tensor[2].shape == (num_configs, 2, 5)
    physical = (
        (structure_tensor[2] @ structure_tensor[2].new_tensor(lift(2)).T)
        .unflatten(-1, (3,) * 2)
        .detach()
        .numpy()
    )
    assert is_symmetric(physical, start_dim=2)
    assert is_traceless(physical, start_dim=2)

    assert structure_tensor[4].shape == (num_configs, 1, 9)
    physical = (
        (structure_tensor[4] @ structure_tensor[4].new_tensor(lift(4)).T)
        .unflatten(-1, (3,) * 4)
        .detach()
        .numpy()
    )
    assert is_symmetric(physical, start_dim=2)
    assert is_traceless(physical, start_dim=2)


def test_rotation(config_info):
    """
    Test the equivariance of the StructureTensorModel.
    R f(x) = f(R x)

    """
    _, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = config_info

    # Rotate the coordinates and lattice vectors
    R = get_rotation_matrix((30, 45, 60), degrees=True)
    rotated_edge_vector = edge_vector @ R.T

    converter = TensorConverter(symmetry="ijkl=jikl=klij")

    # Elastic tensor
    model = StructureTensorModel(
        F=6,
        max_L=4,
        num_atom_types=num_atom_types,
        r_cut=4.0,
        num_layers=2,
        num_average_neigh=1.0,
        output_signature={0: 2, 2: 2, 4: 1},
    )

    # R f(x)
    N = num_atoms.view(1)  # make it a 1D tensor
    nat_tensor = model(edge_vector, edge_idx, atom_type, N)
    fx = converter.to_cartesian_tensor(nat_tensor)
    fx = fx.squeeze(0)  # remove batch dimension
    Rfx = torch.einsum("ijkl,ai,bj,ck,dl->abcd", fx, R, R, R, R)

    # Rotated elastic tensor f(Rx)
    rotated_nat_tensor = model(rotated_edge_vector, edge_idx, atom_type, N)
    fRx = converter.to_cartesian_tensor(rotated_nat_tensor)
    fRx = fRx.squeeze(0)  # remove batch dimension

    assert torch.allclose(Rfx, fRx, rtol=1e-5, atol=1e-6)


def test_inversion(config_info):
    """
    Test inversion of the StructureTensorModel.
    f(x) = f(-x) for even parity
    f(x) = -f(-x) for odd parity

    """
    seed_everything(35)

    _, atom_type, edge_vector, edge_idx, num_atoms, num_atom_types = config_info

    # tensor
    signature = {0: 1, 1: 1, 2: 1, 3: 1, 4: 1}
    model = StructureTensorModel(
        F=6,
        max_L=4,
        num_atom_types=num_atom_types,
        r_cut=4.0,
        num_layers=2,
        num_average_neigh=1.0,
        output_signature=signature,
        tp_path_mode="full",
        tp_path_polar_only=True,  # This should be `True` to ensure inversion sym
    )

    # f(x)
    N = num_atoms.view(1)  # make it a 1D tensor
    nat_tensor = model(edge_vector, edge_idx, atom_type, N)

    # f(-x)
    inverted_edge_vector = -edge_vector
    inverted_nat_tensor = model(inverted_edge_vector, edge_idx, atom_type, N)

    for l, n in signature.items():
        v1 = nat_tensor[l]
        v2 = inverted_nat_tensor[l]
        if l % 2 == 0:  # even rank polar tensor, sign not change
            assert torch.allclose(v1, v2, rtol=1e-5, atol=1e-6)
        else:  # odd rank polar tensor, sign changes
            assert torch.allclose(v1, -v2, rtol=1e-5, atol=1e-6)


@pytest.mark.usefixtures("float64_default")
@pytest.mark.parametrize(
    "model_cls, inversion, sign",
    [(AtomicTensorModel, "even", 1), (StructureTensorModel, "odd", -1)],
)
def test_tensor_inversion(model_cls, inversion, sign):
    # Rank-2 polar and axial tensors both contain ranks 0, 1 and 2. All three
    # channels must transform with the same sign even when given a scalar offset.
    pos, edges = cluster(5)
    vectors = pos[edges[1]] - pos[edges[0]]
    types = torch.tensor([0, 1, 2, 0, 1])
    counts = torch.tensor([5])
    model = model_cls(
        F=6,
        max_L=2,
        num_atom_types=3,
        r_cut=4.0,
        num_layers=2,
        num_average_neigh=4.0,
        mode="parity",
        output_signature={f"{rank}{inversion[0]}": 1 for rank in (0, 1, 2)},
        output_from_all_layers=True,
        target_shift={0: torch.tensor(1.0)},
    )
    scramble(model)
    prediction = model(vectors, edges, types, counts)
    inverted = model(-vectors, edges, types, counts)
    for rank, value in prediction.items():
        assert value.abs().max() > 1e-10
        torch.testing.assert_close(inverted[rank], sign * value)


@pytest.mark.parametrize("model_cls", [AtomicTensorModel, StructureTensorModel])
def test_lite_rejects_axial_vector(model_cls):
    # The antisymmetric part of shielding requires an even vector.
    with pytest.raises(ValueError, match="1e"):
        model_cls(
            F=6,
            max_L=2,
            num_atom_types=3,
            r_cut=4.0,
            num_layers=2,
            num_average_neigh=4.0,
            mode="parity",
            tp_path_mode="lite",
            output_signature={"0e": 1, "1e": 1, "2e": 1},
        )
