"""Graph loaders for atomic tensor and scalar property training."""

from functools import partial

from torch_geometric.loader import DataLoader

from carnet.data.dataset import DatasetAtomicScalar
from carnet.data.species import SpeciesMap
from carnet.legacy.dataset import DatasetTensor


def get_atomic_dataloaders(
    target_name,
    target_mode,
    target_signature,
    atomic_number,
    r_cut,
    trainset_filename,
    valset_filename,
    testset_filename,
    train_batch_size,
    val_batch_size,
    test_batch_size,
    *,
    target_symmetry=None,
    use_selector=True,
):
    """Build the training, validation and test loaders for an atomic property.

    Scalar mode reads a flat column of values for all atoms. Natural and Cartesian
    tensor modes read the named decomposition and optionally an atomic selector.
    """
    options = dict(species_map=SpeciesMap(atomic_number), r_cut=r_cut, log=False)
    if target_mode == "scalar":
        if target_signature != {0: 1}:
            raise ValueError("A flat scalar target requires target_signature: {0: 1}.")
        dataset = partial(DatasetAtomicScalar, target_name=target_name, **options)
    else:
        names = [target_name + "_natural"]
        if use_selector:
            names.append("atomic_selector")
        if target_mode in ("full", "voigt"):
            names.append(target_name + "_" + target_mode)
        elif target_mode != "natural":
            raise ValueError(f"Unknown target mode: {target_mode}.")
        dataset = partial(DatasetTensor, target_names=names, **options)

    train = DataLoader(
        dataset(trainset_filename),
        batch_size=train_batch_size,
        shuffle=True,
        drop_last=True,
    )
    val = DataLoader(dataset(valset_filename), batch_size=val_batch_size)
    test = DataLoader(dataset(testset_filename), batch_size=test_batch_size)

    return train, val, test
