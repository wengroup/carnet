"""Train and evaluate atomic and structure tensor models with Lightning."""

from pathlib import Path

import torch

from carnet.data.dataloader import build_dataloader
from carnet.data.dataset_phys_tensor import (
    DatasetAtomicScalar,
    DatasetAtomicTensor,
    DatasetStructureTensor,
)
from carnet.data.species import SpeciesMap
from carnet.model.phys_tensor import AtomicTensorModel, StructureTensorModel
from carnet.training.pl_phys_tensor import PhysicalTensorLightningModule
from carnet.training.utils import restore_model


def build_tensor_model(settings, *, atomic):
    """Build a Lightning module for a fresh physical tensor run.

    Args:
        settings: Configuration resolved against the training dataset.
        atomic: Predict per atom if true, otherwise per structure.

    Returns:
        The initialized Lightning module with online and EMA weights.
    """
    model_cls = AtomicTensorModel if atomic else StructureTensorModel

    return PhysicalTensorLightningModule(
        model_cls(**settings["model"]),
        loss_hparams=settings["loss"],
        metrics_hparams=settings["metrics"],
        optimizer_hparams=settings["optimizer"],
        lr_scheduler_hparams=settings["lr_scheduler"],
        ema_hparams=settings["ema"],
        other_hparams=dict(
            data=settings["data"],
            model=settings["model"],
            git_commit=settings["git_commit"],
            default_dtype=settings.get("default_dtype", "float32"),
        ),
    )


def load_tensor_checkpoint(path, *, atomic, backend=None):
    """Restore a tensor model and set the default dtype for dataset preprocessing.

    Args:
        path: Path to the Lightning checkpoint.
        atomic: Load an atomic model if true, otherwise a structure model.
        backend: Override the saved backend with `torch` or `triton`.

    Returns:
        The restored Lightning module and its saved data settings.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    saved = checkpoint["hyper_parameters"]["other_hparams"]
    torch.set_default_dtype(getattr(torch, saved["default_dtype"]))
    model_cls = AtomicTensorModel if atomic else StructureTensorModel
    if backend is not None:
        saved["model"]["backend"] = backend
    model = restore_model(PhysicalTensorLightningModule, model_cls, checkpoint)

    return model, saved["data"]


@torch.no_grad()
def predict_tensor(
    filename,
    checkpoint,
    *,
    atomic,
    map_location="cpu",
    backend="torch",
    batch_size=10,
    batch_size_mode="graph",
):
    """Predict natural tensor blocks with the checkpoint's EMA weights.

    Args:
        filename: JSON structures or a processed dataset.
        checkpoint: Lightning checkpoint from the corresponding tensor trainer.
        atomic: Select the atomic model and honor per-structure atom masks.
        map_location: Device for inference, such as `cpu` or `cuda`.
        backend: `torch` on CPU or GPU, or `triton` on CUDA.
        batch_size: Batch budget in the units selected by batch_size_mode.
        batch_size_mode: Count structures (``graph``), directed edges (``edge``) or
            atoms (``node``). A structure exceeding the budget runs alone.

    Returns:
        CPU tensors keyed by rank, concatenated in input order.
    """
    previous_dtype = torch.get_default_dtype()
    try:
        model, data = load_tensor_checkpoint(checkpoint, atomic=atomic, backend=backend)
        model.to(map_location).eval()
        dataset = get_dataset(filename, data, atomic=atomic, predict=True)
    finally:
        torch.set_default_dtype(previous_dtype)

    output = []
    for batch in build_dataloader(dataset, batch_size, batch_size_mode):
        blocks = model.forward_ema(batch.to(model.device))
        output.append({k: v.cpu() for k, v in blocks.items()})

    return {rank: torch.cat([batch[rank] for batch in output]) for rank in output[0]}


def get_dataset(filename, data, *, atomic, predict=False):
    """Build a tensor dataset for training or label-free prediction.

    Args:
        filename: JSON or processed dataset.
        data: Tensor data settings.
        atomic: Whether labels apply to individual atoms.
        predict: Skip reference labels and use the saved species order.

    Returns:
        A structure, atomic tensor or atomic scalar dataset.
    """
    options = dict(
        r_cut=data["r_cut"],
        save_processed=not predict and data.get("save_processed", False),
        log=False,
    )
    if predict:
        options["species_map"] = SpeciesMap(data["atomic_number"])
    name = None if predict else data["target_name"]
    if atomic and data["target_symmetry"] is None:
        return DatasetAtomicScalar(filename, name, **options)
    dataset_cls = DatasetAtomicTensor if atomic else DatasetStructureTensor

    return dataset_cls(filename, name, data["target_symmetry"], **options)


def get_dataloaders(data, *, atomic=False):
    """Load each tensor dataset once and share the training species map.

    Args:
        data: The training YAML's data section.
        atomic: Whether labels apply to individual atoms.

    Returns:
        Training, validation and test loaders, in that order.
    """
    paths = {
        split: Path(data[f"{split}set_filename"]).expanduser().resolve()
        for split in ("train", "val", "test")
    }
    datasets = {}
    for path in paths.values():
        if path not in datasets:
            datasets[path] = get_dataset(path, data, atomic=atomic)

    trainset = datasets[paths["train"]]
    species = SpeciesMap(data.get("atomic_number") or trainset.get_atomic_number())
    for dataset in datasets.values():
        dataset.set_species(species)

    train_mode = data.get("batch_size_mode", "graph")
    eval_mode = data.get("eval_batch_size_mode") or train_mode
    loaders = []
    for split, path in paths.items():
        train = split == "train"
        loaders.append(
            build_dataloader(
                datasets[path],
                batch_size=data[f"{split}_batch_size"],
                batch_size_mode=train_mode if train else eval_mode,
                shuffle=train,
                drop_last=train,
            )
        )

    return tuple(loaders)
