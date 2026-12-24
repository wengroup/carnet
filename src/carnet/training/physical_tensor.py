"""Train and evaluate atomic and structure tensor models with Lightning."""

import torch
from lightning import Trainer, seed_everything
from torch_geometric.loader import DataLoader

from carnet.data.dataset import DatasetAtomicScalar
from carnet.data.physical_tensor import (
    DatasetAtomicTensor,
    DatasetStructureTensor,
)
from carnet.data.species import SpeciesMap
from carnet.model.tensor_model import AtomicTensorModel, StructureTensorModel
from carnet.training.pl_tensor_model import (
    AtomicTensorLitModule,
    StructureTensorLitModule,
)
from carnet.training.utils import get_git_commit, instantiate_class, load_model


def train_tensor(config, *, atomic):
    """Train a tensor model or resume it, then evaluate its best checkpoint.

    Args:
        config: Training settings from the physical tensor YAML.
        atomic: Predict one tensor per selected atom when true, otherwise per structure.
    """
    seed_everything(config["seed_everything"])
    checkpoint = config.get("checkpoint_path")
    data = config["data"]
    if checkpoint:
        model, saved = _restore_tensor(checkpoint, atomic)
        # Resume with the original embedding rows and cutoff, even for a new split.
        data = dict(data, atomic_number=saved["atomic_number"], r_cut=saved["r_cut"])
    else:
        torch.set_default_dtype(getattr(torch, config.get("default_dtype", "float32")))

    train_loader, val_loader, test_loader = get_dataloaders(data, atomic=atomic)
    if not checkpoint:
        settings = resolve_tensor_config(config, train_loader.dataset)
        module_cls, model_cls = _tensor_classes(atomic)
        model = module_cls(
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
                default_dtype=config.get("default_dtype", "float32"),
            ),
        )

    trainer = Trainer(**trainer_options(config["trainer"]))
    trainer.fit(
        model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
        ckpt_path=checkpoint,
    )
    trainer.save_checkpoint("./last_epoch.ckpt")
    trainer.test(ckpt_path="best", dataloaders=test_loader)
    trainer.validate(ckpt_path="best", dataloaders=val_loader)
    print(f"Best checkpoint path: {trainer.checkpoint_callback.best_model_path}")


@torch.no_grad()
def predict_tensor(filename, checkpoint, *, atomic, map_location="cpu", batch_size=10):
    """Predict natural tensor blocks with the checkpoint's EMA weights.

    Args:
        filename: JSON structures or a processed dataset.
        checkpoint: Lightning checkpoint from the corresponding tensor trainer.
        atomic: Select the atomic model and honor per-structure atom masks.
        map_location: Device for inference, such as `cpu` or `cuda`.
        batch_size: Number of structures per batch.

    Returns:
        CPU tensors keyed by rank, concatenated in input order.
    """
    previous_dtype = torch.get_default_dtype()
    try:
        model, data = _restore_tensor(checkpoint, atomic)
        model.to(map_location).eval()
        dataset = get_dataset(filename, data, atomic=atomic, predict=True)
    finally:
        torch.set_default_dtype(previous_dtype)

    output = []
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        blocks = model.forward_ema(batch.to(model.device))
        output.append({k: v.cpu() for k, v in blocks.items()})

    return {rank: torch.cat([batch[rank] for batch in output]) for rank in output[0]}


def _tensor_classes(atomic):
    if atomic:
        return AtomicTensorLitModule, AtomicTensorModel

    return StructureTensorLitModule, StructureTensorModel


def _restore_tensor(path, atomic):
    """Set the precision for both model construction and dataset preprocessing."""
    saved = torch.load(path, map_location="cpu", weights_only=True)["hyper_parameters"][
        "other_hparams"
    ]
    torch.set_default_dtype(getattr(torch, saved["default_dtype"]))
    module_cls, model_cls = _tensor_classes(atomic)
    model = load_model(module_cls, model_cls, path, map_location="cpu")

    return model, saved["data"]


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
    datasets = {}
    species = None
    loaders = []
    for split in ("train", "val", "test"):
        filename = data[f"{split}set_filename"]
        if filename not in datasets:
            dataset = get_dataset(filename, data, atomic=atomic)
            if species is None:
                species = SpeciesMap(
                    data.get("atomic_number") or dataset.get_atomic_number()
                )
            dataset.set_species(species)
            datasets[filename] = dataset
        train = split == "train"
        loaders.append(
            DataLoader(
                datasets[filename],
                batch_size=data[f"{split}_batch_size"],
                shuffle=train,
                drop_last=train,
            )
        )

    return tuple(loaders)


def resolve_tensor_config(config, dataset):
    """Fill in the species, tensor channels and statistics from training data.

    Args:
        config: User settings from the training YAML.
        dataset: Preprocessed training structures.

    Returns:
        Training settings with resolved model and loss parameters.
    """
    data = dict(config["data"], atomic_number=dataset.species)
    model_config = dict(
        config["model"],
        num_atom_types=len(dataset.species),
        r_cut=data["r_cut"],
        output_signature=dataset.signature,
    )
    if model_config.get("num_average_neigh") in (None, "auto"):
        model_config["num_average_neigh"] = dataset.get_num_average_neigh()
    if (
        model_config.get("target_shift") == "auto"
        or model_config.get("target_scale") == "auto"
    ):
        shift, scale = dataset.get_shift_and_scale_tensors()
        if model_config.get("target_shift") == "auto":
            model_config["target_shift"] = shift
        if model_config.get("target_scale") == "auto":
            model_config["target_scale"] = scale

    loss = dict(
        config["loss"],
        target_name=dataset.name,
        target_symmetry=dataset.symmetry,
        target_signature=dataset.signature,
    )
    if loss["representation"] == "voigt" and dataset.symmetry != "ijkl=jikl=klij":
        raise ValueError("Voigt loss requires an elastic stiffness tensor.")
    if loss["representation"] == "natural":
        ranks = sorted(dataset.signature)
        if "ratio" not in loss:
            loss["ratio"] = dict.fromkeys(ranks, 1.0)
        elif (
            not isinstance(loss["ratio"], dict)
            or loss["ratio"].keys() != dataset.signature.keys()
        ):
            raise ValueError(
                f"Provide loss.ratio with one weight for each of the expected ranks "
                f"{ranks} and no other ranks, or omit it for equal weights. "
                f"Got {loss['ratio']!r}."
            )

    return dict(
        config,
        data=data,
        model=model_config,
        loss=loss,
        git_commit=get_git_commit(),
    )


def trainer_options(settings):
    """Instantiate the optional logger and callbacks from Lightning settings."""
    options = settings.copy()
    for key in ("logger", "callbacks"):
        if isinstance(options.get(key), (list, dict)):
            options[key] = instantiate_class(options[key])

    return options
