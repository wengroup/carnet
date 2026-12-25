"""Configuration resolution for atomic and structure tensor training."""

from carnet.data.dataset_phys_tensor import DatasetTensor
from carnet.model.readout_phys_tensor import parse_output_signature

from .utils import get_git_commit


def resolve_model_config(config: dict, dataset: DatasetTensor) -> dict:
    """Resolve model and loss settings from the training dataset.

    Args:
        config: User settings from the training YAML.
        dataset: Preprocessed training structures.

    Returns:
        Training settings with resolved model and loss parameters.
    """
    data = dict(config["data"], atomic_number=dataset.species)
    model_config = dict(
        config["model"], num_atom_types=len(dataset.species), r_cut=data["r_cut"]
    )
    model_config["backend"] = config.get("backend", "torch")
    mode = model_config.get("mode", "no_parity")
    ranks, _ = parse_output_signature(model_config.get("output_signature"), mode)
    if ranks != dataset.signature:
        raise ValueError(
            f"model.output_signature gives {ranks}, but the data require {dataset.signature}."
        )
    if mode == "no_parity":
        model_config["output_signature"] = ranks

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
