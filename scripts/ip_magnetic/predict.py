"""Predict energies and derivatives with a magnetic potential."""

from pathlib import Path

import torch
import tqdm
from torch import Tensor

from carnet.data.data import get_edge_vec_batch
from carnet.inference.export import load_potential
from carnet.model.force_stress import (
    apply_strain,
    compute_forces_stress_magnetic_forces,
)
from carnet.training.run import build_dataloader, get_dataset
from carnet.training.utils import load_potential_checkpoint


def main(
    filename: Path,
    model_path: Path,
    map_location: str = "cpu",
    batch_size: int = 20,
    prediction_head: int = 0,
    backend: str | None = None,
    *,
    column_names: dict[str, str] | None = None,
    magmom_format: str | None = None,
) -> dict[str, Tensor]:
    """
    Predict energies, atomic forces, magnetic forces, and stress.

    Args:
        filename: Structures to evaluate, in the same dataset format used for training.
        model_path: Training checkpoint (.ckpt, EMA weights) or exported potential
            (.pt, weights selected at export).
        map_location: PyTorch device, e.g. "cpu" (default), "cuda", or "cuda:1".
        batch_size: Number of structures per prediction batch.
        backend: With a checkpoint, None keeps its saved settings. Choose "torch"
            for PyTorch on CPU or GPU, "triton" or "tilelang" for specialized
            CUDA kernels, or a path to a custom .yaml/.yml execution profile.
            With an exported .pt, omit backend to use its embedded settings.
            An explicit backend name must match the one used at export.
        column_names: Standard field to dataset column, e.g. {"magmom": "magmom_bader"}.
            Defaults to the checkpoint mapping for .ckpt or standard names for .pt.
        prediction_head: Prediction head to use. Head 0 is the default target.
        magmom_format: Collinear input format (scalar, x, y, or z). Required for
            collinear exports. Checkpoints default to their saved format.

    Returns:
        CPU tensors in dataset order. Energy, num_atoms, and stress have one entry
        per structure. Stress has shape (B, 3, 3) and is NaN for structures without
        a supplied volume. Forces have shape (total_atoms, 3), grouped by structure.
        Magnetic forces are scalar per atom for collinear moments and three-component
        vectors for noncollinear moments.
    """

    model, r_cut, saved_data = load_model(model_path, map_location, backend)
    loader = load_data(
        filename,
        model,
        r_cut,
        batch_size,
        column_names=saved_data.get("column_names")
        if column_names is None
        else column_names,
        magmom_format=saved_data.get("magmom_format")
        if magmom_format is None
        else magmom_format,
    )

    return predict(model, loader, prediction_head)


def load_model(model_path, map_location="cpu", backend=None):
    """Load the evaluation model, graph cutoff, and checkpoint dataset defaults.

    Args:
        model_path: Training checkpoint or exported potential.
        map_location: PyTorch device such as "cpu", "cuda", or "cuda:1".
        backend: None keeps the saved settings. A checkpoint accepts "torch",
            "triton", "tilelang", or a YAML profile path. An export accepts
            its recorded backend name. Triton and TileLang require CUDA.

    Returns:
        Potential, cutoff in angstroms, and dataset settings (empty for exports).
    """
    suffix = Path(model_path).suffix.lower()
    if suffix == ".ckpt":
        checkpoint = load_potential_checkpoint(
            model_path, map_location, backend=backend
        )
        data_config = checkpoint.hparams["other_hparams"]["data"]
        r_cut = data_config["r_cut"]
        model = checkpoint.ema.ema_model.to(map_location).eval()
    elif suffix == ".pt":
        model = load_potential(model_path, device=map_location, backend=backend)
        data_config = {}
        r_cut = model.inference_r_cut
    else:
        raise ValueError(
            "Expected a .ckpt training checkpoint or .pt exported potential."
        )

    if model.mode not in ("collinear", "noncollinear"):
        raise ValueError(f"Expected a magnetic potential, got {model.mode!r}.")

    return model, r_cut, data_config


def load_data(
    filename,
    model,
    r_cut,
    batch_size=20,
    *,
    column_names=None,
    magmom_format=None,
):
    """Build prediction batches in dataset order using the model's precision.

    Args:
        filename: Input dataset path.
        model: Loaded potential supplying the species and radial-sharing settings.
        r_cut: Graph cutoff in angstroms.
        batch_size: Number of structures per batch.
        column_names: Mapping from standard field names to dataset columns.
        magmom_format: Scalar or Cartesian component for collinear data.

    Returns:
        Data loader for the requested structures.
    """
    backbone = model.backbone
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(backbone.atom_embedding.weight.dtype)
        dataset = get_dataset(
            filename=filename,
            atomic_number=model.species_map.atomic_numbers_by_type.tolist(),
            r_cut=r_cut,
            target_names=[],
            column_names=column_names,
            radial_sharing=backbone.radial_sharing,
            mode=model.mode,
            magmom_format=magmom_format,
        )

        return build_dataloader(dataset, batch_size=batch_size)

    finally:
        torch.set_default_dtype(previous_dtype)


@torch.enable_grad()
def predict(model, loader, prediction_head=0):
    """Evaluate batches and collect energies and derivatives as CPU tensors.

    Args:
        model: Evaluation-mode potential.
        loader: Structure batches produced by load_data.
        prediction_head: Index of the model readout.

    Returns:
        Property tensors in dataset order.
    """
    device = model.backbone.atom_embedding.weight.device
    outputs = {
        key: []
        for key in ("energy", "num_atoms", "forces", "stress", "magnetic_forces")
    }
    for batch in tqdm.tqdm(loader):
        outputs["num_atoms"].append(batch.num_atoms.reshape(-1).cpu())
        batch = batch.to(device)
        pos = batch.pos.requires_grad_(True)
        cell = batch.cell.reshape(-1, 3, 3)
        strain, strained_pos, strained_cell = apply_strain(pos, cell, batch.batch)
        edge_vector = get_edge_vec_batch(
            strained_pos,
            batch.shift_vector,
            strained_cell,
            batch.edge_index,
            batch.batch,
        )
        e_pred, _ = model(
            edge_vector,
            batch.edge_index,
            batch.atom_type,
            batch.num_atoms,
            batch=batch.batch,
            reciprocal=getattr(batch, "reciprocal", None),
            prediction_head=prediction_head,
            magmom=batch.magmom.requires_grad_(True),
        )

        forces, stress, magnetic_forces = compute_forces_stress_magnetic_forces(
            e_pred, pos, batch.magmom, cell, strain
        )
        outputs["magnetic_forces"].append(magnetic_forces.detach().cpu())
        # Structures without a physical volume use an identity cell for batching.
        stress[~batch.has_input_volume.reshape(-1)] = torch.nan
        outputs["energy"].append(e_pred.detach().cpu())
        outputs["forces"].append(forces.detach().cpu())
        outputs["stress"].append(stress.detach().cpu())

    return {name: torch.cat(parts) for name, parts in outputs.items()}


if __name__ == "__main__":
    # Set the dataset and potential paths for your run.
    predictions = main(
        Path("structures.json"),
        Path("best.ckpt"),
        map_location="cpu",
        backend="torch",
        # column_names={"magmom": "magmom_bader"},
        # magmom_format="z",  # For collinear vectors stored along z.
    )
