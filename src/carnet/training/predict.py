import argparse
from pathlib import Path

import torch
import tqdm
from torch import Tensor

from carnet.training.run import build_dataloader, get_dataset
from carnet.training.utils import load_potential_checkpoint


def get_dataloader(
    filename: Path,
    atomic_number: list[int],
    r_cut: float,
    batch_size: int,
    mode: str = "no_parity",
    column_names: dict | None = None,
    reciprocal: bool = False,
    magmom_format=None,
    return_references: bool = True,
):
    """
    Get the dataset and loader for prediction.

    The dataset should be provided in a file of the same format as the train/val/test
    set.
    """

    dataset = get_dataset(
        filename=filename,
        target_names=["energy"] if return_references else [],
        column_names=column_names,
        r_cut=r_cut,
        atomic_number=atomic_number,
        reciprocal=None if reciprocal else False,
        mode=mode,
        magmom_format=magmom_format,
    )

    return build_dataloader(dataset, batch_size=batch_size)


@torch.no_grad()
def predict(
    filename: Path,
    checkpoint: Path,
    map_location: str = "cpu",
    batch_size: int = 20,
    prediction_head: int = 0,
    execution_preset: str | None = None,
    *,
    magmom_format: str | None = None,
    return_references: bool = False,
) -> Tensor | tuple[Tensor, Tensor, Tensor]:
    """
    Predict energy.

    Args:
        filename: Path to the file containing the structures to make predictions.
        checkpoint: Path to the checkpoint file.
        map_location: Device to load the model on and run the predictions.
        batch_size: Number of structures per prediction batch.
        execution_preset: Override the checkpoint execution settings and device.
        prediction_head: Prediction head to use. Head 0 is the default target.
        magmom_format: Override the saved collinear input format for this dataset.
        return_references: Read and return energy labels and atom counts for evaluation.
            Prediction alone requires only the model inputs.

    Returns:
        Predicted energies of shape (N,) on the model device. When requested,
        also returns reference energies and atom counts of shape (N,) on CPU.
    """

    if execution_preset:
        from carnet.training.presets import execution_settings

        map_location, _ = execution_settings(execution_preset, "no_parity")
    model = (
        load_potential_checkpoint(
            checkpoint,
            map_location,
            execution_preset=execution_preset,
        )
        .to(map_location)
        .eval()
    )
    data_config = model.hparams["other_hparams"]["data"]
    backbone = model.model.backbone
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(backbone.atom_embedding.weight.dtype)
        loader = get_dataloader(
            filename=filename,
            atomic_number=data_config["atomic_number"],
            r_cut=data_config["r_cut"],
            batch_size=batch_size,
            column_names=data_config.get("column_names"),
            reciprocal=getattr(backbone, "radial_sharing", None) == "reciprocal",
            mode=model.model.mode,
            return_references=return_references,
            magmom_format=magmom_format or data_config.get("magmom_format"),
        )

        model.need_forces = False
        model.need_stress = False
        model.need_magnetic_forces = False

        energy = []
        references = []
        atom_counts = []
        for batch in tqdm.tqdm(loader):
            batch.prediction_head = torch.full(
                (batch.num_graphs,), prediction_head, dtype=torch.long
            )

            if return_references:
                references.append(batch.y["energy"].reshape(-1).cpu())
                atom_counts.append(batch.num_atoms.reshape(-1).cpu())

            batch = batch.to(model.device)
            e_pred, _, _, _ = model.forward_ema(batch)

            energy.append(e_pred)

        predicted = torch.cat(energy)
        if return_references:
            return predicted, torch.cat(references), torch.cat(atom_counts)

        return predicted
    finally:
        torch.set_default_dtype(previous_dtype)


def predict_cli():
    """Evaluate a checkpoint against its dataset labels and write energy plots."""
    parser = argparse.ArgumentParser()
    parser.add_argument("filename")
    parser.add_argument("checkpoint")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--execution-preset")
    parser.add_argument("--magmom-format", metavar="{s,scalar,x,y,z}")
    args = parser.parse_args()
    filename, checkpoint, device = args.filename, args.checkpoint, args.device

    predicted, e_ref, n_atoms = predict(
        filename,
        checkpoint,
        map_location=device,
        execution_preset=args.execution_preset,
        magmom_format=args.magmom_format,
        return_references=True,
    )
    e_pred = predicted.cpu()

    # Overall metrics
    e_mae = torch.mean(torch.abs(e_ref - e_pred))
    e_mae_per_atom = torch.mean(torch.abs(e_ref - e_pred) / n_atoms)
    print(f"MAE of energy: {e_mae:.4e}")
    print(f"MAE of energy/atom: {e_mae_per_atom:.4e}")

    e_rmse = torch.sqrt(torch.mean((e_ref - e_pred) ** 2))
    e_rmse_per_atom = torch.sqrt(torch.mean((e_ref / n_atoms - e_pred / n_atoms) ** 2))
    print(f"RMSE of energy: {e_rmse:.4e}")
    print(f"RMSE of energy/atom: {e_rmse_per_atom:.4e}")

    # Distribution of energy errors
    e_diff = e_pred - e_ref
    plot_hist(
        e_diff.numpy(), "E_pred - E_ref", "energy_diff", filename="energy_diff.pdf"
    )

    # Plot parity e_pred vs e_ref
    plot_parity(e_ref.cpu().numpy(), e_pred.cpu().numpy(), filename="parity.pdf")


def plot_hist(data, x_label, title: str, filename=None):
    """Create a histogram of the data and save it to a file."""

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.hist(data, bins=100)

    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Counts")

    if filename is None:
        filename = f"{title}.pdf"

    fig.savefig(filename, bbox_inches="tight")


def plot_parity(x, y, filename: str = "parity.pdf"):
    """Plot parity distribution."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot(x, y, ".")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    # plot y = x
    x_min = min(x)
    x_max = max(x)
    ax.plot([x_min, x_max], [x_min, x_max], "k--")

    # Compute R^2 and add to figure
    from scipy import stats

    if x_min < x_max:
        r_squared = stats.linregress(x, y).rvalue ** 2
        label = f"$R^2$: {r_squared:.4f}"
    else:
        label = "$R^2$: undefined"
    print(label)
    ax.text(0.05, 0.95, label, transform=ax.transAxes)

    fig.savefig(filename, bbox_inches="tight")
