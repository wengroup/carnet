from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
import tqdm
from torch import Tensor

from carnet.compact.model import InteratomicPotential
from carnet.training.pl_ip import InteratomicPotentialLitModule
from carnet.training.run import build_dataloader, get_dataset
from carnet.training.utils import load_model


def get_dataloader(
    filename: Path,
    atomic_number: list[int],
    r_cut: float,
    batch_size: int,
    collinear: bool = False,
    column_names: dict | None = None,
    magnetic: bool = True,
    reciprocal: bool = False,
):
    """
    Get the dataset and loader for prediction.

    The dataset should be provided in a file of the same format as the train/val/test
    set.
    """

    dataset = get_dataset(
        filename=filename,
        target_names=["energy", "magmom"] if magnetic else ["energy"],
        column_names=column_names,
        r_cut=r_cut,
        atomic_number=atomic_number,
        reciprocal=None if reciprocal else False,
        collinear=collinear,
    )

    return build_dataloader(dataset, batch_size=batch_size)


def predict(
    filename: Path,
    checkpoint: Path,
    map_location: str = "cpu",
    batch_size: int = 20,
    prediction_head: int = 0,
    execution_preset: str | None = None,
) -> Tensor:
    """
    Predict energy.

    Args:
        filename: Path to the file containing the structures to make predictions.
        checkpoint: Path to the checkpoint file.
        map_location: Device to load the model on and run the predictions.
        batch_size: Number of structures per prediction batch.
        execution_preset: Override the checkpoint execution settings and device.
        prediction_head: Prediction head to use. Head 0 is the default target.

    Returns:
        energy: shape (N,), energy of each configuration
    """

    if execution_preset:
        from carnet.training.presets import execution_settings

        map_location, _ = execution_settings(execution_preset, "none")
    model = load_model(
        InteratomicPotentialLitModule,
        InteratomicPotential,
        checkpoint,
        map_location,
        execution_preset=execution_preset,
    ).to(map_location)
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
            magnetic="magmom" in data_config.get("target_names", ()),
            reciprocal=getattr(backbone, "radial_sharing", None) == "reciprocal",
            collinear=data_config.get("collinear", False),
        )

        model.need_stress = False

        energy = []
        for batch in tqdm.tqdm(loader):
            batch.pos.requires_grad_(False)
            batch.prediction_head = torch.full(
                (batch.num_graphs,), prediction_head, dtype=torch.long
            )

            batch = batch.to(model.device)
            e_pred, _, _, _ = model.forward_ema(batch)

            energy.append(e_pred.detach())

        return torch.cat(energy)
    finally:
        torch.set_default_dtype(previous_dtype)


def get_references(filename: Path) -> tuple[Tensor, Tensor]:

    # Get references
    df = pd.read_json(filename)
    e_ref = df["energy"].to_list()
    e_ref = torch.tensor(e_ref)

    n_atoms = torch.tensor(df["coords"].apply(len).to_list())

    return e_ref, n_atoms


def plot_hist(data, x_label, title: str, filename=None):
    """Create a histogram of the data and save it to a file."""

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
    fig, ax = plt.subplots()
    """Create a parity plot of the data and save it to a file."""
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

    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    r_squared = r_value**2  # R² = Pearson correlation squared
    print(f"$R^2$: {r_squared:.4f}")

    # Add R^2 to figure
    ax.text(0.05, 0.95, f"$R^2$: {r_squared:.4f}", transform=ax.transAxes)

    fig.savefig(filename, bbox_inches="tight")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("filename")
    parser.add_argument("checkpoint")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--execution-preset")
    args = parser.parse_args()
    filename, checkpoint, device = args.filename, args.checkpoint, args.device

    # Get references and predictions
    e_ref, n_atoms = get_references(filename)
    e_ref = e_ref.cpu()
    n_atoms = n_atoms.cpu()

    e_pred = predict(
        filename,
        checkpoint,
        map_location=device,
        batch_size=20,
        execution_preset=args.execution_preset,
    ).cpu()

    # Overall metrics
    e_mae = torch.mean(torch.abs(e_ref - e_pred))
    e_mae_per_atom = torch.mean(torch.abs(e_ref - e_pred) / n_atoms)
    # f_mae = torch.mean(torch.abs(f_ref - f_pred))
    print(f"MAE of energy: {e_mae:.4e}")
    print(f"MAE of energy/atom: {e_mae_per_atom:.4e}")

    e_rmse = torch.sqrt(torch.mean((e_ref - e_pred) ** 2))
    e_rmse_per_atom = torch.sqrt(torch.mean((e_ref / n_atoms - e_pred / n_atoms) ** 2))
    print(f"RMSE of energy: {e_rmse:.4e}")
    print(f"RMSE of energy/atom: {e_rmse_per_atom:.4e}")

    # Distribution of energy errors
    e_diff = e_pred - e_ref
    plot_hist(e_diff.cpu().numpy(), "E_pred - E_ref", "energy_diff")

    # Plot parity e_pred vs e_ref
    plot_parity(e_ref.cpu().numpy(), e_pred.cpu().numpy(), filename="parity.pdf")
