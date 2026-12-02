from __future__ import annotations

from pathlib import Path

import torch

from carnet.ext.lammps.mliap import LAMMPS_MLIAP_CarNet
from carnet.model.ip import InteratomicPotential
from carnet.training.pl_ip import InteratomicPotentialLitModule
from carnet.training.utils import load_model


def export_model_for_lammps_mliap(
    model_path: str | Path, use_ema: bool = True, map_location: str = "cpu"
):
    """
    Load a CarNet model from a checkpoint and prepare it for LAMMPS ML-IAP.

    Args:
        model_path: Path to the trained CarNet model checkpoint.
        use_ema: Whether to use the EMA parameters of the model.
        map_location: Device to load the model to.

    Returns:
        The InteratomicPotential model instance with metadata attached.
    """
    model_path = Path(model_path)

    # Load LitModule
    lit_model = load_model(
        InteratomicPotentialLitModule,
        InteratomicPotential,
        model_path,
        map_location=map_location,
    )

    # Preprocessing: handle EMA
    if use_ema:
        lit_model.ema.copy_params_from_ema_to_model()

    mliap_model = LAMMPS_MLIAP_CarNet(lit_model.model)

    torch.save(mliap_model, model_path.stem + "-lammps_mliap.pt")


if __name__ == "__main__":
    # Modify `model_path` to point to a trained model checkpoint on your system
    model_path = "<path_to_trained_carnet_model.ckpt>"
    export_model_for_lammps_mliap(model_path)
