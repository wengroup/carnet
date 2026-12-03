from __future__ import annotations

from pathlib import Path

import torch

from carnet.ext.lammps.mliap import LAMMPS_MLIAP_CarNet
from carnet.model.ip import build_potential
from carnet.training.pl_ip import InteratomicPotentialLitModule
from carnet.training.utils import load_model


def export_model_for_lammps_mliap(
    model_path: str | Path, use_ema: bool = True, map_location: str = "cpu"
):
    """
    Export a CarNet checkpoint for LAMMPS ML-IAP.

    Writes <checkpoint stem>-lammps_mliap.pt in the working directory.

    Args:
        model_path: Path to the trained CarNet model checkpoint.
        use_ema: Whether to use the EMA parameters of the model.
        map_location: Device to load the model to.

    """
    model_path = Path(model_path)

    # Load LitModule
    lit_model = load_model(
        InteratomicPotentialLitModule,
        build_potential,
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
