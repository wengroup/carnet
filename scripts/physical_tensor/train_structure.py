import os
from pathlib import Path
from pprint import pprint

from carnet.training.config import read_config
from carnet.training.physical_tensor import train_tensor


def main(config: dict):
    """Train or resume a structure tensor model and evaluate the best checkpoint.

    Args:
        config: Training settings from the structure property YAML.
    """
    train_tensor(config, atomic=False)


if __name__ == "__main__":
    config_file = Path(__file__).resolve().parent / "configs" / "elastic.yaml"
    # config_file = (
    #     Path(__file__).resolve().parent / "configs" / "polarizability.yaml"
    # )
    # config_file = Path(__file__).resolve().parent / "configs" / "dipole_moment.yaml"

    config = read_config(config_file)
    pprint(config)

    # Set wandb proxy
    os.environ["WANDB_BASE_URL"] = config.pop("wandb_base_url")

    main(config)
