import argparse
import os
from pathlib import Path
from pprint import pprint

from carnet.training.config import read_config
from carnet.training.physical_tensor import train_tensor


def main(config: dict):
    """Train or resume an atomic tensor model and evaluate the best checkpoint.

    Args:
        config: Training settings from nmr_shielding.yaml or atomic_scalar.yaml.
    """
    train_tensor(config, atomic=True)


if __name__ == "__main__":
    config_file = Path(__file__).resolve().parent / "configs" / "nmr_shielding.yaml"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", default=config_file, type=Path)
    config = read_config(parser.parse_args().config)
    pprint(config)

    # Set wandb proxy
    if "wandb_base_url" in config:
        os.environ["WANDB_BASE_URL"] = config.pop("wandb_base_url")

    main(config)
