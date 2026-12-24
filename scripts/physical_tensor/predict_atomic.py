from pathlib import Path

from torch import Tensor

from carnet.data.convert import Converter
from carnet.training.physical_tensor import predict_tensor


def predict(
    filename: Path, checkpoint: Path, map_location: str = "cpu", batch_size: int = 10
) -> dict[int, Tensor]:
    """Predict natural tensors with the EMA weights, without reading labels.

    Args:
        filename: JSON structures or a processed dataset. Optional atomic_selector masks select atoms in input order.
        checkpoint: Lightning checkpoint from train_atomic.py.
        map_location: Device for prediction, such as `cpu` or `cuda`.
        batch_size: Number of structures per batch.

    Returns:
        CPU tensors keyed by rank with shape (selected atoms, multiplicity, 3**rank).
    """
    return predict_tensor(
        filename,
        checkpoint,
        atomic=True,
        map_location=map_location,
        batch_size=batch_size,
    )


if __name__ == "__main__":
    blocks = predict(Path("test.json"), Path("last_epoch.ckpt"))
    shielding = Converter("ij").to_ordinary_tensor(blocks)
    print(shielding[0])
