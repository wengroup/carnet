from pathlib import Path

from torch import Tensor

from carnet.data.dataset_phys_tensor import TensorConverter
from carnet.training.run_phys_tensor import predict_tensor


def predict(
    filename: Path,
    checkpoint: Path,
    map_location: str = "cpu",
    batch_size: int = 10,
    batch_size_mode: str = "graph",
    backend: str = "torch",
) -> dict[int, Tensor]:
    """Predict natural tensors with the EMA weights, without reading labels.

    Args:
        filename: JSON structures or a processed dataset. Optional atomic_selector masks select atoms in input order.
        checkpoint: Lightning checkpoint from train_atomic.py.
        map_location: Device for prediction, such as `cpu` or `cuda`.
        backend: `torch` on CPU or GPU, or `triton` with `map_location="cuda"`.
        batch_size: Batch budget in the units selected by batch_size_mode.
        batch_size_mode: Count structures (``graph``), directed edges (``edge``) or
            atoms (``node``). A structure exceeding the budget runs alone.

    Returns:
        CPU tensors keyed by rank with shape (selected atoms, multiplicity, 2 * rank + 1).
    """
    return predict_tensor(
        filename,
        checkpoint,
        atomic=True,
        map_location=map_location,
        backend=backend,
        batch_size=batch_size,
        batch_size_mode=batch_size_mode,
    )


if __name__ == "__main__":
    blocks = predict(Path("test.json"), Path("last_epoch.ckpt"))
    shielding = TensorConverter("ij").to_cartesian_tensor(blocks)
    print(shielding[0])
