import gzip
import json
import math
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor, nn


def smooth_normalize(x: Tensor, dim: int = -1, eps: float = 1e-7) -> Tensor:
    """Normalize ``x`` along ``dim``: ``x / sqrt(‖x‖² + eps)``.

    Replaces ``F.normalize``, which can produce NaN in second-order autograd
    (``create_graph=True``) when ``x = 0``.
    """
    return x / x.pow(2).sum(dim=dim, keepdim=True).add(eps).sqrt()


def smooth_norm(x: Tensor, dim: int = -1, eps: float = 1e-7) -> Tensor:
    """Compute the norm of ``x`` along ``dim``: ``sqrt(‖x‖² + eps)``.

    Replaces ``torch.linalg.vector_norm``, which can produce NaN in second-order
    autograd (``create_graph=True``) when ``x = 0``.
    """
    return x.pow(2).sum(dim=dim).add(eps).sqrt()


def time_it(func, *args, **kwargs):
    """Time a function and print the average wall-clock time.

    Args:
        func: Callable to time.
        *args: Positional arguments forwarded to ``func``.
        **kwargs: Keyword arguments forwarded to ``func``.

    Returns:
        The return value of ``func(*args, **kwargs)``.
    """
    import time

    num_runs = 1

    times = []
    for _ in range(num_runs):
        start = time.time()
        out = func(*args, **kwargs)
        end = time.time()
        times.append(end - start)

    avg = sum(times) / num_runs
    print(f"Running {func.__name__} for {num_runs} times. Average time: {avg:.6e} s")

    return out


@contextmanager
def timer(label: str):
    """Context manager that prints wall-clock time for a labeled block."""
    t0 = time.perf_counter()
    yield
    print(f"Time for {label}: {time.perf_counter() - t0:.5e} seconds")


def get_rotation_matrix(
    angles: tuple[float, float, float],
    order: Literal["xyz", "xzy", "yxz", "yzx", "zxy", "zyx"] = "xyz",
    degrees: bool = False,
) -> Tensor:
    """
    Create a 3D rotation matrix from Euler angles.

    Args:
        angles: 3 rotation angles ``(a, b, c)``.
        order: rotation order (e.g., ``'xyz'``, ``'zyx'``).
        degrees: if ``True``, angles are interpreted as degrees; otherwise radians.

    Returns:
        3x3 rotation matrix as a float tensor.
    """
    if degrees:
        angles = [math.radians(angle) for angle in angles]
    a, b, c = angles

    # Individual rotation matrices
    Rx = torch.tensor(
        [[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]
    )

    Ry = torch.tensor(
        [[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]],
    )

    Rz = torch.tensor(
        [[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]],
    )

    # Combine based on specified order
    rotations = {"x": Rx, "y": Ry, "z": Rz}
    R = torch.eye(3)
    for dim in order.lower():
        R = R @ rotations[dim]

    return R


class BufferDict(nn.Module):
    """A dictionary of buffers for PyTorch.

    In pytorch, you create a buffer by calling `register_buffer(name, tensor)`.

    This class allows you to create a dictionary of buffers for a dictionary of tensors.

    """

    def __init__(self, d: dict[str, Tensor]):
        super().__init__()
        for k, v in d.items():
            self.register_buffer(k, v)

    def __getitem__(self, k: str) -> Tensor:
        return getattr(self, k)

    def __setitem__(self, k: str, v: Tensor) -> None:
        self.register_buffer(k, v)

    def __contains__(self, k: str) -> bool:
        return hasattr(self, k)

    def keys(self):
        return dict(self.named_buffers()).keys()

    def values(self):
        return dict(self.named_buffers()).values()

    def items(self):
        return self.named_buffers()


def json_dump(obj: dict, filename: Path, compress: bool = True) -> None:
    """Dump a dictionary to a json file.

    Args:
        obj: The dictionary to dump.
        filename: The path to the json file.
        compress: How to compress the file. If None, no compression is used. Options
            are: `gz` and `xz`.


    """
    if compress:
        filename = filename.with_suffix(filename.suffix + ".gz")
        with gzip.open(filename, "wt") as f:
            json.dump(obj, f)
    else:
        with open(filename, "w") as f:
            json.dump(obj, f)


def yaml_dump(obj: dict, filename: Path, compress: bool = True) -> None:
    """Dump a dictionary to a yaml file.

    Args:
        obj: The dictionary to dump.
        filename: The path to the yaml file.
        compress: Whether to compress the file using gzip. Default is True.
    """
    import yaml

    if compress:
        filename = filename.with_suffix(filename.suffix + ".gz")
        with gzip.open(filename, "wt") as f:
            yaml.dump(obj, f)
    else:
        with open(filename, "w") as f:
            yaml.dump(obj, f)


def json_load(filename: Path) -> dict:
    """Load a json file into a dictionary.

    Args:
        filename: The path to the json file.

    Returns:
        The loaded dictionary.
    """
    if filename.suffix == ".gz":
        with gzip.open(filename, "rt") as f:
            return json.load(f)
    else:
        with open(filename, "r") as f:
            return json.load(f)
