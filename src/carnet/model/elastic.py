"""Utilities for converting elastic tensors to Voigt notation."""

import torch
from torch import Tensor


def get_voigt_projection_tensor() -> Tensor:
    """
    Get a projection tensor for converting a 3x3x3x3 elastic tensor to Voigt notation.

    Returns:
        A 3x3x3x3x6x6 tensor M such that,
        M_voigt[a,b] = M[i,j,k,l,a,b] * C[i,j,k,l] (sum over i,j,k,l)
    """
    # Voigt index mapping [i,j] -> a (0-based)
    voigt_map = {
        (0, 0): 0,
        (1, 1): 1,
        (2, 2): 2,
        (1, 2): 3,
        (2, 1): 3,
        (0, 2): 4,
        (2, 0): 4,
        (0, 1): 5,
        (1, 0): 5,
    }

    M = torch.zeros(3, 3, 3, 3, 6, 6)
    counts = torch.zeros((6, 6), dtype=torch.int32)

    # Build projection tensor
    for (i, j), a in voigt_map.items():
        for (k, l), b in voigt_map.items():
            M[i, j, k, l, a, b] += 1.0
            counts[a, b] += 1

    # Normalize by counts
    M = M / counts.reshape(1, 1, 1, 1, 6, 6)

    return M


if __name__ == "__main__":
    from pymatgen.analysis.elasticity.elastic import ElasticTensor

    torch.manual_seed(35)
    voigt = torch.randn(6, 6)
    voigt = (voigt + voigt.T) / 2
    tensor = torch.as_tensor(
        ElasticTensor.from_voigt(voigt.numpy()).copy(), dtype=voigt.dtype
    )
    projected = torch.einsum("ijkl,ijklab->ab", tensor, get_voigt_projection_tensor())
    torch.testing.assert_close(projected, voigt)
