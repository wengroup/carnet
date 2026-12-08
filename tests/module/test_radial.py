import numpy as np
import pytest
import torch

from carnet.module.radial import ChebyshevBasis

# ChebyshevBasis maps r ∈ [r_min, r_max] → x ∈ [0, 1] via
#   x = (r - r_min) / (r_max - r_min)
# then applies the Chebyshev recurrence: T0=1, T1=x, T_{n+1}=2x*T_n - T_{n-1}.


@pytest.mark.parametrize("degree", [0, 1, 2, 3, 5])
def test_chebyshev_basis_values(degree):
    r = torch.linspace(0, 4, 17)
    basis = ChebyshevBasis(degree=degree, r_max=torch.tensor(4.0))
    # Independent polynomial reference includes both endpoints and the midpoint.
    expected = np.polynomial.chebyshev.chebvander(r.numpy() / 4, degree)
    actual = basis(r)
    assert actual.shape == (len(r), degree + 1)
    assert torch.allclose(actual, torch.as_tensor(expected, dtype=r.dtype))


# --- per-species (atomic-number-indexed) cutoffs ---


def test_chebyshev_per_species_matches_scalar_when_uniform():
    """A per-species cutoff tensor with identical entries matches the scalar path."""
    r = torch.linspace(0.0, 4.0, 6)
    idx = torch.tensor([1, 2, 1, 2, 1, 2])

    scalar = ChebyshevBasis(degree=3, r_max=torch.tensor(4.0))
    per_species = ChebyshevBasis(degree=3, r_max=torch.tensor([99.0, 4.0, 4.0]))
    assert torch.allclose(scalar(r), per_species(r, idx=idx))


def test_chebyshev_per_species_uses_each_species_cutoff():
    """Each atom is normalized by the cutoff selected via its index."""
    # r_max[1]=2, r_max[2]=4; r=2 → x=1 for species 1, x=0.5 for species 2.
    basis = ChebyshevBasis(degree=1, r_max=torch.tensor([0.0, 2.0, 4.0]))
    out = basis(torch.tensor([2.0, 2.0]), idx=torch.tensor([1, 2]))
    # T1 = x: species 1 → 1.0, species 2 → 0.5
    assert torch.allclose(out[:, 1], torch.tensor([1.0, 0.5]))


def test_chebyshev_per_species_requires_idx():
    basis = ChebyshevBasis(degree=1, r_max=torch.tensor([2.0, 4.0]))
    with pytest.raises(ValueError, match="idx"):
        basis(torch.tensor([1.0]))


def test_chebyshev_rejects_higher_rank_bound():
    """A 2-D bound is a usage error and must fail at construction."""
    with pytest.raises(ValueError, match="0-D.*1-D"):
        ChebyshevBasis(degree=1, r_max=torch.tensor([[2.0, 4.0]]))
