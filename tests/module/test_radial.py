import pytest
import torch

from carnet.module.radial import ChebyshevBasis, MagneticCollinearBasis

# ChebyshevBasis maps r ∈ [r_min, r_max] → x ∈ [0, 1] via
#   x = (r - r_min) / (r_max - r_min)
# then applies the Chebyshev recurrence: T0=1, T1=x, T_{n+1}=2x*T_n - T_{n-1}.


def test_chebyshev_degree0_shape():
    basis = ChebyshevBasis(degree=0, r_max=torch.tensor(4.0))
    r = torch.linspace(0, 4, 5)
    out = basis(r)
    assert out.shape == (5, 1)


def test_chebyshev_degree0_all_ones():
    """degree=0 → only T0=1 everywhere."""
    basis = ChebyshevBasis(degree=0, r_max=torch.tensor(4.0))
    r = torch.linspace(0, 4, 10)
    out = basis(r)
    assert torch.allclose(out, torch.ones(10, 1))


def test_chebyshev_degree1_shape():
    basis = ChebyshevBasis(degree=1, r_max=torch.tensor(4.0))
    out = basis(torch.linspace(0, 4, 7))
    assert out.shape == (7, 2)


def test_chebyshev_degree2_shape():
    basis = ChebyshevBasis(degree=2, r_max=torch.tensor(4.0))
    out = basis(torch.linspace(0, 4, 7))
    assert out.shape == (7, 3)


def test_chebyshev_boundary_values():
    """Verify T values at r_min and r_max (x=0 and x=1)."""
    basis = ChebyshevBasis(degree=2, r_max=torch.tensor(4.0))

    # x=0 → T0=1, T1=0, T2=2*0²-1 = -1
    out_min = basis(torch.tensor([0.0]))
    assert torch.allclose(out_min, torch.tensor([[1.0, 0.0, -1.0]]))

    # x=1 → T0=1, T1=1, T2=2*1²-1 = 1
    out_cut = basis(torch.tensor([4.0]))
    assert torch.allclose(out_cut, torch.tensor([[1.0, 1.0, 1.0]]))


def test_chebyshev_midpoint():
    """x=0.5 → T0=1, T1=0.5, T2=2*(0.5)²-1=-0.5."""
    basis = ChebyshevBasis(degree=2, r_max=torch.tensor(2.0))
    out = basis(torch.tensor([1.0]))  # r=1.0 → x=0.5
    assert torch.allclose(out, torch.tensor([[1.0, 0.5, -0.5]]))


def test_chebyshev_t0_always_one():
    """First column is always 1 for any degree."""
    for degree in range(4):
        basis = ChebyshevBasis(degree=degree, r_max=torch.tensor(5.0))
        r = torch.rand(20) * 5
        out = basis(r)
        assert torch.allclose(out[:, 0], torch.ones(20)), (
            f"T0 not 1 for degree={degree}"
        )


@pytest.mark.parametrize("degree", [0, 1, 2, 3, 5])
def test_chebyshev_output_columns(degree):
    basis = ChebyshevBasis(degree=degree, r_max=torch.tensor(5.0))
    r = torch.rand(8) * 5
    out = basis(r)
    assert out.shape == (8, degree + 1)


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


def test_magnetic_collinear_basis_per_species_bounds():
    """MagneticCollinearBasis uses atomic_number for bounds, atom_type for weights."""
    torch.manual_seed(0)
    # Two species; per-species bounds indexed by atomic number (max_Z=2).
    m_min = torch.tensor([0.0, -2.0, -4.0])
    m_max = torch.tensor([0.0, 2.0, 4.0])
    module = MagneticCollinearBasis(
        radial_basis_degree=2, m_min=m_min, m_max=m_max, num_atom_types=2
    )
    magmom = torch.tensor([1.0, 1.0])
    atom_type = torch.tensor([0, 1])
    atomic_number = torch.tensor([1, 2])
    out = module(magmom, atom_type, atomic_number)
    assert out.shape == (2, 3)
    assert not out.isnan().any()
