import pytest
import torch

from carnet.legacy.layer import _parse_weight_mode
from carnet.module.linear import LinearMap, LinearMap3, LinearMap4


def test_linear_map3_reduces_to_shared_at_init():
    """LinearMap3 with scale_in=scale_out=1 must equal the shared LinearMap."""
    F_in, F_out, S = 4, 6, 3
    N, Nz, t = 5, 1, 7

    m3 = LinearMap3(F_in, F_out, num_atom_types=S, bias=False)
    shared = LinearMap(F_in, F_out, bias=False)
    shared.weight.data.copy_(m3.weight.data)

    x = torch.randn(N, Nz, F_in, t)
    atom_type = torch.randint(0, S, (N,))

    out3 = m3(x, atom_type)
    out_shared = shared(x)

    assert out3.shape == (N, Nz, F_out, t)
    torch.testing.assert_close(out3, out_shared)


def test_linear_map4_reduces_to_shared_at_init():
    """LinearMap4 with U=0, V random at init: forward still equals shared LinearMap."""
    F_in, F_out, S, rank = 4, 6, 3, 2
    N, Nz, t = 5, 1, 7

    m4 = LinearMap4(F_in, F_out, num_atom_types=S, rank=rank, bias=False)
    shared = LinearMap(F_in, F_out, bias=False)
    shared.weight.data.copy_(m4.weight.data)

    x = torch.randn(N, Nz, F_in, t)
    atom_type = torch.randint(0, S, (N,))

    out4 = m4(x, atom_type)
    out_shared = shared(x)

    assert out4.shape == (N, Nz, F_out, t)
    torch.testing.assert_close(out4, out_shared)


def test_linear_map3_species_specific_after_perturbation():
    """Different species must produce different outputs once scales differ."""
    F_in, F_out, S = 4, 6, 3
    m3 = LinearMap3(F_in, F_out, num_atom_types=S, bias=False)
    with torch.no_grad():
        m3.scale_in[1].fill_(2.0)

    x = torch.randn(1, 1, F_in, 1).expand(S, 1, F_in, 1).contiguous()
    atom_type = torch.arange(S)
    out = m3(x, atom_type)

    torch.testing.assert_close(out[0], out[2])
    assert not torch.allclose(out[0], out[1])


def test_linear_map4_species_specific_after_perturbation():
    """Once U/V are nonzero for one species, its output diverges."""
    F_in, F_out, S, rank = 4, 6, 3, 2
    m4 = LinearMap4(F_in, F_out, num_atom_types=S, rank=rank, bias=False)
    with torch.no_grad():
        m4.U[1].normal_()
        m4.V[1].normal_()

    x = torch.randn(1, 1, F_in, 1).expand(S, 1, F_in, 1).contiguous()
    atom_type = torch.arange(S)
    out = m4(x, atom_type)

    torch.testing.assert_close(out[0], out[2])
    assert not torch.allclose(out[0], out[1])


def _flip_odd_sector(x: torch.Tensor) -> torch.Tensor:
    """Negate the odd Z2 sector (Nz=1 along dim -3) and leave the even one."""
    x = x.clone()
    x[..., 1, :, :] *= -1

    return x


def test_linear_map3_z2_parity_equivariance():
    """Flipping the odd Z2 sector of the input must flip it in the output.

    LinearMap3 should treat the Nz axis as a pass-through grading: the per-
    species channel scales and the shared weight don't mix sectors, and the
    invariant bias only touches the even sector at T=0. So the diagram
        x → flip_odd → m3 == x → m3 → flip_odd
    must commute (up to the bias, which is in the even sector and unaffected
    by the odd-sector flip).
    """
    F_in, F_out, S = 4, 6, 3
    N, t = 5, 7

    m3 = LinearMap3(F_in, F_out, num_atom_types=S, bias=False)
    # Perturb so we exercise non-identity scales.
    with torch.no_grad():
        m3.scale_in.normal_()
        m3.scale_out.normal_()

    x = torch.randn(N, 2, F_in, t)
    atom_type = torch.randint(0, S, (N,))

    out_then_flip = _flip_odd_sector(m3(x, atom_type))
    flip_then_out = m3(_flip_odd_sector(x), atom_type)

    torch.testing.assert_close(out_then_flip, flip_then_out)


def test_linear_map4_z2_parity_equivariance():
    """Same equivariance check for LinearMap4's low-rank correction.

    Even with U and V perturbed, the per-species correction is a linear map
    applied identically to each Nz sector, so it must respect the Z2 grading.
    """
    F_in, F_out, S, rank = 4, 6, 3, 2
    N, t = 5, 7

    m4 = LinearMap4(F_in, F_out, num_atom_types=S, rank=rank, bias=False)
    with torch.no_grad():
        m4.U.normal_()
        m4.V.normal_()

    x = torch.randn(N, 2, F_in, t)
    atom_type = torch.randint(0, S, (N,))

    out_then_flip = _flip_odd_sector(m4(x, atom_type))
    flip_then_out = m4(_flip_odd_sector(x), atom_type)

    torch.testing.assert_close(out_then_flip, flip_then_out)


def test_linear_map4_init_bootstraps_low_rank_gradient():
    """At default init, dL/dU must be nonzero so U starts learning on step 1.

    Regression for the LoRA-style fixed-point trap: if both U and V are
    zero-initialized, dL/dU = G · (Vx)^T = 0 and dL/dV = U^T · G · x^T = 0,
    so the low-rank correction can never escape zero. Standard LoRA fixes
    this by keeping U=0 (so U @ V starts at zero) and Kaiming-initing V (so
    Vx is nonzero and dL/dU is live on the first backward).
    """
    F_in, F_out, S, rank = 4, 6, 3, 2
    m4 = LinearMap4(F_in, F_out, num_atom_types=S, rank=rank, bias=False)

    x = torch.randn(8, 1, F_in, 5)
    atom_type = torch.randint(0, S, (8,))

    m4(x, atom_type).sum().backward()

    assert m4.U.grad.abs().max() > 0, (
        "U has zero gradient at init — low-rank correction is dead."
    )
    assert m4.weight.grad.abs().max() > 0


def test_parse_weight_mode_rejects_underscore_in_rank():
    """`species_lowrank_4_5` must error, not silently parse as rank=45.

    `int("4_5")` returns 45 under PEP 515, so a naive `int(suffix)` would
    accept this typo and silently build a rank-45 module — wildly different
    from any rank the user intended. Parser must reject it.
    """
    assert _parse_weight_mode("species_lowrank_4") == ("species_lowrank", 4)
    with pytest.raises(ValueError):
        _parse_weight_mode("species_lowrank_4_5")
