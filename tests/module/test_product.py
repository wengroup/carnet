import torch

from carnet.module.product import (
    TensorProduct,
    TensorProductWeighted1,
    TensorProductWeighted2,
)
from carnet.module.product1 import TensorProduct as TensorProduct1
from carnet.module.product2 import TensorProduct as TensorProduct2


def _make_feature(NT0, NT1, NT2, NT3, B, F):
    """Return a (B, F, T) feature tensor built from natural tensors."""
    return torch.cat([NT0.view(-1), NT1.view(-1), NT2.view(-1), NT3.view(-1)], dim=-1).repeat(B, F, 1)


def test_TensorProduct(NT0, NT1, NT2, NT3):
    """Test standard TensorProduct."""
    B, F, L = 3, 2, 3
    NT0, NT1, NT2, NT3 = NT0.view(-1), NT1.view(-1), NT2.view(-1), NT3.view(-1)
    base = torch.cat([NT0, NT1, NT2, NT3], dim=-1)

    # 1. Nz = 1: compare with reference implementations
    x_old = base.repeat(B, F, 1)           # (B, F, T)
    x = x_old.unsqueeze(-3)                # (B, 1, F, T)

    tp = TensorProduct(F, L, L, L, Nz=1)
    tp1 = TensorProduct1(F, L, L, L, for_atomic_moment=False)
    tp2 = TensorProduct2(F, L, L, L, for_atomic_moment=False)

    # Synchronize kernel weights
    for k, k1, k2 in zip(tp.kernels, tp1.kernels, tp2.kernels):
        if k is not None:
            k1.weight.data.copy_(k.weight.data)
            k2.weight.data.copy_(k.weight.data)

    z = tp(x, x)
    z1 = tp1(x_old, x_old)
    z2 = tp2(x_old, x_old)

    assert torch.allclose(z.squeeze(-3), z1, atol=1e-6)
    assert torch.allclose(z.squeeze(-3), z2, atol=1e-6)

    # 2. Nz = 2: sector logic (d = e XOR f)
    tp_nd2 = TensorProduct(F, L, L, L, Nz=2)
    x_even = x
    x_odd  = (x * 0.5)
    y_even = x
    y_odd  = (x * 0.3)

    # --- Odd sector must be zero when x_odd=0 and y_odd=0 (0x0=0, 1x1=0) ---
    x_noodd = torch.cat([x_even, torch.zeros_like(x_odd)], dim=-3)
    y_noodd = torch.cat([y_even, torch.zeros_like(y_odd)], dim=-3)
    z_z2 = tp_nd2(x_noodd, y_noodd)
    assert torch.allclose(z_z2[:, 1], torch.zeros_like(z_z2[:, 1]), atol=1e-6)

    # --- Even sector must be zero when x_even=0 and y_odd=0 (0x0=0, 1x1=0) ---
    x_noeven = torch.cat([torch.zeros_like(x_even), x_odd], dim=-3)
    z2_z2 = tp_nd2(x_noeven, y_noodd)
    assert torch.allclose(z2_z2[:, 0], torch.zeros_like(z2_z2[:, 0]), atol=1e-6)

    # --- Generic input shape and non-zero check ---
    x_full = torch.cat([x_even, x_odd], dim=-3)
    y_full = torch.cat([y_even, y_odd], dim=-3)
    z_full = tp_nd2(x_full, y_full)
    assert z_full.shape == (B, 2, F, (3 ** (L + 1) - 1) // 2)
    assert z_full.abs().max() > 0


def test_TensorProductWeighted1(NT0, NT1, NT2, NT3):
    """Test radially-weighted TensorProductWeighted1."""
    B, F, L = 3, 2, 3
    NT0, NT1, NT2, NT3 = NT0.view(-1), NT1.view(-1), NT2.view(-1), NT3.view(-1)
    base = torch.cat([NT0, NT1, NT2, NT3], dim=-1)

    # 1. Nz = 1: compare with reference implementations
    x_old = base.repeat(B, F, 1)           # (B, F, T)
    x = x_old.unsqueeze(-3)                # (B, 1, F, T)
    y_old = base.repeat(B, 1)              # (B, T)
    y = y_old[:, None, :]                  # (B, 1, T)

    tp = TensorProductWeighted1(F, L, L, L)
    tp1 = TensorProduct1(F, L, L, L, for_atomic_moment=True)
    tp2 = TensorProduct2(F, L, L, L, for_atomic_moment=True)

    for k, k1, k2 in zip(tp.kernels, tp1.kernels, tp2.kernels):
        if k is not None:
            k1.weight.data.copy_(k.weight.data)
            k2.weight.data.copy_(k.weight.data)

    num_paths = sum(len(v) for v in tp.paths.values())
    R = torch.randn(B, num_paths, F)

    z = tp(x, y, R)
    z1 = tp1(x_old, y_old, R=R)
    z2 = tp2(x_old, y_old, R=R)

    assert torch.allclose(z.squeeze(-3), z1, atol=1e-6)
    assert torch.allclose(z.squeeze(-3), z2, atol=1e-6)

    # 2. x with Nz=2, y with Nz=1 (d = e XOR 0 = e)
    x_even = x
    x_odd = (x * 0.5)
    x_full = torch.cat([x_even, x_odd], dim=-3)
    z_full = tp(x_full, y, R)
    
    assert z_full.shape == (B, 2, F, (3 ** (L + 1) - 1) // 2)
    # Output sector 0 should be the product of x_even and y
    assert torch.allclose(z_full[:, 0:1], z, atol=1e-6)
    # Output sector 1 should be the product of x_odd and y
    z_odd_expected = tp(x_odd, y, R)
    assert torch.allclose(z_full[:, 1:2], z_odd_expected, atol=1e-6)


def test_TensorProductWeighted2(NT0, NT1, NT2, NT3):
    """Test radially-weighted TensorProductWeighted2."""
    B, F, L = 3, 2, 3
    NT0, NT1, NT2, NT3 = NT0.view(-1), NT1.view(-1), NT2.view(-1), NT3.view(-1)
    base = torch.cat([NT0, NT1, NT2, NT3], dim=-1)

    x_old = base.repeat(B, F, 1)
    x_even = x_old.unsqueeze(-3)
    x_odd  = (x_old * 0.5).unsqueeze(-3)
    
    y_old = base.repeat(B, 1)
    y_even = y_old.unsqueeze(-2)
    y_odd  = (y_old * 0.3).unsqueeze(-2)

    tp_nd2 = TensorProductWeighted2(F, L, L, L)
    num_paths = sum(len(v) for v in tp_nd2.paths.values())
    R = torch.randn(B, num_paths, F)

    # --- Odd sector must be zero when x_odd=0 and y_odd=0 (0x0=0, 1x1=0) ---
    x_noodd = torch.cat([x_even, torch.zeros_like(x_odd)], dim=-3)
    y_noodd = torch.cat([y_even, torch.zeros_like(y_odd)], dim=-2)
    z = tp_nd2(x_noodd, y_noodd, R)
    assert torch.allclose(z[:, 1], torch.zeros_like(z[:, 1]), atol=1e-6)

    # --- Even sector must be zero when x_even=0 and y_odd=0 ---
    x_noeven = torch.cat([torch.zeros_like(x_even), x_odd], dim=-3)
    z2 = tp_nd2(x_noeven, y_noodd, R)
    assert torch.allclose(z2[:, 0], torch.zeros_like(z2[:, 0]), atol=1e-6)

    # --- Output shape and non-zero check for generic input ---
    x_full = torch.cat([x_even, x_odd], dim=-3)
    y_full = torch.cat([y_even, y_odd], dim=-2)
    z_full = tp_nd2(x_full, y_full, R)
    assert z_full.shape == (B, 2, F, (3 ** (L + 1) - 1) // 2)
    assert z_full.abs().max() > 0
