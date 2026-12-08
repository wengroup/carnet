"""Shared inputs for the compact-model tests: graphs, rotations, parameters."""

import math

import torch
from natto.ops import metric, rank_slice, width

from carnet.legacy.layout import to_full


def rotation(seed: int, proper: bool = True) -> torch.Tensor:
    """A random rotation (proper) or rotoinversion (improper)."""
    g = torch.Generator().manual_seed(seed)
    Q, R = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=torch.float64))
    Q = Q * torch.sign(torch.diagonal(R))
    if torch.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q if proper else -Q


def random_ict(
    shape: tuple, L: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random compact features (..., W_L) and the same features in full layout."""
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(shape + (width(L),), generator=g, dtype=torch.float64)
    return q, to_full(q, L)


def scramble(module: torch.nn.Module, scale: float = 0.5, seed: int = 1) -> None:
    """Overwrite every parameter with N(0, scale^2), so no path is near zero."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, p in sorted(module.named_parameters()):
            p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * scale)


def cluster(n: int, seed: int = 0, box: float = 3.0, r_cut: float = 4.0):
    """Random non-periodic atoms and every directed edge shorter than r_cut."""
    g = torch.Generator().manual_seed(seed)
    pos = torch.rand(n, 3, generator=g, dtype=torch.float64) * box
    i, j = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    keep = i != j
    i, j = i[keep], j[keep]
    keep = (pos[j] - pos[i]).norm(dim=-1) < r_cut
    return pos, torch.stack([i[keep], j[keep]])


def periodic(n: int, seed: int = 0, a: float = 3.2, r_cut: float = 4.0):
    """Random atoms in a skewed periodic cell, with edges to images within r_cut.

    Returns positions (n, 3), cell (3, 3) with rows as lattice vectors, edge
    index (2, E) and integer image shifts (E, 3), so that the edge vector is
    pos[j] + shift @ cell - pos[i].
    """
    g = torch.Generator().manual_seed(seed)
    cell = a * torch.eye(3, dtype=torch.float64) + 0.3 * torch.rand(
        3, 3, generator=g, dtype=torch.float64
    )
    frac = torch.rand(n, 3, generator=g, dtype=torch.float64)
    pos = frac @ cell
    reach = math.ceil(r_cut / a) + 1
    rng = torch.arange(-reach, reach + 1, dtype=torch.float64)
    shifts = torch.cartesian_prod(rng, rng, rng)  # (S, 3)
    i, j, s = torch.meshgrid(
        torch.arange(n), torch.arange(n), torch.arange(len(shifts)), indexing="ij"
    )
    i, j, s = i.flatten(), j.flatten(), s.flatten()
    vec = pos[j] + shifts[s] @ cell - pos[i]
    d = vec.norm(dim=-1)
    keep = (d > 1e-8) & (d < r_cut)
    return pos, cell, torch.stack([i[keep], j[keep]]), shifts[s[keep]]


def energy_forces_stress(model, pos, cell, edge_idx, shifts, atom_type, training=True):
    """Energy, forces and stress through a strain on positions and cell."""
    strain = torch.zeros(3, 3, dtype=pos.dtype, device=pos.device, requires_grad=True)
    sym = 0.5 * (strain + strain.T)
    p = pos.detach().clone().requires_grad_(True)
    p_s = p + p @ sym
    cell_s = cell + cell @ sym
    vec = p_s[edge_idx[1]] + shifts @ cell_s - p_s[edge_idx[0]]
    num_atoms = torch.tensor([len(pos)], device=pos.device)
    energy, _ = model(vec, edge_idx, atom_type, num_atoms)
    dE_dp, dE_ds = torch.autograd.grad(energy.sum(), [p, strain], create_graph=training)
    volume = torch.linalg.det(cell).abs()
    return energy, -dE_dp, dE_ds / volume


def frobenius(q: torch.Tensor, L: int) -> torch.Tensor:
    """Frobenius squared norm of each weight block: (..., W_L) -> (..., L + 1)."""
    out = []
    for l in range(L + 1):
        G = torch.tensor(metric(l), dtype=q.dtype, device=q.device)
        x = q[..., rank_slice(l)]
        out.append(((x @ G) * x).sum(dim=-1))
    return torch.stack(out, dim=-1)


def rotate(T: torch.Tensor, R: torch.Tensor, n: int) -> torch.Tensor:
    """Rotate the last n axes of a Cartesian tensor."""
    for axis in range(T.ndim - n, T.ndim):
        T = torch.movedim(torch.tensordot(T, R, dims=([axis], [1])), -1, axis)

    return T


def potential_config(L=2, mode="no_parity", **kwargs):
    """Small potential configuration for full and compact model comparisons."""
    base = dict(
        F=4,
        feature_max_L=L,
        polyadics_max_L=L,
        atomic_numbers=[1, 6, 8],
        num_layers=2,
        num_average_neigh=5.0,
        max_degree=3,
        tp_path_mode="full",
        mode=mode,
        use_linear_channel_input=True,
        use_linear_channel_hyper=True,
    )
    base.update(kwargs)
    return base


def matched_potentials(r_cut=4.0, **kwargs):
    """Construct full and compact potentials with identical weights."""
    from carnet.legacy.ip import InteratomicPotential
    from carnet.model.ip import build_potential

    full_config = kwargs.copy()
    mode = full_config.pop("mode")
    a = InteratomicPotential(
        r_cut=r_cut, z2_sym_mode="none" if mode == "no_parity" else mode, **full_config
    )
    b = build_potential(r_cut=r_cut, **kwargs)
    scramble(a)
    b.load_state_dict(a.state_dict(), strict=True)
    return a, b
