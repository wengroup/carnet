"""Ziegler-Biersack-Littmark (ZBL) nuclear repulsion potential."""

from typing import Any, Optional, Tuple

import ase.data
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from carnet.module.radial import dimenet_envelope
from carnet.module.scatter import scatter


class ZBLEnergy(torch.nn.Module):
    """Ziegler-Biersack-Littmark (ZBL) potential with a polynomial cutoff envelope.

    Following the implementation in SchNetPack:
    https://github.com/atomistic-machine-learning/schnetpack/blob/30d86d9b17fe255ee7da72b84acf8bca1a0866fd/src/schnetpack/atomistic/nuclear_repulsion.py#L13


    Note, this is designed to work with units in eV and Angstroms.


    Args:
        p: order of the polynomial envelope (default: 6).
        trainable: whether the parameters `a_exp` and `a_prefactor` are trainable.
    """

    def __init__(self, p: int = 6, trainable: bool = True):
        super().__init__()

        dtype = torch.get_default_dtype()

        # Optionally trainable parameters
        # Since all quantities have a predefined sign, they are initialized to the
        # inverse softplus and a softplus function is applied in the forward pass to
        # guarantee the correct sign during training
        a0 = 0.529  # Bohr radius in Angstroms
        a_prefactor = inverse_softplus(torch.tensor(0.8854 * a0, dtype=dtype))
        a_pow = inverse_softplus(torch.tensor(0.23, dtype=dtype))

        self.a_prefactor = nn.Parameter(a_prefactor, requires_grad=trainable)
        self.a_pow = nn.Parameter(a_pow, requires_grad=trainable)

        # Fixed ZBL constants only need to follow the module's device and dtype.
        # They are deterministic, so checkpoints do not need to store them.
        exponents = torch.tensor([3.19980, 0.94229, 0.40290, 0.20162], dtype=dtype)
        coefficients = torch.tensor([0.18175, 0.50986, 0.28022, 0.02817], dtype=dtype)
        # e^2 / (4 * pi * epsilon_0) in eV * Angstrom
        factor = torch.tensor(14.3996, dtype=dtype)

        self.register_buffer("exponents", exponents, persistent=False)
        self.register_buffer("coefficients", coefficients, persistent=False)
        self.register_buffer("factor", factor, persistent=False)

        # Other constants
        self.p = int(p)
        self.register_buffer(
            "covalent_radii",
            torch.tensor(ase.data.covalent_radii, dtype=dtype),
            persistent=False,
        )

    def forward(
        self,
        edge_vector: Tensor,
        edge_idx: Tensor,
        atomic_number: Tensor,
    ) -> torch.Tensor:
        """Compute ZBL atomic energies.

        Args:
            edge_vector: Displacement vectors from center to neighbor atoms.
                Shape ``(n_edges, 3)``.
            edge_idx: Edge indices ``[i, j]`` for center and neighbor atoms.
                Shape ``(2, n_edges)``.
            atomic_number: Atomic number of each atom. Shape ``(n_atoms,)``.

        Returns:
            Per-atom ZBL energy contribution. Shape ``(n_atoms,)``.
        """

        # Indices of center atoms i and neighbor atoms j; (n_edges,)
        i_idx = edge_idx[0]
        j_idx = edge_idx[1]
        Z = atomic_number

        Z_pow = Z ** F.softplus(self.a_pow)
        a = F.softplus(self.a_prefactor) / (Z_pow[i_idx] + Z_pow[j_idx])

        r = edge_vector.norm(p=2, dim=-1)
        r_over_a = r / a

        phi = torch.sum(
            self.coefficients * torch.exp(-self.exponents * r_over_a.unsqueeze(-1)),
            dim=-1,
        )

        v_edges = self.factor * Z[i_idx] * Z[j_idx] * phi / r

        # Make it exactly zero outside r_max
        r_max = self.pair_cutoff(Z[i_idx], Z[j_idx])
        envelope = dimenet_envelope(r, r_max, p=self.p)
        envelope.masked_fill_(r > r_max, 0.0)

        # 0.5: half to i and half to j
        v_edges = 0.5 * v_edges * envelope
        v_atom = scatter(v_edges, i_idx, dim=0, reduce="sum", dim_size=Z.shape[0])

        return v_atom

    def pair_cutoff(self, z_i: Tensor, z_j: Tensor) -> Tensor:
        """Return the ZBL cutoff in angstroms for pairs of atomic numbers."""
        return self.covalent_radii[z_i] + self.covalent_radii[z_j]

    def validate_cutoff(self, atomic_numbers: list[int], graph_cutoff: float) -> None:
        """Check graph coverage of every supported ZBL pair at model setup.

        Args:
            atomic_numbers: Atomic numbers supported by the model.
            graph_cutoff: Neighbor-list cutoff in angstroms.

        Raises:
            ValueError: If a supported pair interacts beyond the graph cutoff.
        """
        species = torch.as_tensor(atomic_numbers, device=self.covalent_radii.device)
        cutoffs = self.pair_cutoff(species[:, None], species[None, :])
        if (cutoffs > graph_cutoff).any():
            i, j = divmod(int(cutoffs.argmax()), len(species))
            symbols = ase.data.chemical_symbols
            raise ValueError(
                f"ZBL cutoff for {symbols[atomic_numbers[i]]}-{symbols[atomic_numbers[j]]} "
                f"is {cutoffs[i, j].item():g} Å, exceeding graph cutoff {graph_cutoff:g} Å."
            )

    def get_energy(
        self,
        edge_vector: Tensor,
        edge_idx: Tensor,
        atomic_number: Tensor,
        lammps_natoms: Tuple[int, int],
        lammps_class: Optional[Any],
        batch: Optional[Tensor],
        num_atoms: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Compute ZBL atomic energies and reduce to per-configuration totals.

        Args:
            edge_vector: Shape (n_edges, 3).
            edge_idx: Shape (2, n_edges).
            atomic_number: Atomic number of each atom. Shape (n_atoms,).
            lammps_natoms: (n_local, n_ghost) from LAMMPS MLIAP; (0, 0) otherwise.
            lammps_class: The LAMMPS MLIAP Python object, or None.
            batch: Configuration index of each atom. Shape (n_atoms,). If None,
                inferred from num_atoms.
            num_atoms: Number of atoms per configuration. Shape (n_configs,).

        Returns:
            zbl_conf: ZBL energy per configuration. Shape (n_configs,).
            zbl_atom: ZBL atomic energy (local atoms only in LAMMPS mode).
                Shape (n_atoms,) or (n_local,).
        """
        zbl_atom = self(edge_vector, edge_idx, atomic_number)
        # Truncate ghosts in LAMMPS mode
        if lammps_class is not None:
            zbl_atom = zbl_atom[: lammps_natoms[0]]
        if batch is None:
            batch = torch.repeat_interleave(num_atoms, output_size=zbl_atom.shape[0])
        zbl_conf = scatter(
            zbl_atom, batch, reduce="sum", dim=0, dim_size=num_atoms.shape[0]
        )
        return zbl_conf, zbl_atom


def inverse_softplus(x: Tensor) -> Tensor:
    """Inverse of the softplus function: ``log(exp(x) - 1)``.

    Args:
        x: Input tensor. Values must be positive to avoid ``log`` of a
            non-positive number.

    Returns:
        Tensor of the same shape as ``x``.
    """
    return torch.log(torch.exp(x) - 1.0)
