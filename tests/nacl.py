"""NaCl structures and potential settings for export and integration tests."""

import numpy as np
import torch
from ase.build import bulk

from carnet.data.data import Config
from carnet.data.species import SpeciesMap


def nacl_config(F=16, layers=2):
    return dict(
        F=F,
        feature_max_L=2,
        polyadics_max_L=2,
        atomic_numbers=[11, 17],
        r_cut=6.0,
        num_layers=layers,
        num_average_neigh=32.0,
        max_degree=3,
        radial_mlp_hidden_layers=[F, F],
        output_mlp_hidden_layers=[F, F],
        tp_path_polar_only=True,
        use_zbl=True,
    )


def nacl_atoms(repeat, displacement=0.05):
    atoms = bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat((repeat,) * 3)
    atoms.positions += np.random.default_rng(0).normal(
        scale=displacement, size=atoms.positions.shape
    )

    return atoms


def nacl_data(repeat, displacement=0.05):
    data = Config.from_ase(nacl_atoms(repeat, displacement), r_cut=6.0)
    data.atom_type = SpeciesMap([11, 17]).to_atom_type(data.atomic_number)
    # Synthetic labels solely exercise all training losses.
    data.y = dict(
        energy=torch.zeros(1),
        forces=torch.zeros_like(data.pos),
        stress=torch.zeros(3, 3),
        has_stress_label=torch.tensor([True]),
    )

    return data
