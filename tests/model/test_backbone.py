import torch
from natt.utils import is_symmetric, is_traceless

from carnet.model.backbone import Backbone, BackboneMagnetic


class TestBackbone:
    def test_output_shape(self, batched_config_info):
        """z2_sym_mode='none' (Nz=1): verify all output-shape combinations."""
        (
            coords,
            atom_type,
            edge_vector,
            edge_idx,
            num_atoms,
            num_atom_types,
        ) = batched_config_info
        total_num_atoms = num_atoms.sum()

        F = 5
        max_L = 4
        max_out_L = 3
        num_layers = 2

        module = Backbone(
            F=F,
            feature_max_L=max_L,
            polyadics_max_L=max_L,
            num_atom_types=num_atom_types,
            r_cut=torch.tensor(5.0),
            num_layers=num_layers,
            num_average_neigh=1.0,
            final_output_max_L=max_out_L,
        )

        out = module(
            edge_vector,
            edge_idx,
            atom_type,
            num_atoms,
            return_all=False,
            scalar_only=False,
        )

        # Check the total shape; Nz=1 for mode="none"
        out = out[0]
        assert out.shape == (total_num_atoms, 1, F, (3 ** (max_out_L + 1) - 1) // 2)

        # Check each l is a natural tensor (select sector 0)
        out_s0 = out[:, 0, :, :]  # (total_num_atoms, F, T)
        for l3 in range(max_out_L + 1):
            sliced = out_s0[..., (3**l3 - 1) // 2 : (3 ** (l3 + 1) - 1) // 2]

            # change the shape to (num_atoms, F, 3, 3, ...)
            sliced = sliced.reshape(total_num_atoms, F, *(3,) * l3)

            assert is_symmetric(sliced, start_dim=2, atol=1e-6), (
                f"l={l3} is not symmetric"
            )
            assert is_traceless(sliced, start_dim=2, atol=1e-5), (
                f"l={l3} is not traceless"
            )

        # Check other return modes
        out = module(
            edge_vector,
            edge_idx,
            atom_type,
            num_atoms,
            return_all=False,
            scalar_only=True,
        )
        out = out[0]
        assert out.shape == (total_num_atoms, 1, F, 1)

        #
        out = module(
            edge_vector,
            edge_idx,
            atom_type,
            num_atoms,
            return_all=True,
            scalar_only=False,
        )
        assert len(out) == num_layers
        out = out[0]
        assert out.shape == (total_num_atoms, 1, F, (3 ** (max_out_L + 1) - 1) // 2)

        #
        out = module(
            edge_vector,
            edge_idx,
            atom_type,
            num_atoms,
            return_all=True,
            scalar_only=True,
        )
        assert len(out) == num_layers
        out = out[0]
        assert out.shape == (total_num_atoms, 1, F, 1)

    def test_asymmetric_feature_polyadics_ranks(self, batched_config_info):
        """feature_max_L and polyadics_max_L may differ (the rank-control split).

        Features propagate at feature_max_L while edge polyadics use the (higher)
        polyadics_max_L; the atomic moment combines them. Guards the split wiring
        end-to-end.
        """
        (
            coords,
            atom_type,
            edge_vector,
            edge_idx,
            num_atoms,
            num_atom_types,
        ) = batched_config_info
        total_num_atoms = num_atoms.sum()

        F = 4
        module = Backbone(
            F=F,
            feature_max_L=1,
            polyadics_max_L=3,
            num_atom_types=num_atom_types,
            r_cut=torch.tensor(5.0),
            num_layers=2,
            num_average_neigh=1.0,
            final_output_max_L=1,
        )
        out = module(edge_vector, edge_idx, atom_type, num_atoms, scalar_only=False)[0]
        T_out = (3 ** (1 + 1) - 1) // 2
        assert out.shape == (total_num_atoms, 1, F, T_out)

    def test_parity_output_shape(self, batched_config_info):
        """z2_sym_mode='parity' (Nz=2): output shape has two sectors."""
        (
            coords,
            atom_type,
            edge_vector,
            edge_idx,
            num_atoms,
            num_atom_types,
        ) = batched_config_info
        total_num_atoms = num_atoms.sum()

        F = 4
        max_L = 2
        max_out_L = 1
        num_layers = 2
        T_out = (3 ** (max_out_L + 1) - 1) // 2

        module = Backbone(
            F=F,
            feature_max_L=max_L,
            polyadics_max_L=max_L,
            num_atom_types=num_atom_types,
            r_cut=torch.tensor(5.0),
            num_layers=num_layers,
            num_average_neigh=1.0,
            final_output_max_L=max_out_L,
            z2_sym_mode="parity",
        )

        # return_all=False, scalar_only=False
        out = module(edge_vector, edge_idx, atom_type, num_atoms)[0]
        assert out.shape == (total_num_atoms, 2, F, T_out)

        # scalar_only=True
        out = module(edge_vector, edge_idx, atom_type, num_atoms, scalar_only=True)[0]
        assert out.shape == (total_num_atoms, 2, F, 1)

        # return_all=True
        out = module(edge_vector, edge_idx, atom_type, num_atoms, return_all=True)
        assert len(out) == num_layers
        assert out[0].shape == (total_num_atoms, 2, F, T_out)

    def test_parity_equivariance(self, batched_config_info):
        """Backbone with z2_sym_mode='parity' is equivariant under spatial inversion.

        Under r → -r:
          - even sector (sector 0) is unchanged  (SO(3)-invariant scalars, tensors)
          - odd sector (sector 1) changes sign   (pseudotensor components)

        Parity-split polyadics encode this: rank-l components go to sector l%2,
        so inverting edge_vector flips the sign of all odd-rank polyadics (sector 1)
        while leaving even-rank polyadics (sector 0) unchanged.
        """
        (
            coords,
            atom_type,
            edge_vector,
            edge_idx,
            num_atoms,
            num_atom_types,
        ) = batched_config_info

        F = 4
        max_L = 2
        num_layers = 2

        module = Backbone(
            F=F,
            feature_max_L=max_L,
            polyadics_max_L=max_L,
            num_atom_types=num_atom_types,
            r_cut=torch.tensor(5.0),
            num_layers=num_layers,
            num_average_neigh=1.0,
            z2_sym_mode="parity",
        )
        module.eval()

        with torch.no_grad():
            out = module(edge_vector, edge_idx, atom_type, num_atoms)[
                0
            ]  # (Na, 2, F, T)
            out_inv = module(-edge_vector, edge_idx, atom_type, num_atoms)[0]

        # Even sector (sector 0) must be invariant under inversion.
        assert torch.allclose(out[:, 0], out_inv[:, 0], atol=1e-5), (
            "Even sector changed under spatial inversion"
        )
        # Odd sector (sector 1) must negate under inversion.
        assert torch.allclose(out[:, 1], -out_inv[:, 1], atol=1e-5), (
            "Odd sector did not negate under spatial inversion"
        )

    def test_species_full_hyper_parity_equivariance(self, batched_config_info):
        """species_full hyper weights stay parity-equivariant for Nz=2.

        Threads ``hyper_moment_weight_mode="species_full"`` through the whole
        backbone and checks the Z2 sector algebra of the per-species hyper-path
        tensor product still holds: even sector invariant, odd sector negates
        under spatial inversion.
        """
        (
            coords,
            atom_type,
            edge_vector,
            edge_idx,
            num_atoms,
            num_atom_types,
        ) = batched_config_info

        module = Backbone(
            F=4,
            feature_max_L=2,
            polyadics_max_L=2,
            num_atom_types=num_atom_types,
            r_cut=torch.tensor(5.0),
            num_layers=2,
            num_average_neigh=1.0,
            z2_sym_mode="parity",
            hyper_moment_weight_mode="species_full",
        )
        module.eval()

        with torch.no_grad():
            out = module(edge_vector, edge_idx, atom_type, num_atoms)[0]
            out_inv = module(-edge_vector, edge_idx, atom_type, num_atoms)[0]

        assert torch.allclose(out[:, 0], out_inv[:, 0], atol=1e-5), (
            "Even sector changed under spatial inversion"
        )
        assert torch.allclose(out[:, 1], -out_inv[:, 1], atol=1e-5), (
            "Odd sector did not negate under spatial inversion"
        )


class TestBackboneMagnetic:
    def test_output_shape(self, batched_config_info):
        """BackboneMagnetic (Nz=2): verify all output-shape combinations."""
        (
            coords,
            atom_type,
            edge_vector,
            edge_idx,
            num_atoms,
            num_atom_types,
        ) = batched_config_info
        total_num_atoms = num_atoms.sum()

        F = 4
        max_L = 2
        max_out_L = 1
        num_layers = 2
        T_out = (3 ** (max_out_L + 1) - 1) // 2

        module = BackboneMagnetic(
            F=F,
            feature_max_L=max_L,
            polyadics_max_L=max_L,
            num_atom_types=num_atom_types,
            r_cut=torch.tensor(5.0),
            num_layers=num_layers,
            num_average_neigh=1.0,
            m_cut=torch.tensor(3.0),
            final_output_max_L=max_out_L,
        )

        torch.manual_seed(0)
        magmom = torch.randn(total_num_atoms, 3) * 0.5
        atomic_number = atom_type + 1

        # return_all=False, scalar_only=False
        out = module(
            edge_vector, edge_idx, atom_type, num_atoms, magmom, atomic_number
        )[0]
        assert out.shape == (total_num_atoms, 2, F, T_out)

        # scalar_only=True
        out = module(
            edge_vector,
            edge_idx,
            atom_type,
            num_atoms,
            magmom,
            atomic_number,
            scalar_only=True,
        )[0]
        assert out.shape == (total_num_atoms, 2, F, 1)

        # return_all=True
        out = module(
            edge_vector,
            edge_idx,
            atom_type,
            num_atoms,
            magmom,
            atomic_number,
            return_all=True,
        )
        assert len(out) == num_layers
        assert out[0].shape == (total_num_atoms, 2, F, T_out)

    def test_zero_magmom_no_nan(self, batched_config_info):
        """Zero magmom (non-magnetic atoms) must not produce NaN in the forward pass
        or in first- and second-order gradients (create_graph=True is used during
        training to differentiate through magnetic forces).
        """
        (
            coords,
            atom_type,
            edge_vector,
            edge_idx,
            num_atoms,
            num_atom_types,
        ) = batched_config_info
        total_num_atoms = num_atoms.sum()

        module = BackboneMagnetic(
            F=4,
            feature_max_L=2,
            polyadics_max_L=2,
            num_atom_types=num_atom_types,
            r_cut=torch.tensor(5.0),
            num_layers=2,
            num_average_neigh=1.0,
            m_cut=torch.tensor(3.0),
        )

        magmom = torch.zeros(total_num_atoms, 3, requires_grad=True)
        atomic_number = atom_type + 1
        out = module(
            edge_vector.detach(), edge_idx, atom_type, num_atoms, magmom, atomic_number
        )[0]

        assert not out.isnan().any(), "NaN in forward pass with zero magmom"

        # First-order gradient w.r.t. magmom (analogous to magnetic forces = dE/dmagmom)
        proxy = out[:, 0, :, 0].sum()
        (mag_grad,) = torch.autograd.grad(proxy, magmom, create_graph=True)
        assert not mag_grad.isnan().any(), "NaN in first-order magmom gradient"

        # Second-order: parameter gradients through the magmom graph
        mag_grad.sum().backward()
        nan_params = [
            n
            for n, p in module.named_parameters()
            if p.grad is not None and p.grad.isnan().any()
        ]
        assert not nan_params, f"NaN in parameter gradients: {nan_params}"

    def test_time_reversal_equivariance(self, batched_config_info):
        """BackboneMagnetic is equivariant under time reversal.

        Under time-reversal (m → -m, positions unchanged):
          - even sector (time-even, sector 0) is unchanged
          - odd sector  (time-odd,  sector 1) changes sign

        Parity-split magmom polyadics encode this: rank-l components of magmom
        direction go to sector l%2, so flipping magmom negates sector 1 while
        sector 0 is unaffected.
        """
        (
            coords,
            atom_type,
            edge_vector,
            edge_idx,
            num_atoms,
            num_atom_types,
        ) = batched_config_info
        total_num_atoms = num_atoms.sum()

        F = 4
        max_L = 2
        num_layers = 2
        m_cut = torch.tensor(3.0)

        module = BackboneMagnetic(
            F=F,
            feature_max_L=max_L,
            polyadics_max_L=max_L,
            num_atom_types=num_atom_types,
            r_cut=torch.tensor(5.0),
            num_layers=num_layers,
            num_average_neigh=1.0,
            m_cut=m_cut,
        )
        module.eval()

        # Random magnetic moments — well within m_cut so they contribute.
        torch.manual_seed(42)
        magmom = torch.randn(total_num_atoms, 3) * 0.5
        atomic_number = atom_type + 1

        with torch.no_grad():
            out = module(
                edge_vector, edge_idx, atom_type, num_atoms, magmom, atomic_number
            )[0]
            out_tr = module(
                edge_vector, edge_idx, atom_type, num_atoms, -magmom, atomic_number
            )[0]

        # Time-even sector (sector 0) must be invariant under TR.
        assert torch.allclose(out[:, 0], out_tr[:, 0], atol=1e-5), (
            "Time-even sector changed under time reversal"
        )
        # Time-odd sector (sector 1) must negate under TR.
        assert torch.allclose(out[:, 1], -out_tr[:, 1], atol=1e-5), (
            "Time-odd sector did not negate under time reversal"
        )

    def test_species_full_hyper_time_reversal_equivariance(self, batched_config_info):
        """species_full hyper weights stay time-reversal equivariant (Nz=2).

        Threads ``hyper_moment_weight_mode="species_full"`` through the magnetic
        backbone and checks the per-species hyper-path tensor product preserves
        the time-reversal sector algebra: time-even sector invariant, time-odd
        sector negates under m -> -m.
        """
        (
            coords,
            atom_type,
            edge_vector,
            edge_idx,
            num_atoms,
            num_atom_types,
        ) = batched_config_info
        total_num_atoms = num_atoms.sum()

        module = BackboneMagnetic(
            F=4,
            feature_max_L=2,
            polyadics_max_L=2,
            num_atom_types=num_atom_types,
            r_cut=torch.tensor(5.0),
            num_layers=2,
            num_average_neigh=1.0,
            m_cut=torch.tensor(3.0),
            hyper_moment_weight_mode="species_full",
        )
        module.eval()

        torch.manual_seed(42)
        magmom = torch.randn(total_num_atoms, 3) * 0.5
        atomic_number = atom_type + 1

        with torch.no_grad():
            out = module(
                edge_vector, edge_idx, atom_type, num_atoms, magmom, atomic_number
            )[0]
            out_tr = module(
                edge_vector, edge_idx, atom_type, num_atoms, -magmom, atomic_number
            )[0]

        assert torch.allclose(out[:, 0], out_tr[:, 0], atol=1e-5), (
            "Time-even sector changed under time reversal"
        )
        assert torch.allclose(out[:, 1], -out_tr[:, 1], atol=1e-5), (
            "Time-odd sector did not negate under time reversal"
        )
