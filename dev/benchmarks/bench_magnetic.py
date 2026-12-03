"""Benchmark collinear and noncollinear potentials on 1,024 Si atoms using CUDA."""

import argparse
import gc
import json
from functools import partial

import torch
from ase.build import bulk
from ase.neighborlist import neighbor_list
from bench_model import time_step

from carnet.legacy.ip import InteratomicPotentialCollinear, InteratomicPotentialMagnetic
from carnet.model.ip import InteratomicPotential


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collinear", "time_reversal"))
    args = parser.parse_args()
    vector = args.mode == "time_reversal"
    torch.manual_seed(27)
    atoms = bulk("Si", "diamond", a=5.43, cubic=True).repeat((4, 4, 8))
    i, j, shifts = neighbor_list("ijS", atoms, 5.0)
    pos = torch.tensor(atoms.positions, device="cuda", dtype=torch.float32)
    index = torch.stack([torch.from_numpy(i), torch.from_numpy(j)]).cuda()
    offset = pos.new_tensor(shifts @ atoms.cell.array)
    volume = atoms.get_volume()
    moments = torch.randn((len(pos), 3) if vector else (len(pos),)).cuda()
    types = torch.zeros(len(pos), device="cuda", dtype=torch.long)
    counts = types.new_tensor([len(pos)])
    eye = torch.eye(3, device="cuda")
    config = dict(
        F=128,
        num_layers=2,
        feature_max_L=2,
        polyadics_max_L=2,
        max_degree=2,
        tp_path_mode="lite",
        atomic_numbers=[14],
        r_cut=5.0,
        m_cut=torch.tensor(5.0),
        magmom_scale=torch.tensor(1.5),
        m_radial_basis_degree=4,
        atomic_energy_shift={14: [0.15, 0.25]},
        atomic_energy_shift_basis_degree=1,
        num_average_neigh=len(i) / len(pos),
    )
    if vector:
        config["magmom_polyadics_mode"] = "by_dataset"
    full_class = (
        InteratomicPotentialMagnetic if vector else InteratomicPotentialCollinear
    )
    canonical = full_class(**config)
    state = canonical.state_dict()

    def model_for(backend):
        if backend == "full":
            model = full_class(**config)
            if vector:
                basis = model.backbone.magmom_radial_module
                basis.r_max = basis.r_max.square()
                evaluate = basis.forward
                basis.forward = lambda r, idx=None: evaluate(r.square(), idx)
        else:
            model = InteratomicPotential(
                **config,
                z2_sym_mode=args.mode,
                backend=backend,
                atom_strategy="fused",
                edge_strategy="fused",
                indexed_sender_moment=vector,
            )
        model.load_state_dict(state, strict=True)
        return model.cuda()

    def step(model, train, optimizer=None):
        model.zero_grad(set_to_none=True)
        p = pos.detach().requires_grad_()
        m = moments.detach().requires_grad_()
        strain = torch.zeros_like(eye, requires_grad=True)
        vec = (p[index[1]] + offset - p[index[0]]) @ (eye + (strain + strain.T) / 2)
        energy, _ = model(vec, index, types, counts, magmom=m)
        dp, dm, ds = torch.autograd.grad(
            energy.sum(), (p, m, strain), create_graph=train
        )
        stress = ds / volume
        if train:
            loss = (
                (energy / counts).square().mean()
                + dp.square().mean()
                + dm.square().mean()
                + stress.square().mean()
            )
            loss.backward()
            if optimizer is not None:
                optimizer.step()
        return dict(
            energy=energy.detach(),
            forces=-dp.detach(),
            magnetic_forces=-dm.detach(),
            stress=stress.detach(),
        )

    expected = {}
    for backend in ("full", "triton", "tilelang"):
        model = model_for(backend)
        outputs = step(model, True)
        outputs.update({f"grad/{n}": p.grad for n, p in model.named_parameters()})
        values = {k: v.cpu() if v is not None else None for k, v in outputs.items()}
        assert all(v.isfinite().all() for v in values.values() if v is not None)
        if backend == "full":
            expected = values
        assert values.keys() == expected.keys()
        for k, v in values.items():
            if expected[k] is None or v is None:
                assert v is expected[k], k
            else:
                torch.testing.assert_close(
                    v,
                    expected[k],
                    rtol=1e-4,
                    atol=2e-6,
                    msg=lambda msg: f"{backend} {k}: {msg}",
                )
        print(
            json.dumps(
                dict(
                    mode=args.mode,
                    backend=backend,
                    gate="passed",
                    atoms=len(pos),
                    edges=len(i),
                )
            ),
            flush=True,
        )
        del model, outputs
        gc.collect()
        torch.cuda.empty_cache()

    for backend in ("full", "triton", "tilelang"):
        for workload in ("inference", "training"):
            train = workload == "training"
            model = model_for(backend).train(train)
            opt = torch.optim.Adam(model.parameters(), lr=1e-5) if train else None
            timing = time_step(
                partial(step, model, train, opt), torch.device("cuda"), 5, 10
            )
            print(
                json.dumps(
                    dict(mode=args.mode, backend=backend, workload=workload, **timing)
                ),
                flush=True,
            )
            del opt, model
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
