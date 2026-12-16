"""Benchmark collinear and noncollinear potentials on periodic Si or Fe."""

import argparse
import gc
import json
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from ase.build import bulk
from ase.neighborlist import neighbor_list
from bench_model import (
    BenchmarkCache,
    _allocation_failure,
    _load_frozen,
    _parameter_digest,
    build_system,
    environment,
    model_config,
    system_spec,
    time_step,
)

from carnet.backends.profiles import execution_settings
from carnet.legacy.ip import InteratomicPotentialCollinear, InteratomicPotentialMagnetic
from carnet.model.ip import build_potential


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collinear", "noncollinear"))
    parser.add_argument(
        "--frozen", action="store_true", help="Time exported compact force inference"
    )
    parser.add_argument(
        "--include-tilelang",
        action="store_true",
        help="Add TileLang to the default magnetic comparison",
    )
    parser.add_argument("--model", choices=("full", "compact"))
    parser.add_argument(
        "--backend", choices=("torch", "triton", "tilelang"), default="torch"
    )
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--graph-cache-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--system", default="si:1024")
    parser.add_argument("--steps", choices=("forces", "train"), default="forces")
    parser.add_argument("--L", type=int, default=2)
    parser.add_argument("--F", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--atom-strategy")
    parser.add_argument("--moment-tp-strategy", choices=("sparse", "dense"))
    parser.add_argument("--out", type=Path)
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if args.model and args.include_tilelang:
        parser.error("use --backend tilelang for a single model")
    if args.model is None and len(argv) > 1 + int(args.include_tilelang):
        parser.error(
            "select --model full or compact for configurable single-model runs"
        )
    if args.frozen and (
        args.model != "compact"
        or args.steps != "forces"
        or args.backend == "tilelang"
        or args.atom_strategy
        or args.moment_tp_strategy
    ):
        parser.error(
            "--frozen requires compact forces with the torch or triton profile"
        )
    if args.model:
        if args.mode != "noncollinear":
            parser.error("single-model scaling supports noncollinear")
        if args.model == "full" and (
            args.backend != "torch" or args.atom_strategy or args.moment_tp_strategy
        ):
            parser.error("the full-storage reference uses PyTorch")
        if args.warmup < 0 or args.repeats < 1:
            parser.error("warmup must be nonnegative and repeats positive")
        row = {
            k: v
            for k, v in vars(args).items()
            if k not in ("cache_dir", "graph_cache_dir")
        }
        row.update(out=str(args.out), step=args.steps, stage="setup")
        try:
            _measure(args, row)
        except RuntimeError as error:
            if not _allocation_failure(
                error, row, row["stage"], torch.device(args.device)
            ):
                raise
            row["status"] = "oom"
        print(json.dumps(row), flush=True)
        if args.out:
            with args.out.open("a") as handle:
                print(json.dumps(row), file=handle)
        return int(row["status"] != "ok")
    vector = args.mode == "noncollinear"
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
            model = build_potential(
                **config,
                mode=args.mode,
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
    backends = ["full", "triton"]
    if args.include_tilelang:
        backends.append("tilelang")
    for backend in backends:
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

    for backend in backends:
        for workload in ("inference", "training"):
            train = workload == "training"
            model = model_for(backend).train(train).requires_grad_(train)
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


FE_MOMENT = 2.2
FE_MOMENT_JITTER = 0.1


def _iron_moments(count, seed):
    # Preserve the original directions independently of the position and magnitude draws.
    directions = np.random.default_rng(seed).normal(size=(count, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    offsets = np.random.default_rng([seed, 2]).uniform(
        -FE_MOMENT_JITTER, FE_MOMENT_JITTER, size=(count, 1)
    )

    return directions * (FE_MOMENT + offsets)


def _measure(args, row):
    device = torch.device(args.device)
    args.seed = 0
    torch.manual_seed(args.seed)
    start = time.perf_counter()
    cache = BenchmarkCache(args.cache_dir, row, args.graph_cache_dir)
    settings = {}
    if args.model == "compact":
        settings = execution_settings(args.backend, args.mode)
        for name in ("atom_strategy", "moment_tp_strategy"):
            if getattr(args, name) is not None:
                settings[name] = getattr(args, name)
        row["execution"] = settings
    spec = system_spec(args, 5.0)
    graph, reciprocal = cache.graph(
        spec,
        lambda: build_system(args.system, seed=args.seed),
        settings.get("radial_sharing") == "reciprocal",
    )
    pos = graph["pos"].to(device, torch.float32)
    idx = graph["edge_idx"].to(device)
    counts = graph["num_atoms"].to(device)
    types = graph["atom_type"].to(device)
    offset = (graph["shifts"] @ graph["cell"]).to(device, torch.float32)
    volume = graph["cell"].det().item()
    if args.system.startswith("fe:"):
        moments = torch.as_tensor(
            _iron_moments(len(pos), args.seed), dtype=torch.float32, device=device
        )
        spec["moments"] = dict(
            directions="isotropic",
            magnitude_mu_B=FE_MOMENT,
            uniform_half_width_mu_B=FE_MOMENT_JITTER,
        )
    else:
        moments = torch.randn(len(pos), 3).to(device)
        spec["moments"] = "standard normal components"
    if moments.shape != (len(types), 3) or not torch.isfinite(moments).all():
        raise ValueError("Invalid moments for benchmark sites")
    row.update(atoms=len(pos), edges=idx.shape[1], system_spec=spec)
    cfg = model_config(args.L, args.layers, args.F)
    cfg.pop("mode")
    cfg.update(
        m_cut=torch.tensor(5.0),
        magmom_scale=torch.tensor(1.5),
        magmom_polyadics_mode="by_dataset",
        m_radial_basis_degree=8,
        atomic_moment_weight_mode="species_scale",
    )
    torch.manual_seed(0)
    row.update(
        seed=0,
        env=environment(device),
        config={k: v.tolist() if torch.is_tensor(v) else v for k, v in cfg.items()},
    )
    config = dict(mode=args.mode, **cfg)
    model = cache.model(
        config,
        args.seed,
        lambda: InteratomicPotentialMagnetic(**cfg),
        (lambda: build_potential(**config, **settings))
        if args.model == "compact"
        else None,
    )
    if args.model == "full":
        basis = model.backbone.magmom_radial_module
        basis.r_max = basis.r_max.square()
        evaluate = basis.forward
        basis.forward = lambda r, idx=None: evaluate(r.square(), idx)
    inputs = {}
    if reciprocal is not None:
        inputs["reciprocal"] = reciprocal.to(device)
    row["initial_parameters_sha256"] = _parameter_digest(model)
    if args.frozen:
        model = _load_frozen(model, config | settings, device, row, cache)
    training = args.steps == "train"
    model = model.to(device).train(training).requires_grad_(training)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4) if training else None
    eye = torch.eye(3, device=device)

    def step():
        p = pos.detach().requires_grad_()
        m = moments.detach().requires_grad_()
        vec = p[idx[1]] + offset - p[idx[0]]
        variables = [p, m]
        if training:
            optimizer.zero_grad(set_to_none=True)
            strain = torch.zeros_like(eye, requires_grad=True)
            vec = vec @ (eye + (strain + strain.T) / 2)
            variables.append(strain)
        energy = model(vec, idx, types, counts, magmom=m, **inputs)[0]
        grads = torch.autograd.grad(energy.sum(), variables, create_graph=training)
        if training:
            dp, dm, ds = grads
            loss = (
                energy.square().mean()
                + dp.square().mean()
                + dm.square().mean()
                + (ds / volume).square().mean()
            )
            loss.backward()
            optimizer.step()
            return (loss.detach(),)
        return (energy.detach(), *grads)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    row["setup_ms"] = 1000 * (time.perf_counter() - start)
    row["stage"] = "timing"
    row.update(time_step(step, device, args.warmup, args.repeats))
    row["stage"] = "validation"
    if not all(v.isfinite().all() for v in step()):
        raise ValueError("Benchmark produced a nonfinite output")
    row.update(stage="timing", status="ok")


if __name__ == "__main__":
    raise SystemExit(main())
