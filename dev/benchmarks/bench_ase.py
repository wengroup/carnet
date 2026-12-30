"""Measure complete ASE molecular dynamics steps on periodic diamond Si.

Use a Si-compatible checkpoint or export. Each run starts from the same
perturbed crystal and thermal velocities. See README.md for the timing scope.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from ase import units
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.md.verlet import VelocityVerlet

from carnet.ext.ase.calculator import CarnetCalculator

if __package__:
    from .bench_model import build_atoms, time_step
else:
    from bench_model import build_atoms, time_step


def main():
    """Time ASE dynamics and emit a JSON record for each requested size."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", type=Path, help="Si checkpoint (.ckpt) or export (.pt)"
    )
    parser.add_argument(
        "--out", type=Path, help="Append one JSON record per size to this file"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--backend", choices=["torch", "triton"])
    parser.add_argument("--neighbor-backend", choices=["matscipy", "alchemi"])
    parser.add_argument(
        "--skin", type=float, default=0.0, help="ALCHEMI skin in angstroms (default: 0)"
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[4096 * 2**n for n in range(6)],
        help="Si atom counts, powers of two starting at 8",
    )
    parser.add_argument("--ensemble", choices=["nve", "nvt"], default="nve")
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--timestep-fs", type=float, default=1.0)
    args = parser.parse_args()
    if args.steps < 1 or args.warmup < 0 or not 0 < args.timestep_fs < float("inf"):
        parser.error("Use positive steps and timestep and nonnegative warmup.")
    for size in args.sizes:
        if size < 8 or size & (size - 1):
            parser.error("Each size must be a power of two of at least 8.")
        record = _measure(args, size)
        line = json.dumps(record, allow_nan=False)
        if args.out:
            with args.out.open("a") as out:
                print(line, file=out)
        print(line, flush=True)


def _measure(args, size):
    # Distribute powers of two over three axes of the eight-atom cubic cell.
    q, r = divmod(size.bit_length() - 4, 3)
    repeats = "x".join(str(2 ** (q + (axis < r))) for axis in (2, 1, 0))
    atoms = build_atoms("si:" + repeats)
    MaxwellBoltzmannDistribution(
        atoms, temperature_K=300, rng=np.random.default_rng(42)
    )
    calc = CarnetCalculator(
        args.model,
        device=args.device,
        backend=args.backend,
        neighbor_backend=args.neighbor_backend,
        skin=args.skin,
        need_stress=False,
    )
    atoms.calc = calc
    neighbors = calc._neighbors
    rebuilds = []
    temperatures = []
    dt = args.timestep_fs * units.fs
    if args.ensemble == "nvt":
        integrator = Langevin(
            atoms,
            dt,
            temperature_K=300,
            friction=0.01 / units.fs,
            rng=np.random.default_rng(43),
            fixcm=False,
        )
    else:
        integrator = VelocityVerlet(atoms, dt)
    with integrator as dynamics:
        frames = dynamics.irun(args.warmup + args.steps)
        next(frames)  # Initial force evaluation before the first MD step.

        def advance():
            old = neighbors.reference if neighbors else None
            next(frames)
            if (
                dynamics.nsteps > args.warmup
                and (dynamics.nsteps - args.warmup - 1) % 10 == 0
            ):
                temperatures.append(atoms.get_temperature())
            rebuilds.append(old is None or old is not neighbors.reference)

        result = time_step(advance, calc.device, args.warmup, args.steps)
    if (
        not np.isfinite(atoms.get_potential_energy())
        or not np.isfinite(atoms.get_forces()).all()
    ):
        raise ValueError("Nonfinite final energy or forces")
    mean_ms = float(np.mean(result["samples_ms"]))
    result.update(
        ensemble=args.ensemble,
        mean_temperature_K=float(np.mean(temperatures)),
        model=str(args.model),
        atoms=size,
        device=str(calc.device),
        backend=calc.model.backbone.backend,
        dtype=str(calc.dtype),
        cutoff_A=float(calc.r_cut),
        neighbor_backend=calc.neighbor_backend,
        skin_A=neighbors.skin if neighbors else 0.0,
        rebuilds=sum(rebuilds[args.warmup :]),
        timestep_fs=args.timestep_fs,
        mean_ms=mean_ms,
        ns_per_day=86.4 * args.timestep_fs / mean_ms,
    )

    return result


if __name__ == "__main__":
    main()
