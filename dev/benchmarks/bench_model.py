"""Shared benchmark and check harness for the compact model.

One place defines the workloads, how a step is timed and what is recorded, so
every later backend (compiled PyTorch, fused kernels) is measured the same way.

Workloads
    ``model``: production MatPES settings (F=128, L=2 or 3, 2 or 3 layers,
    max_degree 3, full polar paths, Chebyshev 8, r_cut 5 A, radial and output
    MLPs 128x128, ZBL on).
    ``system``: perturbed bcc Fe or diamond Si supercells with 58 or 28
    directed neighbors per atom, respectively, at 5 Angstrom.

Steps
    ``energy``: forward under ``no_grad``.
    ``forces``: energy and dE/dpos, as in MD.
    ``md``: ASE velocity-Verlet step, including neighbor rebuilding and transfers.
    ``train``: energy, forces and stress with ``create_graph``, a loss on all
    three, its backward and an AdamW step.

Measurement
    Warm-up steps are run first and reported separately; the first warm-up
    includes compilation when ``--compile`` is set. Each timed step is bracketed
    by device synchronization. Peak memory is
    ``torch.cuda.max_memory_allocated`` over the timed steps, after
    ``reset_peak_memory_stats``, and reported both in total and above the memory
    allocated before the first timed step (model, optimizer and inputs). CPU runs
    report no peak memory.

Records
    Each workload starts from the same initial parameters with a fresh optimizer.
    Each JSON record identifies what ran without relying on a commit: for carnet,
    natto and the benchmark directory the git HEAD, branch, dirty flag and a hash
    of the uncommitted changes, with the complete model configuration, the system and the measurement
    settings. A step that fails is recorded with its error, or as ``unsupported``
    with a ``reason`` if it cannot run by design (``train`` under ``--compile``).
    If the setup fails (the model, the system, or for compact the check of its
    strategies against dense), every requested step is recorded with the error and
    ``stage="setup"``. Compact records carry ``reference_check``: ``passed``,
    ``not applicable`` for dense strategies, or ``skipped: dense reference out of
    memory`` when only the reference does not fit; the candidate is then still
    timed, unverified, so capacity runs show where it fits and dense does not.
    Each record is appended to the output as soon as it is done.

Exit status
    Every record is written first. The process then exits with 1 if any requested
    step failed, out of memory included, or ``--check`` exceeded a tolerance, and
    with 0 otherwise. An ``unsupported`` step is not a failure.

Usage::

    python dev/benchmarks/bench_model.py --model compact --L 2 --layers 2 \
        --system si:1000 --steps energy,forces,train --device cuda --compile \
        --out results.jsonl

    python dev/benchmarks/bench_model.py --check --L 2 --layers 2 --system si:8

``--check`` compares the compact model with CarNet's full-array model on the
workload, with shared parameters, and prints the largest relative differences
of energy, forces, stress and force-loss parameter gradients.
"""

import argparse
import hashlib
import inspect
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .bench_cache import BenchmarkCache
else:
    from bench_cache import BenchmarkCache

#: Agreement required by ``--check`` and the tests, relative to the largest entry
TOLERANCES = {"float64": 1e-12, "float32": 1e-4}

SYSTEMS = {
    "fe:1024": 8,
    "si:8": 1,
    "si:512": 4,
    "si:1000": 5,
    "si:1024": (4, 4, 8),
    "si:4096": 8,
    "si:8000": 10,
}
FE_LATTICE_A = 2.87
# Keep the outer Fe shell inside 5 A even at maximum relative displacement.
# sqrt(3) * (2.87 + 2 * 0.0075) < 5.
FE_JITTER = 0.0075
SI_LATTICE_A = 5.43
JITTER = 0.05


def model_config(L: int, layers: int, F: int = 128, mode: str = "no_parity") -> dict:
    """MatPES-sized architecture with a 5 Angstrom benchmark cutoff."""
    return dict(
        F=F,
        feature_max_L=L,
        polyadics_max_L=L,
        atomic_numbers=list(range(1, 90)),
        r_cut=5.0,
        num_layers=layers,
        num_average_neigh=32.0,
        max_degree=3,
        radial_basis_degree=8,
        radial_basis_type="chebyshev",
        radial_mlp_hidden_layers=[F, F],
        tp_path_mode="full",
        tp_path_polar_only=True,
        output_mlp_hidden_layers=[F, F],
        use_zbl=True,
        mode=mode,
    )


def build_model(kind: str, config: dict) -> torch.nn.Module:
    if kind == "compact":
        from carnet.model.ip import build_potential

        return build_potential(**config)
    if kind == "full":
        from carnet.legacy.ip import InteratomicPotential

        full_config = config.copy()
        mode = full_config.pop("mode")

        return InteratomicPotential(
            z2_sym_mode="none" if mode == "no_parity" else mode, **full_config
        )

    raise ValueError(f"model must be 'compact' or 'full', got {kind!r}")


def resolved_config(kind: str, config: dict) -> dict:
    """The configuration with every default of the model filled in."""
    if kind == "compact":
        from carnet.model.ip import Potential as constructor
    elif kind == "full":
        from carnet.legacy.ip import InteratomicPotential as constructor
    else:
        raise ValueError(f"model must be 'compact' or 'full', got {kind!r}")
    parameters = inspect.signature(constructor).parameters.values()
    defaults = {
        p.name: p.default
        for p in parameters
        if p.default is not inspect.Parameter.empty
    }
    defaults.pop("z2_sym_mode", None)

    return {**defaults, **config}


def build_system(
    name: str, r_cut: float = 5.0, seed: int = 0, *, strained: bool = False
) -> dict:
    """Build a periodic system with its neighbor list.

    Use fe:1024 or fe:AxBxC for bcc iron at 2.87 Angstrom with
    independent uniform coordinate offsets in [-0.0075, 0.0075] Angstrom.

    ``si:N`` selects a registered size; ``si:AxBxC`` gives positive integer
    conventional-cell repeats for capacity studies. Diamond Si uses a = 5.43 A
    and positions jittered by 0.05 A. Registered sizes are cubic except N=1024,
    which repeats the conventional cell 4x4x8. The optional strained geometry
    compresses and shears the cell before neighbor construction for stress checks.
    """
    from ase.build import bulk
    from matscipy.neighbours import neighbour_list

    repeats = _supercell_repeats(name)
    iron = name.startswith("fe:")
    if iron:
        atoms = bulk("Fe", "bcc", a=FE_LATTICE_A, cubic=True).repeat(repeats)
        # Stream zero is reserved for moment directions in the magnetic worker.
        rng = np.random.default_rng([seed, 1])
        atoms.positions += rng.uniform(
            -FE_JITTER, FE_JITTER, size=atoms.positions.shape
        )
    else:
        atoms = bulk("Si", "diamond", a=SI_LATTICE_A, cubic=True).repeat(repeats)
        rng = np.random.default_rng(seed)
        atoms.positions += rng.normal(scale=JITTER, size=atoms.positions.shape)
    if strained:
        deformation = np.array([[0.85, 0.06, 0], [0.06, 0.88, 0], [0, 0, 0.90]])
        atoms.set_cell(atoms.cell.array @ deformation, scale_atoms=True)
    numbers = atoms.get_atomic_numbers()
    count = (2 if iron else 8) * math.prod(repeats)
    if (
        len(atoms) != count
        or not np.all(numbers == (26 if iron else 14))
        or not np.all(atoms.pbc)
        or np.linalg.det(atoms.cell.array) <= 0
        or not np.isfinite(atoms.get_scaled_positions()).all()
    ):
        raise ValueError("Invalid benchmark supercell")
    i, j, S, dist = neighbour_list("ijSd", atoms, r_cut)
    if not strained:
        a = FE_LATTICE_A if iron else SI_LATTICE_A
        if not np.allclose(atoms.cell.array, np.diag(repeats) * a) or not np.isclose(
            atoms.get_volume() / count, a**3 / (2 if iron else 8)
        ):
            raise ValueError("Unexpected benchmark cell")
        if r_cut == 5.0 and (
            not np.all(np.bincount(i, minlength=count) == (58 if iron else 28))
            or (
                dist.min() < np.sqrt(3) * (a / 2 - 2 * FE_JITTER)
                if iron
                else dist.min() < 1.7
            )
        ):
            raise ValueError("Unexpected neighbor list for the 5 Angstrom workload")
    return dict(
        pos=torch.as_tensor(atoms.positions),
        cell=torch.as_tensor(np.asarray(atoms.cell)),
        edge_idx=torch.as_tensor(np.stack([i, j]), dtype=torch.long),
        shifts=torch.as_tensor(S, dtype=torch.float64),
        atom_type=torch.as_tensor(numbers - 1, dtype=torch.long),
        atomic_number=torch.as_tensor(numbers, dtype=torch.long),
        num_atoms=torch.tensor([len(atoms)]),
    )


def _supercell_repeats(name):
    if name in SYSTEMS:
        rep = SYSTEMS[name]

        return (rep, rep, rep) if isinstance(rep, int) else rep
    if name.startswith(("si:", "fe:")):
        parts = name[3:].split("x")
        if len(parts) == 3 and all(p.isdecimal() and int(p) > 0 for p in parts):
            return tuple(map(int, parts))
    raise ValueError("system must be a registered size, si:AxBxC or fe:AxBxC")


def evaluate(model, system: dict, create_graph: bool, with_stress: bool = True):
    """Energy, forces and stress through a symmetric strain."""
    pos = system["pos"].detach().clone().requires_grad_(True)
    cell = system["cell"]
    strain = torch.zeros(3, 3, dtype=pos.dtype, device=pos.device, requires_grad=True)
    eps = 0.5 * (strain + strain.T)
    pos_s = pos + pos @ eps
    cell_s = cell + cell @ eps
    idx = system["edge_idx"]
    vec = pos_s[idx[1]] + system["shifts"] @ cell_s - pos_s[idx[0]]
    energy, _ = model(
        vec,
        idx,
        system["atom_type"],
        system["num_atoms"],
        **({"reciprocal": system["reciprocal"]} if "reciprocal" in system else {}),
    )
    inputs = [pos, strain] if with_stress else [pos]
    with torch.profiler.record_function("phase/force_derivatives"):
        grads = torch.autograd.grad(energy.sum(), inputs, create_graph=create_graph)
    forces = -grads[0]
    stress = grads[1] / torch.linalg.det(cell).abs() if with_stress else None
    return energy, forces, stress


def make_step(model, system: dict, step: str, optimizer=None, *, r_cut: float):
    if step == "energy":

        def run():
            with torch.no_grad():
                idx = system["edge_idx"]
                pos = system["pos"]
                vec = pos[idx[1]] + system["shifts"] @ system["cell"] - pos[idx[0]]
                return model(
                    vec,
                    idx,
                    system["atom_type"],
                    system["num_atoms"],
                    **(
                        {"reciprocal": system["reciprocal"]}
                        if "reciprocal" in system
                        else {}
                    ),
                )[0]

    elif step == "forces":

        def run():
            return evaluate(model, system, create_graph=False, with_stress=False)[1]

    elif step == "md":
        run = make_md_step(model, system, r_cut)

    elif step == "train":

        def run():
            optimizer.zero_grad(set_to_none=True)
            e, f, s = evaluate(model, system, create_graph=True)
            loss = e.pow(2).mean() + f.pow(2).mean() + s.pow(2).mean()
            with torch.profiler.record_function("phase/parameter_backward"):
                loss.backward()
            with torch.profiler.record_function("phase/optimizer"):
                optimizer.step()
            return loss.detach()

    else:
        raise ValueError(f"unknown step {step!r}")
    return run


def make_md_step(model, system: dict, r_cut: float):
    """Build a full ASE MD step for execution-cost measurement.

    Args:
        model: Energy model on the benchmark device, with energies in eV.
        system: Periodic single-structure tensors with positions/cell in Angstrom.
        r_cut: Neighbor cutoff in Angstrom, matching the model configuration.

    Returns:
        Callable advancing one 0.5 fs velocity-Verlet step. Neighbor rebuilding,
        device transfers, energy/force evaluation and integration are timed. The
        zero initial velocities and untrained model are a synthetic workload,
        not a physical-stability evaluation.
    """
    from ase import Atoms, units
    from ase.calculators.calculator import Calculator, all_changes
    from ase.md.verlet import VelocityVerlet
    from matscipy.neighbours import neighbour_list

    pos = system["pos"]
    device, dtype = pos.device, pos.dtype
    atoms = Atoms(
        numbers=system["atomic_number"].cpu().numpy(),
        positions=pos.detach().cpu().numpy(),
        cell=system["cell"].detach().cpu().numpy(),
        pbc=True,
    )

    class ModelCalculator(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            i, j, shifts = neighbour_list("ijS", self.atoms, r_cut)
            current = {
                **system,
                "pos": torch.as_tensor(
                    self.atoms.positions, device=device, dtype=dtype
                ),
                "cell": torch.as_tensor(
                    np.asarray(self.atoms.cell), device=device, dtype=dtype
                ),
                "edge_idx": torch.as_tensor(
                    np.stack([i, j]), device=device, dtype=torch.long
                ),
                "shifts": torch.as_tensor(shifts, device=device, dtype=dtype),
            }
            if "reciprocal" in current:
                from carnet.module.reciprocal import ReciprocalEdges

                current["reciprocal"] = ReciprocalEdges.from_graph(
                    torch.as_tensor(np.stack([i, j])), torch.as_tensor(shifts)
                ).to(device)
            energy, forces, _ = evaluate(
                model, current, create_graph=False, with_stress=False
            )
            if not torch.isfinite(energy).all() or not torch.isfinite(forces).all():
                raise ValueError("nonfinite MD energy or forces")
            self.results = {
                "energy": float(energy.detach().sum().cpu()),
                "forces": forces.detach().cpu().numpy(),
            }

    atoms.calc = ModelCalculator()
    atoms.set_velocities(np.zeros_like(atoms.positions))
    dynamics = VelocityVerlet(atoms, timestep=0.5 * units.fs, logfile=None)

    def run():
        dynamics.run(1)

        return atoms.get_potential_energy()

    return run


def sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def time_step(run, device, warmup: int, repeats: int) -> dict:
    warm = []
    for _ in range(warmup):
        sync(device)
        t = time.perf_counter()
        run()
        sync(device)
        warm.append(time.perf_counter() - t)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)
    times = []
    for _ in range(repeats):
        sync(device)
        t = time.perf_counter()
        run()
        sync(device)
        times.append(time.perf_counter() - t)

    out = dict(
        warmup_ms=[1e3 * t for t in warm],
        samples_ms=[1e3 * t for t in times],
        median_ms=1e3 * statistics.median(times),
        q1_ms=1e3 * np.percentile(times, 25),
        q3_ms=1e3 * np.percentile(times, 75),
        min_ms=1e3 * min(times),
        repeats=repeats,
    )
    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated(device)
        out.update(peak_mib=peak / 2**20, peak_above_base_mib=(peak - base) / 2**20)
    return out


def source_state(path: Path) -> dict:
    """The code under a directory, committed or not.

    Args:
        path: The directory, usually of a package.

    Returns:
        ``path``, git ``head`` and ``branch``, whether the tree under ``path`` is
        ``dirty``, and ``diff_sha256``, a hash of its uncommitted changes (tracked
        and untracked, ignored files excluded), which is equal for two trees only
        if those changes are. The git entries are None outside a git repository.
    """

    def git(*args: str) -> bytes:
        return subprocess.run(
            ["git", "-C", str(path), *args], capture_output=True, check=True
        ).stdout

    state = dict(path=str(path), head=None, branch=None, dirty=None, diff_sha256=None)
    try:
        head = git("rev-parse", "HEAD").decode().strip()
        branch = git("rev-parse", "--abbrev-ref", "HEAD").decode().strip()
        diff = git("diff", "HEAD", "--binary", "--no-ext-diff", "--", ".")
        others = git("ls-files", "--others", "--exclude-standard", "-z", "--", ".")
    except (OSError, subprocess.CalledProcessError):
        return state

    untracked = sorted(name for name in others.split(b"\0") if name)
    digest = hashlib.sha256(diff)
    for name in untracked:
        digest.update(name + b"\0")
        digest.update((path / name.decode()).read_bytes())

    return dict(
        path=str(path),
        head=head,
        branch=branch,
        dirty=bool(diff or untracked),
        diff_sha256=digest.hexdigest(),
    )


def environment(device: torch.device) -> dict:
    import natto

    import carnet

    def package(module) -> dict:
        return dict(
            version=getattr(module, "__version__", None),
            **source_state(Path(module.__file__).parent),
        )

    env = dict(
        carnet=package(carnet),
        natto=package(natto),
        # this script: workloads, timing and memory accounting
        benchmark=source_state(Path(__file__).resolve().parent),
        torch=torch.__version__,
        python=platform.python_version(),
        host=platform.node(),
        platform=platform.platform(),
        cpu=platform.processor() or platform.machine(),
        cpu_count=os.cpu_count(),
        device=str(device),
    )
    if device.type == "cuda":
        env.update(
            gpu=torch.cuda.get_device_name(device),
            cuda=torch.version.cuda,
            tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
        )
    return env


def measurement(args) -> dict:
    return dict(
        preset=getattr(args, "preset", None),
        warmup=args.warmup,
        repeats=args.repeats,
        sync="device synchronization before and after every step",
        threads=torch.get_num_threads(),
        dtype=args.dtype,
        device=args.device,
        compile=args.compile,
        seed=args.seed,
        neighbor_construction="rebuilt each MD force evaluation; setup only otherwise",
        md={
            "integrator": "ASE VelocityVerlet",
            "timestep_fs": 0.5,
            "initial_velocities": "zero",
            "scope": "synthetic timing only",
        },
        workload="synthetic implementation benchmark; not scientific accuracy",
        profile=args.profile,
        profile_memory="inclusive net allocation per CPU scope; no per-stage peak",
        mode="profile" if args.profile else "timing",
        inference="eval mode, parameter gradients disabled; positional derivatives enabled",
    )


def system_spec(args, r_cut: float) -> dict:
    return dict(
        name=args.system,
        lattice_a=FE_LATTICE_A if args.system.startswith("fe:") else SI_LATTICE_A,
        jitter=FE_JITTER if args.system.startswith("fe:") else JITTER,
        jitter_distribution="uniform_half_width"
        if args.system.startswith("fe:")
        else "gaussian_std",
        r_cut=r_cut,
        seed=args.seed,
    )


def benchmark(args, emit) -> None:
    """Time each step; every outcome, a failed setup included, is emitted.

    The model, the system and the strategy check are the setup. If any of them
    fails, out of memory included, every requested step is recorded with the
    failure and ``stage="setup"``. The check's dense model is released before any
    step is timed.
    """
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    torch.manual_seed(args.seed)
    if args.frozen or args.backend_preset:
        from carnet.backends.profiles import execution_settings

        config = model_config(args.L, args.layers, args.F) | execution_settings(
            args.backend, "no_parity"
        )
    elif args.model == "compact":
        config = compact_config(args)
    else:
        config = model_config(args.L, args.layers, args.F)
    base = dict(
        model=args.model,
        compile=args.compile,
        L=args.L,
        layers=args.layers,
        F=args.F,
        system=args.system,
        path_weight_mode=config.get("path_weight_mode"),
        edge_strategy=config.get("edge_strategy"),
        atom_strategy=config.get("atom_strategy"),
        backend=config.get("backend"),
        dtype=args.dtype,
        seed=args.seed,
        config=resolved_config(args.model, config),
        system_spec=system_spec(args, config["r_cut"]),
        measurement=measurement(args),
        gpu_execution=dict(
            profile=str(getattr(args, "gpu_profile", None)),
            profile_sha256=hashlib.sha256(args.gpu_profile.read_bytes()).hexdigest()
            if getattr(args, "gpu_profile", None)
            else None,
            manual=getattr(args, "gpu_schedule", None),
        ),
        env=environment(device),
    )
    cache = BenchmarkCache(args.cache_dir, base, args.graph_cache_dir)
    steps = args.steps.split(",")
    setup_start = time.perf_counter()
    try:
        sync(device)
        model = _build_benchmark_model(
            args.model,
            config,
            model_config(args.L, args.layers, args.F),
            cache,
            args.seed,
        )
        base["initial_parameters_sha256"] = _parameter_digest(model)
        if args.frozen:
            model = _load_frozen(model, config, device, base, cache)
        model = model.to(device=device, dtype=dtype)
        graph, reciprocal = cache.graph(
            base["system_spec"],
            lambda: build_system(args.system, config["r_cut"], args.seed),
            config.get("radial_sharing") == "reciprocal",
        )
        system = {
            k: (v.to(device, dtype) if v.is_floating_point() else v.to(device))
            for k, v in graph.items()
        }
        if reciprocal is not None:
            system["reciprocal"] = reciprocal.to(device)
        base.update(
            atoms=int(system["num_atoms"].sum()), edges=int(system["edge_idx"].shape[1])
        )
        if args.model == "compact":
            from carnet.module.layer import default_path_weight_mode

            base["path_weight_mode"] = config[
                "path_weight_mode"
            ] or default_path_weight_mode(args.backend, device)
        if args.frozen:
            base["reference_check"] = "not run for exported model"
        elif args.model == "compact" and args.skip_strategy_check:
            base["reference_check"] = "skipped by request"
        elif args.model == "compact":
            try:
                error = strategy_check(model, config, system)
            except ReferenceOutOfMemory:
                error = None
                base["reference_check"] = "skipped: dense reference out of memory"
            else:
                base["reference_check"] = (
                    "not applicable" if error is None else "passed"
                )
            base["strategy_error"] = error
            if error is not None and (
                not math.isfinite(error) or error >= TOLERANCES[args.dtype]
            ):
                base["reference_check"] = "failed"
                raise ValueError(
                    f"strategy agreement failed: {error}; "
                    f"tolerance={TOLERANCES[args.dtype]}"
                )
        runner = torch.compile(model) if args.compile else model
        initial_state = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }
        if getattr(args, "tune_gpu", None):
            from natto.ops import tune_gpu

            tuning_start = time.perf_counter()
            base["setup_ms"] = 1000 * (tuning_start - setup_start)
            with tune_gpu(args.tune_gpu) as profile:
                for step in steps:
                    model.load_state_dict(initial_state)
                    model.train(step == "train")
                    model.requires_grad_(step == "train")
                    optimizer = (
                        torch.optim.AdamW(model.parameters(), lr=1e-4)
                        if step == "train"
                        else None
                    )
                    run = make_step(
                        runner, system, step, optimizer, r_cut=config["r_cut"]
                    )
                    run()
            emit(
                dict(
                    base,
                    step="tune",
                    status="ok",
                    profile=str(args.tune_gpu),
                    contractions=len(profile.entries),
                    tuning_ms=1000 * (time.perf_counter() - tuning_start),
                )
            )

            return
        sync(device)
    except Exception as error:  # out of memory included
        base["setup_ms"] = 1e3 * (time.perf_counter() - setup_start)
        status = "oom" if isinstance(error, torch.OutOfMemoryError) else None
        status = status or f"error: {type(error).__name__}: {error}"[:500]
        for step in steps:
            emit(dict(base, step=step, status=status, stage="setup"))
        return
    finally:
        base["setup_ms"] = 1e3 * (time.perf_counter() - setup_start)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for step in steps:
        record = dict(base, step=step)
        stage = "setup"
        try:
            model.load_state_dict(initial_state)
            model.train(step == "train")
            model.requires_grad_(step == "train")
            model.zero_grad(set_to_none=True)
            optimizer = (
                torch.optim.AdamW(model.parameters(), lr=1e-4)
                if step == "train"
                else None
            )
            run = make_step(runner, system, step, optimizer, r_cut=config["r_cut"])
            if args.profile:
                for _ in range(args.warmup):
                    run()
                sync(device)
                from profiling.stages import profile_step

                try:
                    trace_dir = getattr(args, "trace_dir", None)
                    trace_path = trace_dir / f"{step}.json" if trace_dir else None
                    record["profile"] = profile_step(model, run, device, trace_path)
                    if trace_path is not None:
                        record["trace_path"] = str(trace_path)
                except Exception as error:
                    record["profile_error"] = f"{type(error).__name__}: {error}"
            else:
                stage = "timing"
                record.update(time_step(run, device, args.warmup, args.repeats))
                if step in ("forces", "train"):
                    stage = "validation"
                    if not run().detach().isfinite().all():
                        raise ValueError("Nonfinite result after timing")
                record["stage"] = "timing"
            record["status"] = (
                f"error: profiling failed: {record['profile_error']}"
                if "profile_error" in record
                else "ok"
            )
        except Exception as error:
            message = f"{type(error).__name__}: {error}"[:500]
            if _allocation_failure(error, record, stage, device):
                record.update(status="oom", stage=stage)
            elif args.compile and step == "train" and "double backward" in message:
                record.update(
                    status="unsupported",
                    reason=f"torch.compile has no double backward: {message}",
                )
            else:
                record.update(status=f"error: {message}", stage=stage)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        emit(record)


def _allocation_failure(error, row, stage, device):
    if isinstance(error, torch.OutOfMemoryError):
        return True
    if (
        stage not in ("timing", "validation")
        or device.type != "cuda"
        or "CUBLAS_STATUS_ALLOC_FAILED" not in str(error)
    ):
        return False
    free, total = torch.cuda.mem_get_info(device)
    peak = torch.cuda.max_memory_allocated(device)
    row.update(
        allocation_error=str(error), free_mib=free / 2**20, allocated_mib=peak / 2**20
    )

    # A handle failure alone can also indicate a broken CUDA environment.
    return free < 64 * 2**20 and peak > 0.8 * total


def _load_frozen(model, config, device, row, cache=None):
    from carnet.backends.profiles import (
        frozen_first_layer_tile,
        inference_settings,
        read_execution_profile,
    )
    from carnet.inference.export import export_frozen, load_potential_frozen

    backend = config["backend"]
    mode = config["mode"]
    settings = inference_settings(
        read_execution_profile(
            backend, frozen=backend == "triton" and mode == "no_parity"
        ),
        mode,
    )
    start = time.perf_counter()
    row["frozen"] = dict(
        intervals=512,
        weights="running",
        execution=settings,
        first_layer_tile=frozen_first_layer_tile(settings, mode),
    )
    path = (
        cache.path("frozen", config, row["initial_parameters_sha256"], row["frozen"])
        if cache
        else None
    )
    with tempfile.TemporaryDirectory() as folder:
        artifact = path or Path(folder) / "frozen.pt"
        if not artifact.exists():
            source = Path(folder) / "source.pt"
            torch.save(
                dict(
                    hyper_parameters=dict(other_hparams=dict(model=config)),
                    state_dict={"model." + k: v for k, v in model.state_dict().items()},
                ),
                source,
            )
            try:
                export_frozen(
                    source, artifact, backend=backend, intervals=512, weights="running"
                )
            except FileExistsError:
                # Another worker published the identical export first.
                if not artifact.exists():
                    raise
        result = load_potential_frozen(artifact, device=device)
    if cache:
        cache.times["frozen"] = 1000 * (time.perf_counter() - start)

    return result


def _build_benchmark_model(kind, config, full_config, cache=None, seed=0):
    cache = cache or BenchmarkCache(None, {})

    return cache.model(
        full_config,
        seed,
        lambda: build_model("full", full_config),
        (lambda: build_model("compact", config)) if kind == "compact" else None,
    )


def _parameter_digest(model) -> str:
    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        digest.update(name.encode())
        digest.update(str((parameter.dtype, tuple(parameter.shape))).encode())
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())

    return digest.hexdigest()


def compact_config(args) -> dict:
    """The compact model's configuration with the requested strategies and backend."""
    return dict(
        model_config(args.L, args.layers, args.F),
        radial_silu=getattr(args, "radial_silu", "torch"),
        path_weight_mode=getattr(args, "path_weight_mode", None),
        radial_sharing=getattr(args, "radial_sharing", "reciprocal"),
        edge_strategy=strategy_arg(args.edge_strategy),
        atom_strategy=strategy_arg(args.atom_strategy),
        backend=args.backend,
    )


def strategy_arg(value: str) -> str | list[str]:
    """One strategy, or one per layer separated by commas."""
    return value.split(",") if "," in value else value


class ReferenceOutOfMemory(Exception):
    """The dense reference of the strategy check does not fit in memory."""


def strategy_check(model, config: dict, system: dict) -> float | None:
    """Largest relative difference in energy and forces from the dense strategies.

    The dense model gets the parameters of ``model``, so a nonzero value is the
    round-off of the strategies in the benchmark dtype. None for dense itself.
    The reference is evaluated and released before the candidate.

    Raises:
        ReferenceOutOfMemory: If the dense reference runs out of memory; an out of
            memory of the candidate propagates as ``torch.OutOfMemoryError``.
    """
    from carnet.module.layer import default_path_weight_mode

    if (
        config["edge_strategy"] == "dense"
        and config["atom_strategy"] == "dense"
        and config.get("radial_silu", "torch") == "torch"
        and ("reciprocal" not in system or config.get("radial_sharing") == "directed")
        and (
            config.get("path_weight_mode")
            or default_path_weight_mode(
                config.get("backend", "torch"), next(model.parameters()).device
            )
        )
        == "original"
    ):
        return None
    p = next(model.parameters())
    try:
        refs = _dense_reference_outputs(model, config, system)
    except torch.OutOfMemoryError as error:
        message = str(error)
    else:
        message = None
    if p.device.type == "cuda":
        torch.cuda.empty_cache()
    if message is not None:
        raise ReferenceOutOfMemory(message)
    outs = evaluate(model, system, create_graph=False, with_stress=False)
    errors = []
    for ref, out in zip(refs, outs[:2]):  # energy, forces
        out = out.detach()
        errors.append(
            ((out - ref).abs().max() / ref.abs().max().clamp_min(1e-30)).item()
        )

    return max(errors) if all(math.isfinite(e) for e in errors) else float("inf")


def _dense_reference_outputs(model, config: dict, system: dict):
    """Return detached reference values, releasing the reference model on return."""
    parameter = next(model.parameters())
    dense = build_model(
        "compact",
        {
            **config,
            "edge_strategy": "dense",
            "atom_strategy": "dense",
            "radial_silu": "torch",
            "path_weight_mode": "original",
            "radial_sharing": "directed",
        },
    ).to(device=parameter.device, dtype=parameter.dtype)
    dense.load_state_dict(model.state_dict(), strict=True)
    energy, forces, _ = evaluate(dense, system, create_graph=False, with_stress=False)

    return energy.detach(), forces.detach()


def _attach_radial_map(system, graph, config, device):
    """Attach a physical graph's radial indices for compact reciprocal evaluation."""
    if config.get("radial_sharing") == "reciprocal" and config["mode"] in (
        "no_parity",
        "parity",
    ):
        from carnet.module.reciprocal import ReciprocalEdges

        system["reciprocal"] = ReciprocalEdges.from_graph(
            graph["edge_idx"], graph["shifts"].long()
        ).to(device)


def check(args, config: dict) -> dict:
    """Compact against full-array on one workload, shared parameters.

    Args:
        args: The command-line arguments.
        config: The compact model's configuration, strategies included; the
            full-array model takes the rest of it.

    Returns:
        Per-dtype errors and pass flags. For one conventional Si cell, unstrained stress uses an
        absolute error in eV/Angstrom^3 and strained stress uses relative errors.
    """
    device = torch.device(args.device)
    full_config = model_config(args.L, args.layers, args.F)
    result = {}
    # The native radial derivatives support FP32 candidates. Every candidate
    # is still compared to the full-storage PyTorch model evaluated in FP64.
    dtypes = (
        ("float64", "float32")
        if config.get("radial_silu", "torch") == "torch"
        else ("float32",)
    )
    single_cell = _supercell_repeats(args.system) == (1, 1, 1)
    for dtype_name in dtypes:
        dtype = getattr(torch, dtype_name)
        torch.manual_seed(args.seed)
        full = build_model("full", full_config).to(device, dtype)
        compact = build_model("compact", config).to(device, dtype)
        compact.load_state_dict(full.state_dict(), strict=True)
        ref64 = build_model("full", full_config).to(device, torch.float64)
        ref64.load_state_dict(full.state_dict(), strict=True)
        system = build_system(args.system, seed=args.seed)

        def prepare(model, dt, system):
            s = {
                k: (v.to(device, dt) if v.is_floating_point() else v.to(device))
                for k, v in system.items()
            }
            if model is compact:
                _attach_radial_map(s, system, config, device)

            return s

        def outputs(model, dt):
            e, f, st = evaluate(model, prepare(model, dt, system), create_graph=True)
            loss = e.pow(2).mean() + f.pow(2).mean() + st.pow(2).mean()
            names, params = zip(*sorted(model.named_parameters()))
            g = torch.autograd.grad(loss, params, allow_unused=True)
            g = torch.cat([x.flatten() for x in g if x is not None])
            return [x.detach().double() for x in (e, f, st, g)]

        reference = outputs(ref64, torch.float64)
        mine = outputs(compact, dtype)
        names = ("energy", "forces", "stress", "grad")
        errors = {
            name: float((a - b).abs().max() / b.abs().max())
            for name, a, b in zip(names, mine, reference)
            if name != "stress" or not single_cell
        }
        tolerance = TOLERANCES[dtype_name]
        if single_cell:
            # The jittered cell has nearly zero stress with the benchmark weights.
            stress_abs = float((mine[2] - reference[2]).abs().max())
            abs_tolerance = 1e-10 if dtype == torch.float32 else 1e-16
            strained = build_system(args.system, seed=args.seed, strained=True)
            stress64 = evaluate(
                ref64, prepare(ref64, torch.float64, strained), create_graph=False
            )[2].double()
            stress = evaluate(
                compact, prepare(compact, dtype, strained), create_graph=False
            )[2].double()
            shear = torch.triu_indices(3, 3, offset=1)
            for label, a, b in (
                ("normal", stress.diag(), stress64.diag()),
                ("shear", stress[shear[0], shear[1]], stress64[shear[0], shear[1]]),
            ):
                scale = float(b.abs().max())
                if not scale > 1e-5:
                    raise ValueError(
                        f"Strained Si reference {label} stress too small: {scale}"
                    )
                errors[f"stress_{label}"] = float((a - b).abs().max()) / scale
                print(f"Strained Si reference {label} stress maximum: {scale:.6g}")
            passed = stress_abs < abs_tolerance and all(
                v < tolerance for v in errors.values()
            )
            errors["stress_abs_unstrained"] = stress_abs
        else:
            passed = all(v < tolerance for v in errors.values())
        result[dtype_name] = {**errors, "pass": passed}
    print(json.dumps(result, indent=1))
    return result


def failures(records: list[dict]) -> list[str]:
    """What failed in a run: steps that did not finish and checks out of tolerance.

    Args:
        records: The records of a run.

    Returns:
        One short description per failure, empty if the run succeeded.
    """
    out = []
    for record in records:
        if "check" in record:
            for dtype, result in record["check"].items():
                if not result["pass"]:
                    out.append(f"check {dtype} out of tolerance")
        elif record["status"] not in ("ok", "unsupported"):
            status = record["status"].splitlines()[0]
            out.append(f"step {record['step']}: {status}")

    return out


def main(argv=None) -> int:
    """Run the harness and write its records.

    Args:
        argv: Command line arguments, by default those of the process.

    Returns:
        The exit status: 1 if a requested step or check failed, otherwise 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--backend-preset",
        action="store_true",
        help="Use bundled compact settings for the selected backend",
    )
    parser.add_argument(
        "--frozen",
        action="store_true",
        help="Time an exported compact FP32 model with the bundled backend profile",
    )
    parser.add_argument("--model", default="compact", choices=["compact", "full"])
    parser.add_argument("--L", type=int, default=2)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--F", type=int, default=128)
    parser.add_argument(
        "--system",
        default="si:1024",
        help="registered size, si:AxBxC or fe:AxBxC repeats",
    )
    parser.add_argument(
        "--skip-strategy-check",
        action="store_true",
        help="omit the dense comparison after validating the strategy at a smaller size",
    )
    parser.add_argument("--steps", default="forces,train")
    parser.add_argument(
        "--radial-sharing",
        choices=("reciprocal", "directed"),
        default="reciprocal",
        help="radial evaluation for the compact nonmagnetic model",
    )
    parser.add_argument(
        "--radial-silu", choices=("torch", "triton", "tilelang"), default="torch"
    )
    parser.add_argument(
        "--path-weight-mode",
        choices=("original", "packed", "folded"),
    )
    parser.add_argument(
        "--edge-strategy", default="dense", help="compact only; per layer: a,b"
    )
    parser.add_argument(
        "--atom-strategy", default="fused", help="compact only; per layer: a,b"
    )
    parser.add_argument(
        "--backend",
        default="torch",
        choices=["torch", "triton", "tilelang"],
        help="compact only: where the fused strategies run; GPU backends need CUDA",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--graph-cache-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--preset", choices=("quick", "detailed"), default="quick")
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=None, help="CPU threads")
    parser.add_argument("--out", type=Path, default=None, help="append JSON lines")
    parser.add_argument("--check", action="store_true", help="compare with full array")
    parser.add_argument(
        "--profile",
        action="store_true",
        help="profile only after warmup; do not collect timing samples",
    )
    parser.add_argument(
        "--trace-dir", type=Path, help="save Chrome timelines when using --profile"
    )
    parser.add_argument(
        "--gpu-profile", type=Path, help="apply a saved natto GPU schedule profile"
    )
    parser.add_argument(
        "--gpu-schedule", help="manual backend schedule as a JSON object"
    )
    parser.add_argument(
        "--tune-gpu",
        type=Path,
        help="explicit calibration only; save a new profile and candidate JSONL",
    )
    args = parser.parse_args(argv)
    if args.backend_preset and (args.model != "compact" or args.check):
        parser.error("--backend-preset requires compact timing")
    if (args.backend_preset or args.frozen) and any(
        opt.split("=")[0]
        in {
            "--edge-strategy",
            "--atom-strategy",
            "--radial-sharing",
            "--path-weight-mode",
            "--radial-silu",
        }
        for opt in (sys.argv[1:] if argv is None else argv)
    ):
        parser.error(
            "bundled profiles cannot be combined with manual strategy settings"
        )
    if args.frozen and (
        args.steps != "forces"
        or args.model != "compact"
        or args.dtype != "float32"
        or args.check
        or args.compile
        or args.tune_gpu
        or args.gpu_schedule
        or args.gpu_profile
        or args.profile
        or args.backend == "tilelang"
    ):
        parser.error(
            "--frozen requires compact FP32 forces with the torch or triton profile"
        )
    if args.model == "full" and args.radial_silu != "torch":
        parser.error("GPU radial SiLU requires --model compact")
    if args.model == "full" and args.path_weight_mode not in (None, "original"):
        parser.error("--path-weight-mode packed or folded requires --model compact")
    if args.warmup is None:
        args.warmup = 5
    if args.repeats is None:
        args.repeats = 10
    if args.gpu_profile or args.gpu_schedule or args.tune_gpu:
        if (
            args.model != "compact"
            or args.backend not in ("triton", "tilelang")
            or args.device != "cuda"
        ):
            parser.error("GPU execution options need a compact CUDA GPU-backend model")
        if args.check or args.compile or (args.profile and args.tune_gpu):
            parser.error(
                "GPU execution options cannot combine with check/compile; calibration cannot run under the profiler"
            )
        if args.tune_gpu and (args.gpu_profile or args.gpu_schedule):
            parser.error("calibration cannot also apply existing execution settings")
    if args.warmup < 0 or args.repeats < 1:
        parser.error("warmup must be nonnegative and repeats must be positive")
    if args.threads:
        torch.set_num_threads(args.threads)

    records = []
    execution_profile = None

    def emit(record: dict) -> None:
        """Keep, print, and append to the output at once, so earlier records survive."""
        if execution_profile is not None:
            record["gpu_profile_hits"] = execution_profile.hits
            record["gpu_profile_misses"] = execution_profile.misses
        records.append(record)
        brief = ("env", "config", "system_spec", "measurement")
        print(
            json.dumps({k: v for k, v in record.items() if k not in brief}, default=str)
        )
        if args.out is not None:
            with args.out.open("a") as fh:
                # defaults that are not JSON, such as tensors, go in as strings
                fh.write(json.dumps(record, default=str) + "\n")

    if args.check:
        # the full-array reference keeps the rounding of the dtype it is built in, so
        # it must be built in float64 to be a float64 reference
        torch.set_default_dtype(torch.float64)
        config = compact_config(args)
        record = dict(
            edge_strategy=config["edge_strategy"],
            atom_strategy=config["atom_strategy"],
            backend=config["backend"],
            config=resolved_config("compact", config),
            system_spec=system_spec(args, config["r_cut"]),
            measurement=measurement(args),
            env=environment(torch.device(args.device)),
        )
        try:
            record["check"] = check(args, config)
        except Exception as error:  # an unknown strategy included
            record.update(
                step="check", status=f"error: {type(error).__name__}: {error}"
            )
        emit(record)
    else:
        execution = nullcontext()
        profile = None
        if args.gpu_profile or args.gpu_schedule:
            from natto.ops import (
                GPUProfile,
                TileLangSchedule,
                TritonSchedule,
                gpu_execution,
            )

            profile = GPUProfile.load(args.gpu_profile) if args.gpu_profile else None
            execution_profile = profile
            manual = {}
            if args.gpu_schedule:
                cls = TritonSchedule if args.backend == "triton" else TileLangSchedule
                manual[args.backend] = cls(**json.loads(args.gpu_schedule))
            execution = gpu_execution(profile=profile, **manual)
        with execution:
            benchmark(args, emit)
        if profile is not None:
            print(
                json.dumps(
                    dict(profile_hits=profile.hits, profile_misses=profile.misses)
                )
            )

    failed = failures(records)
    if failed:
        print(f"FAILED: {'; '.join(failed)}", file=sys.stderr)

        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
