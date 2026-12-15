"""Double periodic Si or Fe cells to CUDA OOM, then refine the measured capacity bracket."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from math import isqrt
from pathlib import Path


def main():
    """Run an independent size search for one backend, architecture and workload."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["no_parity", "noncollinear"], required=True)
    parser.add_argument("--step", choices=["forces", "train"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=("full", "compact"), default="compact")
    parser.add_argument("--start", type=int, default=1024)
    parser.add_argument("--structure", choices=("si", "fe"), default="si")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed points with the same search settings",
    )
    parser.add_argument(
        "--frozen",
        action="store_true",
        help="Use a compact exported model for force inference",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        help="atoms; defaults to 256 for full storage, 1024 for compact",
    )
    parser.add_argument(
        "options", nargs=argparse.REMAINDER, help="worker arguments after --"
    )
    args = parser.parse_args()
    options = args.options
    if options[:1] == ["--"]:
        options = options[1:]
    resolution = (
        args.resolution
        if args.resolution is not None
        else (256 if args.model == "full" else 1024)
    )
    if args.frozen and (args.model != "compact" or args.step != "forces"):
        parser.error("frozen models require compact force inference")
    unit = 8 if args.structure == "si" else 2
    if any(x < unit or x % unit for x in (args.start, resolution)):
        parser.error(f"start and resolution must be positive multiples of {unit}")
    worker = "bench_model.py" if args.mode == "no_parity" else "bench_magnetic.py"
    prefix = [sys.executable, str(Path(__file__).with_name(worker))]
    if args.mode != "no_parity":
        prefix.append(args.mode)
    prefix.extend(["--model", args.model])
    if args.frozen:
        prefix.append("--frozen")
        if not any(opt.split("=")[0] == "--backend" for opt in options):
            prefix.extend(["--backend", "triton"])
    if any(
        opt.split("=")[0]
        in {
            "--model",
            "--frozen",
            "--device",
            "--system",
            "--out",
            "--steps",
            "--check",
            "--profile",
            "--tune-gpu",
            "--skip-strategy-check",
            "--warmup",
            "--repeats",
        }
        for opt in options
    ):
        parser.error(
            "capacity.py controls workload and timing; pass only worker configuration after --"
        )
    signature = dict(
        mode=args.mode,
        structure=args.structure,
        model=args.model,
        frozen=args.frozen,
        step=args.step,
        start=args.start,
        resolution=resolution,
        options=options,
        profiles={
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in _profile_paths(options)
        },
        scripts={
            name: hashlib.sha256(
                Path(__file__).with_name(name).read_bytes()
            ).hexdigest()
            for name in ("capacity.py", "bench_model.py", "bench_magnetic.py")
        },
    )
    cached = {}
    if args.resume:
        for line in args.out.read_text().splitlines():
            row = json.loads(line)
            if row.get("search") != signature:
                parser.error("cannot resume a different benchmark configuration")
            if "largest_success" in row:
                print(line)
                return
            if row.get("accepted"):
                cached[row["atoms"], row["capacity_probe"]] = row["status"] == "ok"
    with (
        args.out.open("a" if args.resume else "x") as output,
        tempfile.TemporaryDirectory() as directory,
    ):

        def probe(n, refine):
            key = (n, refine)
            if key in cached:
                return cached[key]
            repeats = _repeats(n, unit)
            path = Path(directory) / f"{n}-{refine}.jsonl"
            system = args.structure + ":" + "x".join(map(str, repeats))
            cmd = (
                prefix
                + (
                    ["--skip-strategy-check"]
                    if args.mode == "no_parity" and n != args.start
                    else []
                )
                + options
                + [
                    "--system",
                    system,
                    "--steps",
                    args.step,
                    "--device",
                    "cuda",
                    "--warmup",
                    str(1 if refine else 5),
                    "--repeats",
                    str(1 if refine else 8),
                    "--out",
                    str(path),
                ]
            )
            result = subprocess.run(cmd)
            rows = (
                [json.loads(line) for line in path.read_text().splitlines()]
                if path.exists()
                else []
            )
            if len(rows) != 1:
                raise RuntimeError(
                    f"Expected one worker record at {n} atoms, exit {result.returncode}"
                )
            row = rows[0]
            row.update(
                capacity_probe=refine,
                mode=args.mode,
                search=signature,
                exit_code=result.returncode,
            )
            try:
                if (
                    row.get("atoms") != n
                    or row.get("system") != system
                    or row.get("edges") != n * (28 if unit == 8 else 58)
                ):
                    raise RuntimeError(
                        f"Unexpected graph or setup failure at {n} atoms: {row.get('status')}"
                    )
                ok = _measured_success(row, args.step, result.returncode)
                if ok and len(row["samples_ms"]) != (1 if refine else 8):
                    raise RuntimeError("Incomplete timing samples")
                cached[key] = ok
            finally:
                row["accepted"] = key in cached
                print(json.dumps(row), file=output, flush=True)

            return ok

        summary = _confirmed_search(probe, args.start, resolution, unit)
        print(json.dumps(dict(summary, search=signature)), file=output, flush=True)


def _profile_paths(options):
    for i, arg in enumerate(options):
        if arg == "--gpu-profile":
            yield Path(options[i + 1])
        elif arg.startswith("--gpu-profile="):
            yield Path(arg.split("=", 1)[1])


def _confirmed_search(probe, start, resolution, unit):
    # A short success can still exhaust memory after more optimizer steps.
    timed = {}

    def measure(n, refine):
        if not refine:
            if n not in timed:
                timed[n] = probe(n, False)
            return timed[n]

        return probe(n, True)

    lo, hi = _search(measure, start, resolution, unit)
    if lo and not measure(lo, False):
        ceiling = lo
        floor = max(n for n, ok in timed.items() if ok)
        while ceiling - floor > resolution:
            # Keep confirmation points on the requested capacity grid.
            steps = (ceiling - floor + resolution - 1) // resolution
            mid = floor + (steps // 2) * resolution
            if measure(mid, False):
                floor = mid
            else:
                ceiling = mid

    return dict(
        largest_success=lo,
        smallest_oom=hi,
        resolution=resolution,
        largest_timed_success=max((n for n, ok in timed.items() if ok), default=None),
        smallest_timed_oom=min(n for n, ok in timed.items() if not ok),
    )


def _measured_success(row, step, returncode):
    status = row.get("status")
    stage = row.get("stage")
    if row.get("step") == step and stage in ("timing", "validation"):
        if status == "oom" and returncode in (0, 1):
            return False
        if (
            status == "ok"
            and stage == "timing"
            and returncode == 0
            and "median_ms" in row
            and "peak_mib" in row
        ):
            return True
    raise RuntimeError(
        f"No capacity measurement for {step} at {row['atoms']} atoms: "
        f"worker step={row.get('step')}, stage={stage}, status={status}, exit={returncode}"
    )


def _search(probe, start, resolution, unit=8):
    lo, hi = 0, start
    while probe(hi, False):
        lo, hi = hi, 2 * hi
    while lo and hi - lo > resolution:
        mid = ((hi + lo) // (2 * unit)) * unit
        if probe(mid, True):
            lo = mid
        else:
            hi = mid

    return lo or None, hi


def _repeats(atoms, unit=8):
    cells = atoms // unit
    a = max(
        i
        for i in range(1, round(cells ** (1 / 3)) + 1)
        if i**3 <= cells and cells % i == 0
    )
    b = max(i for i in range(1, isqrt(cells // a) + 1) if (cells // a) % i == 0)

    return a, b, cells // (a * b)


if __name__ == "__main__":
    main()
