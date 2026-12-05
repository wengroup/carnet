"""Double the Si atom count to CUDA OOM, then refine the measured capacity bracket."""

import argparse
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
    parser.add_argument("--start", type=int, default=256)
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
    if any(x < 8 or x % 8 for x in (args.start, resolution)):
        parser.error("start and resolution must be positive multiples of eight")
    worker = "bench_model.py" if args.mode == "no_parity" else "bench_magnetic.py"
    prefix = [sys.executable, str(Path(__file__).with_name(worker))]
    if args.mode != "no_parity":
        prefix.append(args.mode)
    prefix.extend(["--model", args.model])
    if any(
        opt.split("=")[0]
        in {
            "--model",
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
    with args.out.open("x") as output, tempfile.TemporaryDirectory() as directory:

        def probe(n, refine):
            repeats = _repeats(n)
            path = Path(directory) / f"{n}.jsonl"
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
                    "si:" + "x".join(map(str, repeats)),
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
            row.update(atoms=n, capacity_probe=refine, mode=args.mode)
            print(json.dumps(row), file=output, flush=True)
            return _measured_success(row, args.step, result.returncode)

        lo, hi = _search(probe, args.start, resolution)
        print(
            json.dumps(
                dict(largest_success=lo, smallest_oom=hi, resolution=resolution)
            ),
            file=output,
        )


def _measured_success(row, step, returncode):
    status = row.get("status")
    stage = row.get("stage")
    if row.get("step") == step and stage == "timing":
        if status == "oom" and returncode in (0, 1):
            return False
        if (
            status == "ok"
            and returncode == 0
            and "median_ms" in row
            and "peak_mib" in row
        ):
            return True
    raise RuntimeError(
        f"No capacity measurement for {step} at {row['atoms']} atoms: "
        f"worker step={row.get('step')}, stage={stage}, status={status}, exit={returncode}"
    )


def _search(probe, start, resolution):
    lo, hi = 0, start
    while probe(hi, False):
        lo, hi = hi, 2 * hi
    while hi - lo > resolution:
        mid = ((hi + lo) // 16) * 8
        if probe(mid, True):
            lo = mid
        else:
            hi = mid

    return lo or None, hi


def _repeats(atoms):
    cells = atoms // 8
    a = max(
        i
        for i in range(1, round(cells ** (1 / 3)) + 1)
        if i**3 <= cells and cells % i == 0
    )
    b = max(i for i in range(1, isqrt(cells // a) + 1) if (cells // a) % i == 0)

    return a, b, cells // (a * b)


if __name__ == "__main__":
    main()
