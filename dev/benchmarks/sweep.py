"""Reproducible model benchmark matrix using isolated serial subprocesses.

Each task is one system/model configuration. Implementations and independent
trials run serially. Each trial records warmups and individual timings through
bench_model.py. Optional profiles run in separate subprocesses after all timing trials.
Invoke --list to inspect the task matrix before submission.
"""

import argparse
import itertools
import json
import statistics
import subprocess
import sys
from pathlib import Path


def main(argv=None):
    """Run one matrix task and summarize repeat variability and capacity results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--matrix",
        choices=("development", "full"),
        default="development",
        help="Select workloads; explicit axis options override this selection.",
    )
    parser.add_argument("--systems", nargs="+")
    parser.add_argument("--L", nargs="+", type=int, default=[2, 3])
    parser.add_argument("--layers", nargs="+", type=int)
    parser.add_argument("--channels", nargs="+", type=int)
    parser.add_argument(
        "--implementations",
        nargs="+",
        choices=["full", "dense", "triton", "tilelang"],
        default=["full", "dense", "triton"],
    )
    parser.add_argument("--task-index", type=int)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--trials", type=int)
    parser.add_argument("--preset", choices=("quick", "detailed"), default="quick")
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=["forces", "train", "md"],
        default=["forces", "train"],
    )
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)
    full = args.matrix == "full"
    args.systems = args.systems or ["si:1024"]
    args.layers = args.layers or ([2, 3] if full else [2])
    args.channels = args.channels or ([64, 128, 256] if full else [128])
    if args.trials is None:
        args.trials = 1 if args.preset == "quick" else 3
    matrix = [
        dict(system=system, L=rank, layers=depth, channels=width)
        for system, rank, depth, width in itertools.product(
            args.systems, args.L, args.layers, args.channels
        )
    ]
    if args.list:
        print(json.dumps(matrix, indent=2))

        return 0
    if args.task_index is None or not 0 <= args.task_index < len(matrix):
        parser.error("task-index must identify a row in --list")
    if (
        args.trials < 1
        or (args.repeats is not None and args.repeats < 1)
        or (args.warmup is not None and args.warmup < 0)
    ):
        parser.error("trials/repeats must be positive and warmup nonnegative")
    case = matrix[args.task_index]
    folder = args.out / f"task-{args.task_index:03d}"
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "config.json").write_text(
        json.dumps(dict(case=case, protocol=vars(args)), indent=2, default=str) + "\n"
    )
    records = []
    profile_commands = []
    failed = False
    for trial in range(args.trials):
        # Rotate execution order to reduce systematic order/thermal bias.
        order = (
            args.implementations[trial % len(args.implementations) :]
            + args.implementations[: trial % len(args.implementations)]
        )
        for implementation in order:
            output = folder / f"{implementation}-trial-{trial}.jsonl"
            command = [
                sys.executable,
                str(Path(__file__).with_name("bench_model.py")),
                "--model",
                "full" if implementation == "full" else "compact",
                "--cache-dir",
                str(args.out / ".bench-cache"),
                "--system",
                case["system"],
                "--L",
                str(case["L"]),
                "--layers",
                str(case["layers"]),
                "--F",
                str(case["channels"]),
                "--steps",
                ",".join(args.steps),
                "--device",
                args.device,
                "--threads",
                str(args.threads),
                "--preset",
                args.preset,
                "--out",
                str(output),
            ]
            for option in ("warmup", "repeats"):
                value = getattr(args, option)
                if value is not None:
                    command.extend([f"--{option}", str(value)])
            if implementation in ("triton", "tilelang"):
                command += [
                    "--edge-strategy",
                    "fused",
                    "--atom-strategy",
                    "fused",
                    "--backend",
                    implementation,
                ]
            if args.profile and trial == 0:
                profile_output = folder / f"{implementation}-profile.jsonl"
                profile_command = command.copy()
                profile_command[profile_command.index("--out") + 1] = str(
                    profile_output
                )
                profile_commands.append(
                    (profile_command + ["--profile"], profile_output)
                )
            with output.with_suffix(".log").open("w") as log:
                done = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            rows = (
                [json.loads(line) for line in output.read_text().splitlines()]
                if output.exists()
                else []
            )
            if not rows or (
                done.returncode and any(row["status"] != "oom" for row in rows)
            ):
                failed = True
            records.extend(
                dict(row, implementation=implementation, trial=trial) for row in rows
            )
    summary = []
    for implementation, step in itertools.product(args.implementations, args.steps):
        selected = [
            r
            for r in records
            if r["implementation"] == implementation and r["step"] == step
        ]
        times = [r["median_ms"] for r in selected if r["status"] == "ok"]
        item = dict(
            implementation=implementation,
            step=step,
            statuses=[r["status"] for r in selected],
            successful_trials=len(times),
        )
        if times:
            item.update(
                median_ms=statistics.median(times),
                trial_medians_ms=times,
                trial_stdev_ms=statistics.stdev(times) if len(times) > 1 else None,
                peak_mib=max(
                    (r.get("peak_mib", 0) for r in selected if r["status"] == "ok"),
                    default=0,
                )
                if args.device.startswith("cuda")
                else None,
            )
        summary.append(item)
    (folder / "summary.jsonl").write_text(
        "".join(json.dumps(item) + "\n" for item in summary)
    )
    # Profiles never enter timing trials or their aggregate summaries.
    for command, output in profile_commands:
        with output.with_suffix(".log").open("w") as log:
            done = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        rows = (
            [json.loads(line) for line in output.read_text().splitlines()]
            if output.exists()
            else []
        )
        if (
            done.returncode
            or not rows
            or any(row["status"] != "ok" or "profile_error" in row for row in rows)
        ):
            failed = True
    print(json.dumps(summary, indent=2))

    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
