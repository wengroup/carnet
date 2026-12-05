"""Screen shared-weight gradient schedules on captured nonmagnetic model work.

Run on a CUDA worker. Candidates retain generated arithmetic and are checked
against same-input float64 PyTorch before timing. This is operator screening;
selected schedules still require derivative acceptance and whole-model trials.
"""

import argparse
import importlib
import json
import math
import statistics
from dataclasses import asdict, replace
from pathlib import Path

import torch
from dev.benchmarks.profiling.replay_kernels import _capture, _time
from natto.ops import TileLangSchedule, TritonSchedule
from natto.ops.fused import TorchBackend


def main():
    """Validate and time a bounded set of shared-gradient schedules."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--L", type=int, choices=(2, 3), required=True)
    parser.add_argument("--backend", choices=("triton", "tilelang"), required=True)
    parser.add_argument("--system", default="si:1024")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    selection_path = args.out.with_suffix(".selection.json")
    for path in (args.out, selection_path):
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}; choose a new --out path"
            )
    torch.set_num_threads(2)
    torch.manual_seed(0)
    cases = _capture(args.L, "w", system_name=args.system, shared=True)
    module = importlib.import_module(f"natto.ops.{args.backend}.kernels")
    schedules = _schedules(args.backend)
    totals = [0.0] * len(schedules)
    for index, case in enumerate(cases):
        op, inputs = case["op"], case["tensors"]
        reference = TorchBackend(chunk=2**20).contract(
            op, "w", {name: value.double() for name, value in inputs.items()}
        )
        for candidate, schedule in enumerate(schedules):

            def launch():
                return module.contract(op, "w", inputs, schedule=schedule)

            actual = launch().double()
            if not torch.isfinite(actual).all() or not torch.isfinite(reference).all():
                raise RuntimeError("Nonfinite shared-gradient output")
            error = actual - reference
            peak = error.abs().max().item() / max(reference.abs().max().item(), 1e-30)
            relative = error.norm().item() / max(reference.norm().item(), 1e-30)
            if not all(math.isfinite(x) and x <= 5e-6 for x in (peak, relative)):
                raise RuntimeError(
                    f"Shared-gradient reference failure: {peak}, {relative}"
                )
            samples = _time(launch)
            median = statistics.median(samples)
            totals[candidate] += median * case["calls"]
            record = dict(
                case=index,
                L=args.L,
                backend=args.backend,
                system=args.system,
                events=op.num_events,
                fingerprint=op.table.fingerprint,
                calls=case["calls"],
                candidate=candidate,
                schedule=asdict(schedule),
                median_ms=median,
                samples_ms=samples,
                relative_peak=peak,
                relative_l2=relative,
            )
            with args.out.open("a") as file:
                file.write(json.dumps(record) + "\n")
    best = min(range(len(totals)), key=totals.__getitem__)
    result = dict(
        status="passed",
        backend=args.backend,
        L=args.L,
        weighted_ms=totals,
        best=best,
        schedule=asdict(schedules[best]),
    )
    selection_path.write_text(json.dumps(result) + "\n")
    print(json.dumps(result))


def _schedules(backend):
    if backend == "triton":
        base = TritonSchedule(contraction="generated", atomic_order="relaxed")
        candidates = [
            base,
            replace(base, shared_events=32),
            replace(base, shared_events=32, block_f=16),
            replace(base, shared_events=32, block_f=64),
            replace(base, shared_events=32, num_warps=2),
        ]
    else:
        base = TileLangSchedule(
            contraction="generated", weight_layout="channel_contiguous"
        )
        candidates = [
            base,
            replace(base, shared_events=16),
            replace(base, shared_events=64),
            replace(base, shared_events=16, threads=64),
        ]
    # Separate accumulation from work partition; do not change arithmetic.
    candidates.append(replace(candidates[1], weight_reduction="two_stage"))

    return candidates


if __name__ == "__main__":
    main()
