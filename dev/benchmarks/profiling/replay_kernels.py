"""Replay real CarNet contractions for timing and Nsight Compute diagnostics.

Use on a CUDA worker. Capture uses the direct Triton model, then replays the
requested unchanged backend kernel. Nsight profiling starts only after warmup;
use ncu --profile-from-start off to exclude model setup and compilation.
"""

import argparse
import copy
import importlib
import json
import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from dev.benchmarks import bench_model
from natto.ops import TileLangSchedule, TritonSchedule
from natto.ops.fused import Rows, Slot


def main():
    """Capture, screen and profile a representative expensive contraction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--L", type=int, choices=(2, 3), required=True)
    parser.add_argument("--backend", choices=("triton", "tilelang"), required=True)
    parser.add_argument("--slot", choices=("g", "x", "w"), required=True)
    parser.add_argument("--contraction", choices=("direct", "generated"), required=True)
    parser.add_argument(
        "--atomic-order", choices=("acq_rel", "relaxed"), default="acq_rel"
    )
    parser.add_argument(
        "--weight-layout", choices=("default", "channel_contiguous"), default="default"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    cases = _capture(args.L, args.slot)
    module = importlib.import_module(f"natto.ops.{args.backend}.kernels")
    cls = TritonSchedule if args.backend == "triton" else TileLangSchedule
    if args.backend != "triton" and args.atomic_order != "acq_rel":
        parser.error("atomic-order experiments apply only to Triton")
    if args.backend != "tilelang" and args.weight_layout != "default":
        parser.error("weight-layout experiments apply only to TileLang")
    options = (
        {"atomic_order": args.atomic_order}
        if args.backend == "triton"
        else {"weight_layout": args.weight_layout}
    )
    schedule = cls(contraction=args.contraction, **options)
    records = []
    for case in cases:
        op, tensors = case["op"], case["tensors"]

        def launch():
            return module.contract(op, args.slot, tensors, schedule=schedule)

        samples = _time(launch)
        record = dict(
            backend=args.backend,
            L=args.L,
            slot=args.slot,
            contraction=args.contraction,
            atomic_order=args.atomic_order,
            weight_layout=args.weight_layout,
            output_stride=list(launch().stride()),
            fingerprint=op.table.fingerprint,
            calls_per_training_step=case["calls"],
            terms=len(op.table),
            sizes=op.table.sizes,
            events=op.num_events,
            inputs={
                s: dict(shape=list(t.shape), stride=list(t.stride()))
                for s, t in tensors.items()
            },
            median_ms=sorted(samples)[len(samples) // 2],
            samples_ms=samples,
        )
        records.append(record)
    # Screen using real shapes and execution counts, not an arbitrary toy tensor.
    selected = max(
        range(len(cases)), key=lambda i: records[i]["median_ms"] * cases[i]["calls"]
    )
    records[selected]["selected_for_counters"] = True
    op, tensors = cases[selected]["op"], cases[selected]["tensors"]
    chosen = records[selected]

    def replay(current_op=op, values=tensors, settings=schedule):
        return module.contract(current_op, args.slot, values, schedule=settings)

    baseline = replay()
    # Logical tensors are unchanged. Only input storage is made channel-contiguous.
    packed = {
        name: value.transpose(1, 2).contiguous().transpose(1, 2)
        if value.ndim == 3
        else value
        for name, value in tensors.items()
    }
    variants = [("channel_contiguous_inputs", op, packed, schedule)]
    if args.slot in ("g", "x"):
        # Separate destinations retain atomic instructions but eliminate collisions.
        # This increases the output footprint; report it as a controlled diagnostic,
        # not as a production implementation or a pure contention measurement.
        unique = copy.copy(op)
        unique.slots = dict(op.slots)
        unique.slots[args.slot] = Slot(
            torch.arange(op.num_events, device="cuda"), op.num_events
        )
        store = copy.copy(unique)
        store.slots = dict(unique.slots)
        store.slots[args.slot] = Slot(Rows.IDENTITY, op.num_events)
        variants.extend(
            [
                ("unique_destinations_atomic", unique, tensors, schedule),
                ("unique_destinations_store", store, tensors, schedule),
            ]
        )
    if args.backend == "tilelang":
        variants.extend(
            [
                ("events8", op, tensors, replace(schedule, block_e=8)),
                ("channels64", op, tensors, replace(schedule, block_f=64)),
                (
                    "events8_channels64",
                    op,
                    tensors,
                    replace(schedule, block_e=8, block_f=64),
                ),
            ]
        )
    chosen["variants"] = []
    for name, current_op, values, settings in variants:
        actual = replay(current_op, values, settings)
        if name.startswith("unique_destinations"):
            reduced = torch.zeros_like(baseline)
            reduced.index_add_(0, op.slots[args.slot].rows, actual)
            actual = reduced
        relative_peak = _check_equivalence(actual, baseline, name)
        times = _time(lambda: replay(current_op, values, settings))
        chosen["variants"].append(
            dict(
                name=name,
                samples_ms=times,
                median_ms=sorted(times)[len(times) // 2],
                relative_peak=relative_peak,
            )
        )
    chosen["resources"] = _resources(args.backend, replay, args.out)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in records))
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    print(json.dumps(records[selected]))


def _check_equivalence(actual, baseline, name):
    """Reject nonfinite outputs and errors before accepting a timing variant."""
    if not torch.isfinite(baseline).all() or not torch.isfinite(actual).all():
        raise RuntimeError(f"Diagnostic equivalence failed: {name}: nonfinite output")
    relative_peak = (actual - baseline).abs().max().item() / max(
        baseline.abs().max().item(), 1e-30
    )
    if not math.isfinite(relative_peak) or relative_peak > 5e-6:
        raise RuntimeError(f"Diagnostic equivalence failed: {name}: {relative_peak}")

    return relative_peak


def _time(launch):
    for _ in range(5):
        launch()
    torch.cuda.synchronize()
    samples = []
    for _ in range(20):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        launch()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))

    return samples


def _resources(backend, launch, path):
    captured = []
    if backend == "triton":
        from triton.runtime.jit import JITFunction

        original = JITFunction.run

        def record(self, *args, **kwargs):
            compiled = original(self, *args, **kwargs)
            captured.append(compiled)

            return compiled

        with patch.object(JITFunction, "run", record):
            launch()
        records = []
        for i, compiled in enumerate(captured):
            filename = path.with_suffix(f".kernel{i}.ptx")
            filename.write_text(compiled.asm["ptx"])
            records.append(
                dict(
                    registers=compiled.n_regs,
                    spills=compiled.n_spills,
                    shared_bytes=compiled.metadata.shared,
                    warps=compiled.metadata.num_warps,
                    source=str(filename),
                )
            )

        return records

    from tilelang.jit.kernel import JITKernel

    original = JITKernel.__call__

    def record(self, *args, **kwargs):
        captured.append(self)

        return original(self, *args, **kwargs)

    with patch.object(JITKernel, "__call__", record):
        launch()
    records = []
    for i, compiled in enumerate(captured):
        filename = path.with_suffix(f".kernel{i}.cu")
        filename.write_text(compiled.get_kernel_source())
        records.append(
            dict(
                source=str(filename), library=getattr(compiled.adapter, "libpath", None)
            )
        )

    return records


def _capture(rank, slot, *, system_name="si:1024", shared=False):
    from natto.ops import triton as kernels

    config = bench_model.model_config(rank, 2, 128)
    config.update(edge_strategy="fused", atom_strategy="fused", backend="triton")
    model = bench_model.build_model("compact", config).cuda().float()
    system = {
        key: value.cuda().float() if value.is_floating_point() else value.cuda()
        for key, value in bench_model.build_system(
            system_name, config["r_cut"], 0
        ).items()
    }
    cases = {}
    original = kernels.contract

    def record(op, out, tensors, **kwargs):
        rows = op.slots[out].rows
        eligible = (
            out == slot
            and op.num_events
            == (len(system["pos"]) if shared else system["edge_idx"].shape[1])
            and (
                isinstance(rows, torch.Tensor)
                if slot in ("g", "x")
                else rows is (Rows.SINGLE if shared else Rows.IDENTITY)
            )
        )
        if eligible:
            key = (
                op.table.fingerprint,
                tuple(
                    (s, tuple(t.shape), tuple(t.stride())) for s, t in tensors.items()
                ),
            )
            if key not in cases:
                cases[key] = dict(
                    op=op, tensors={s: t.detach() for s, t in tensors.items()}, calls=0
                )
            cases[key]["calls"] += 1

        return original(op, out, tensors, **kwargs)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    with patch.object(kernels, "contract", record):
        bench_model.make_step(
            model, system, "train", optimizer, r_cut=config["r_cut"]
        )()
    if not cases:
        raise RuntimeError("No matching model contractions were captured")

    return list(cases.values())


if __name__ == "__main__":
    main()
