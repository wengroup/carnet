"""Major-stage profiles for the compact and full CarNet benchmark models.

Use through ``bench_model.py --profile``. Profiles are collected separately from timing runs. Forward module scopes and
derivative/optimizer phases report inclusive CPU time and net device allocation.
GPU execution time is reported only for CUDA activities, because CPU scopes can
miss asynchronous work launched by derivatives. Net allocation is distinct
from peak live memory, which the benchmark measures for the complete workload.
"""

import json
from bisect import bisect_right
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


def profile_step(model, run, device, trace_path=None):
    """Profile one warmed workload with major forward-stage scopes.

    Args:
        model: Full or compact CarNet model used by the benchmark.
        run: Callable performing one complete inference or training step.
        device: Execution device.
        trace_path: Optional Chrome trace destination for offline timeline analysis.

    Returns:
        CPU scope records with inclusive host timing and signed net allocated
        memory, plus CUDA activity durations and their sum. Summed CUDA activity
        durations exclude host idle gaps and are not wall-clock time.
        Scopes may nest and their durations must not be summed. The extra step
        advances the optimizer for a training workload.
    """
    handles = []
    scopes = {}
    names = {
        "radial_module",
        "harmonics",
        "polyadics_module",
        "atomic_moment",
        "hyper_moment",
        "readout",
        "zbl",
    }

    def enter(module, args):
        scope = torch.profiler.record_function(scopes[module])
        scope.__enter__()
        active[module] = scope

    def leave(module, args, output):
        active.pop(module).__exit__(None, None, None)

    active = {}
    for name, module in model.named_modules():
        if name.rsplit(".", 1)[-1] in names:
            scopes[module] = "stage/" + name
            handles.append(module.register_forward_pre_hook(enter))
            handles.append(module.register_forward_hook(leave, always_call=True))
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    try:
        with torch.profiler.profile(
            activities=activities, profile_memory=True
        ) as profile:
            run()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        if trace_path is not None:
            trace_path = Path(trace_path)
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            profile.export_chrome_trace(str(trace_path))
        # CUDA annotation ranges overlap kernels and must not enter the total.
        kernels = [
            event
            for event in profile.key_averages()
            if event.device_type == torch.autograd.DeviceType.CUDA
            and not event.is_user_annotation
        ]
        records = [
            dict(
                stage=event.key,
                calls=event.count,
                cpu_ms=event.cpu_time_total / 1000,
                device_memory_net_mib=event.device_memory_usage / 2**20,
            )
            for event in profile.key_averages()
            if event.device_type == torch.autograd.DeviceType.CPU
            and event.key.startswith(("stage/", "phase/", "tp/"))
        ]
        records.extend(
            dict(
                stage="kernel/" + event.key,
                calls=event.count,
                device_ms=event.device_time_total / 1000,
            )
            for event in kernels
        )
        records.extend(_contraction_records(profile, trace_path))
        records.append(
            dict(
                stage="device/total_activity",
                device_ms=sum(event.device_time_total / 1000 for event in kernels),
            )
        )

        return records
    finally:
        for handle in handles:
            handle.remove()


def _contraction_records(profile, trace_path=None):
    """Attribute GPU work using launch correlation, including direct driver calls."""
    if not any(event.name.startswith("tp/") for event in profile.events()):
        return []
    # FunctionEvent.kernels omits direct Triton driver launches in some PyTorch
    # versions. The exported trace retains their CUPTI correlation identifiers.
    if trace_path is not None:
        return _attribute_contractions(
            json.loads(Path(trace_path).read_text())["traceEvents"]
        )
    with TemporaryDirectory(prefix="carnet-profile-") as directory:
        path = Path(directory) / "trace.json"
        profile.export_chrome_trace(str(path))
        events = json.loads(path.read_text())["traceEvents"]

    return _attribute_contractions(events)


def _attribute_contractions(events):
    groups, threads, launches = {}, {}, {}
    for event in events:
        if event.get("ph") != "X":
            continue
        category, name = event.get("cat"), event.get("name", "")
        if category == "user_annotation" and name.startswith("tp/"):
            threads.setdefault((event["pid"], event["tid"]), []).append(event)
            group = groups.setdefault(
                name,
                dict(
                    stage="contraction/" + name[3:],
                    calls=0,
                    device_ms=0.0,
                    direct_kernel_calls=0,
                    direct_kernel_ms=0.0,
                ),
            )
            group["calls"] += 1
        elif category in ("cuda_driver", "cuda_runtime"):
            correlation = event.get("args", {}).get("correlation")
            if correlation is not None:
                launches[correlation] = event
    for key, scopes in threads.items():
        scopes.sort(key=lambda event: event["ts"])
        threads[key] = ([event["ts"] for event in scopes], scopes)
    for event in events:
        if event.get("ph") != "X" or event.get("cat") not in (
            "kernel",
            "gpu_memcpy",
            "gpu_memset",
        ):
            continue
        direct = event.get("name") == "_contract_kernel"
        launch = launches.get(event.get("args", {}).get("correlation"))
        group = None
        if launch is not None:
            starts, scopes = threads.get((launch["pid"], launch["tid"]), ([], []))
            index = bisect_right(starts, launch["ts"]) - 1
            if index >= 0:
                scope = scopes[index]
                if launch["ts"] < scope["ts"] + scope["dur"]:
                    group = groups[scope["name"]]
        if group is None:
            if direct:
                raise RuntimeError(
                    "A direct TP kernel has no correlated contraction scope"
                )
            continue
        duration = event["dur"] / 1000
        group["device_ms"] += duration
        if direct:
            group["direct_kernel_calls"] += 1
            group["direct_kernel_ms"] += duration

    return list(groups.values())
