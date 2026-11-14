"""Major-stage profiles for the compact and full CarNet benchmark models.

Use through ``bench.py --profile``. Profiles are collected separately from timing runs. Forward module scopes and
derivative/optimizer phases report inclusive CPU time and net device allocation.
GPU execution time is reported only for CUDA activities, because CPU scopes can
miss asynchronous work launched by derivatives. Net allocation is distinct
from peak live memory, which the benchmark measures for the complete workload.
"""

import torch


def profile_step(model, run, device):
    """Profile one warmed workload with major forward-stage scopes.

    Args:
        model: Full or compact CarNet model used by the benchmark.
        run: Callable performing one complete inference or training step.
        device: Execution device.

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
        # CUDA annotation ranges overlap kernels and must not enter the total.
        kernels = [
            event
            for event in profile.key_averages()
            if event.device_type == torch.autograd.DeviceType.CUDA
            and not event.key.startswith(("stage/", "phase/", "tp/"))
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
