"""Summarize GPU activity and launch-correlated scopes in saved Chrome traces.

Run with trace paths; JSONL is written to stdout. Gaps are intervals without
recorded GPU activity, not hardware occupancy measurements. Profiled timelines
include instrumentation overhead and must not replace unprofiled benchmarks.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def summarize(path):
    """Read one trace and summarize its GPU timeline.

    Args:
        path: Path to a Chrome JSON trace exported by the benchmark profiler.

    Returns:
        Activity durations, timeline gaps and correlated stage/kernel totals in ms.

    Raises:
        ValueError: If no GPU activities were captured.
    """
    events = json.loads(Path(path).read_text())["traceEvents"]
    activities = [
        e
        for e in events
        if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
    ]
    if not activities:
        raise ValueError(f"No GPU activities in {path}")
    launches = {}
    scopes = defaultdict(list)
    for event in events:
        if event.get("ph") != "X":
            continue
        if event.get("cat") in ("cuda_driver", "cuda_runtime"):
            key = event.get("args", {}).get("correlation")
            if key is not None:
                launches[key] = event
        elif event.get("cat") == "user_annotation" and event.get("name", "").startswith(
            ("stage/", "phase/", "tp/")
        ):
            scopes[event["pid"], event["tid"]].append(event)
    phase_scopes = [
        s
        for values in scopes.values()
        for s in values
        if s["name"].startswith("phase/")
    ]
    kernels, owners, phases = (
        defaultdict(lambda: [0, 0.0]),
        defaultdict(float),
        defaultdict(float),
    )
    intervals = sorted((e["ts"], e["ts"] + e["dur"]) for e in activities)
    end = intervals[0][0]
    busy = 0.0
    gaps = []
    for start, stop in intervals:
        if start > end:
            gaps.append(start - end)
        busy += max(0, stop - max(start, end))
        end = max(end, stop)
    for event in activities:
        name = event["name"]
        duration = event["dur"] / 1000
        kernels[name][0] += 1
        kernels[name][1] += duration
        launch = launches.get(event.get("args", {}).get("correlation"))
        matched = []
        if launch is not None:
            matched = [
                s
                for s in scopes[launch["pid"], launch["tid"]]
                if s["ts"] <= launch["ts"] < s["ts"] + s["dur"]
            ]
        # Autograd may launch on worker threads while the enclosing phase is
        # recorded on the main thread. One benchmark step runs at a time.
        phase = next(
            (
                s["name"]
                for s in phase_scopes
                if launch is not None and s["ts"] <= launch["ts"] < s["ts"] + s["dur"]
            ),
            "forward/other",
        )
        owner = min(matched, key=lambda s: s["dur"])["name"] if matched else phase
        owners[owner] += duration
        phases[phase] += duration
    # Lower bound on gaps before the host even enters the next activity's
    # launch API. Missing correlations contribute zero, not an inferred delay.
    previous_end = intervals[0][0]
    prelaunch_gap = 0.0
    for event in sorted(activities, key=lambda e: e["ts"]):
        launch = launches.get(event.get("args", {}).get("correlation"))
        if launch is not None and event["ts"] > previous_end:
            prelaunch_gap += max(0, min(event["ts"], launch["ts"]) - previous_end)
        previous_end = max(previous_end, event["ts"] + event["dur"])
    span = end - intervals[0][0]

    return dict(
        trace=str(path),
        activity_count=len(activities),
        span_ms=span / 1000,
        busy_ms=busy / 1000,
        gap_ms=(span - busy) / 1000,
        prelaunch_gap_ms=prelaunch_gap / 1000,
        gap_percent=100 * (span - busy) / span,
        largest_gap_ms=max(gaps, default=0) / 1000,
        activity_sum_ms=sum(e["dur"] for e in activities) / 1000,
        owners_ms=dict(sorted(owners.items(), key=lambda x: -x[1])),
        phases_ms=dict(phases),
        kernels=[
            dict(name=k, calls=v[0], ms=v[1])
            for k, v in sorted(kernels.items(), key=lambda x: -x[1][1])
        ],
    )


def main():
    """Print one JSON record per input trace."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.traces:
        print(json.dumps(summarize(path)))


if __name__ == "__main__":
    main()
