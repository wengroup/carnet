"""Capacity bounds use measured GPU outcomes and preserve the requested atom count."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[2] / "dev/benchmarks/capacity.py"
spec = importlib.util.spec_from_file_location("capacity", path)
capacity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capacity)


def test_measured_capacity_bracket():
    attempts = []

    def measure(n, refine):
        assert 8 * math.prod(capacity._repeats(n)) == n
        attempts.append((n, refine))
        return n <= 7500

    lo, hi = capacity._search(measure, 256, 256)
    assert [n for n, refine in attempts if not refine] == [
        256,
        512,
        1024,
        2048,
        4096,
        8192,
    ]
    assert lo <= 7500 < hi and hi - lo <= 256
    assert (lo, True) in attempts and (hi, True) in attempts


@pytest.mark.parametrize(
    ("record", "code"),
    [
        (dict(step="forces", stage="setup", status="oom"), 1),
        (dict(step="tune", stage="timing", status="ok"), 0),
        (dict(step="forces", stage="timing", status="ok"), 0),
    ],
)
def test_unmeasured_records_cannot_set_bounds(record, code):
    with pytest.raises(RuntimeError):
        capacity._measured_success(dict(record, atoms=256), "forces", code)


def test_first_oom_stops_without_smaller_cells():
    attempts = []

    def fail(n, short):
        attempts.append((n, short))

        return False

    result = capacity._confirmed_search(fail, 1024, 256, 8)
    assert attempts == [(1024, False)]
    assert result["largest_timed_success"] is None
    assert result["smallest_oom"] == 1024


def test_short_success_can_fail_longer_confirmation():
    def probe(n, short):
        return n <= (7168 if short else 5120)

    result = capacity._confirmed_search(probe, 1024, 1024, 2)
    assert result["largest_success"] == 7168
    assert result["largest_timed_success"] == 5120
    assert result["smallest_timed_oom"] == 6144


def test_resume_fe_after_interruption_and_conflicting_confirmation(
    tmp_path, monkeypatch
):
    out = tmp_path / "run.jsonl"
    argv = [
        "capacity.py",
        "--mode",
        "noncollinear",
        "--structure",
        "fe",
        "--step",
        "forces",
        "--out",
        str(out),
    ]
    calls = []

    def run(pool, cmd, confirmation):
        system = cmd[cmd.index("--system") + 1]
        n = 2 * math.prod(map(int, system[3:].split("x")))
        calls.append((n, confirmation))
        if len(calls) == 2:
            raise InterruptedError
        row = dict(step="forces", system=system, atoms=n, edges=n * 58)
        first_confirmation = confirmation and calls.count((n, True)) == 1
        if n == 1024 and not first_confirmation:
            row.update(
                status="ok", stage="timing", median_ms=1, peak_mib=1, samples_ms=[1] * 8
            )
        else:
            row.update(status="oom", stage="validation")
        Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(row))

        return int(row["status"] == "oom")

    monkeypatch.setattr(capacity, "_run_point", run)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(InterruptedError):
        capacity.main()
    monkeypatch.setattr(sys, "argv", argv + ["--resume"])
    with pytest.raises(RuntimeError, match="disagrees"):
        capacity.main()
    assert calls == [(1024, False), (2048, False), (2048, False), (1024, True)]
    assert not json.loads(out.read_text().splitlines()[-1])["accepted"]

    capacity.main()
    assert calls[4:] == [(1024, True)]
    assert json.loads(out.read_text().splitlines()[-1])["largest_timed_success"] == 1024
    monkeypatch.setattr(sys, "argv", argv + ["--resume", "--", "--layers", "3"])
    with pytest.raises(SystemExit):
        capacity.main()
