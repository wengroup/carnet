"""Capacity bounds use measured GPU outcomes and preserve the requested atom count."""

import importlib.util
import math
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
