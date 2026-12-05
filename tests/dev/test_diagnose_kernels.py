"""Diagnostic equivalence must fail closed before accepting timing variants."""

import importlib.util
from pathlib import Path

import pytest
import torch


@pytest.fixture
def diagnostic(monkeypatch):
    directory = Path(__file__).resolve().parents[2] / "dev" / "benchmarks"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location(
        "compact_diagnostic", directory / "profiling/replay_kernels.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("baseline_bad", [False, True])
def test_equivalence_rejects_nonfinite_output(diagnostic, value, baseline_bad):
    actual, baseline = torch.ones(2), torch.ones(2)
    (baseline if baseline_bad else actual)[0] = value
    with pytest.raises(RuntimeError):
        diagnostic._check_equivalence(actual, baseline, "variant")


def test_equivalence_rejects_overflow_and_preserves_tolerance(diagnostic):
    limit = torch.finfo(torch.float32).max
    # Both inputs are finite, but their float32 difference overflows.
    with pytest.raises(RuntimeError):
        diagnostic._check_equivalence(
            torch.tensor([limit]), torch.tensor([-limit]), "overflow"
        )
    baseline = torch.ones(2)
    with pytest.raises(RuntimeError):
        diagnostic._check_equivalence(baseline + 1e-4, baseline, "different")
    assert diagnostic._check_equivalence(baseline, baseline, "equal") == 0
    error = diagnostic._check_equivalence(baseline + 1e-6, baseline, "close")
    assert 0 < error <= 5e-6
