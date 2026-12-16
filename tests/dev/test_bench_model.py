import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.usefixtures("float64_default")


SCRIPT = Path(__file__).resolve().parents[2] / "dev" / "benchmarks" / "bench_model.py"
_spec = importlib.util.spec_from_file_location("compact_bench", SCRIPT)
bench = importlib.util.module_from_spec(_spec)
with pytest.MonkeyPatch.context() as patch:
    patch.syspath_prepend(str(SCRIPT.parent))
    _spec.loader.exec_module(bench)


def git(repo, *args):
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
    )


def test_source_state(tmp_path):
    repo = tmp_path / "repo"
    package = repo / "pkg"
    package.mkdir(parents=True)
    (package / "mod.py").write_text("a = 1\n")
    (repo / ".gitignore").write_text("*.log\n")
    git(repo, "init", "-b", "work")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "first")

    clean = bench.source_state(package)
    assert clean["branch"] == "work"
    assert len(clean["head"]) == 40
    assert not clean["dirty"]

    # outside the package, and ignored inside it, are not the code of the package
    (repo / "notes.txt").write_text("x")
    (package / "run.log").write_text("x")
    assert bench.source_state(package) == clean

    (package / "mod.py").write_text("a = 2\n")
    one = bench.source_state(package)
    assert one["dirty"]
    assert one["head"] == clean["head"]
    assert one["diff_sha256"] != clean["diff_sha256"]

    (package / "mod.py").write_text("a = 3\n")
    two = bench.source_state(package)
    assert two["diff_sha256"] != one["diff_sha256"]

    # an untracked file counts, and so does its content
    (package / "new.py").write_text("b = 1\n")
    three = bench.source_state(package)
    assert three["diff_sha256"] != two["diff_sha256"]
    (package / "new.py").write_text("b = 2\n")
    assert bench.source_state(package)["diff_sha256"] != three["diff_sha256"]


def test_source_state_outside_git(tmp_path):
    state = bench.source_state(tmp_path)
    assert state["head"] is None
    assert state["dirty"] is None


def test_record(tmp_path):
    system = "si:8"
    out = tmp_path / "records.jsonl"
    status = bench.main(
        f"--system {system} --F 4 --L 1 --layers 1 --steps energy --warmup 0 --repeats 1 "
        f"--device cpu --threads 2 --out {out}".split()
    )
    assert status == 0
    record = json.loads(out.read_text())
    assert record["status"] == "ok"
    assert len(record["samples_ms"]) == 1
    assert record["setup_ms"] > 0
    for package in ("carnet", "natto"):
        assert {"path", "version", "head", "branch", "dirty", "diff_sha256"} <= set(
            record["env"][package]
        )
    # the benchmark script is part of what ran
    assert record["env"]["benchmark"]["path"] == str(SCRIPT.parent)
    # a default of the model that the workload does not set
    assert record["config"]["F"] == 4
    assert "residual" in record["config"]
    assert record["system_spec"]["name"] == system
    assert record["measurement"]["threads"] == 2
    assert record["measurement"]["compile"] is False


TINY = "--system si:8 --F 4 --L 1 --layers 1 --warmup 0 --repeats 1 --device cpu"


def test_failed_step_exits_nonzero(tmp_path):
    # the real process status, with the record of the failure still written
    out = tmp_path / "records.jsonl"
    done = subprocess.run(
        [sys.executable, str(SCRIPT), *TINY.split()]
        + ["--steps", "energy,bogus", "--threads", "2", "--out", str(out)],
        capture_output=True,
        text=True,
    )
    assert done.returncode != 0
    assert "bogus" in done.stderr
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert records[0]["status"] == "ok"
    assert records[1]["status"].startswith("error")


def test_failed_setup_is_recorded(tmp_path, monkeypatch):
    # out of memory in the strategy check, which builds a second model: every step
    # is still recorded, with the failure

    def out_of_memory(*args):
        raise torch.OutOfMemoryError("injected")

    monkeypatch.setattr(bench, "strategy_check", out_of_memory)
    out = tmp_path / "records.jsonl"
    status = bench.main(f"{TINY} --steps energy,forces --out {out}".split())
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert status == 1
    assert [(r["step"], r["status"], r["stage"]) for r in records] == [
        ("energy", "oom", "setup"),
        ("forces", "oom", "setup"),
    ]


def test_reference_oom_still_times_the_candidate(tmp_path, monkeypatch):
    # capacity: only the dense reference does not fit; the candidate is timed and
    # its records say that agreement was not checked

    def reference_out_of_memory(*args):
        raise bench.ReferenceOutOfMemory("injected")

    monkeypatch.setattr(bench, "strategy_check", reference_out_of_memory)
    out = tmp_path / "records.jsonl"
    argv = f"{TINY} --edge-strategy shared --steps energy --out {out}"
    assert bench.main(argv.split()) == 0
    record = json.loads(out.read_text())
    assert record["status"] == "ok"
    assert record["strategy_error"] is None
    assert record["reference_check"] == "skipped: dense reference out of memory"


def test_unsupported_step_is_recorded_and_passes(tmp_path, monkeypatch):

    def no_double_backward():
        raise RuntimeError("torch.compile does not support double backward")

    # stands in for compile: only the classification of the outcome is under test
    monkeypatch.setattr(bench.torch, "compile", lambda model: model)
    monkeypatch.setattr(bench, "make_step", lambda *args, **kwargs: no_double_backward)
    out = tmp_path / "records.jsonl"
    status = bench.main(f"{TINY} --compile --steps train --out {out}".split())
    assert status == 0
    record = json.loads(out.read_text())
    assert record["status"] == "unsupported"
    assert "double backward" in record["reason"]


@pytest.mark.parametrize(
    "tolerance, strategies, expected",
    [
        # the requested strategies are the ones checked and recorded
        (None, ("so2_reference", "shared"), 0),
        (0.0, ("dense", "dense"), 1),
        # an unknown strategy fails the check instead of falling back to dense
        (None, ("bogus", "dense"), 1),
    ],
)
def test_check_status(tmp_path, monkeypatch, tolerance, strategies, expected):
    if tolerance is not None:
        monkeypatch.setattr(
            bench, "TOLERANCES", {"float64": tolerance, "float32": tolerance}
        )
    out = tmp_path / "records.jsonl"
    edge, atom = strategies
    argv = f"{TINY} --check --edge-strategy {edge} --atom-strategy {atom} --out {out}"
    assert bench.main(argv.split()) == expected
    record = json.loads(out.read_text())
    assert (record["edge_strategy"], record["atom_strategy"]) == strategies
    assert ("check" in record) == (edge != "bogus")


@pytest.mark.parametrize("error", [1.0, float("nan"), float("inf")])
def test_strategy_disagreement_prevents_timing(tmp_path, monkeypatch, error):
    """An incorrect candidate cannot produce successful performance records."""
    monkeypatch.setattr(bench, "strategy_check", lambda *args: error)

    def unexpected_timing(*args):
        pytest.fail("a failed reference check must prevent timing")

    monkeypatch.setattr(bench, "time_step", unexpected_timing)
    out = tmp_path / "records.jsonl"
    status = bench.main(f"{TINY} --steps energy,train --out {out}".split())
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert status == 1
    assert len(records) == 2
    assert all(r["stage"] == "setup" for r in records)
    assert all("strategy agreement failed" in r["status"] for r in records)
    assert all(r["reference_check"] == "failed" for r in records)


def test_md_step_rebuilds_neighbors(monkeypatch):
    """The full-step workload includes moving geometry and neighbor construction."""
    import matscipy.neighbours

    system = bench.build_system("si:8")
    calls = []
    cutoffs = []
    original = matscipy.neighbours.neighbour_list

    def neighbors(*args, **kwargs):
        calls.append(args[1].positions.copy())
        cutoffs.append(args[2])

        return original(*args, **kwargs)

    monkeypatch.setattr(matscipy.neighbours, "neighbour_list", neighbors)

    class PairEnergy(torch.nn.Module):
        def forward(self, vec, *args):
            return vec.square().sum().reshape(1), None

    run = bench.make_step(PairEnergy(), system, "md", r_cut=5.0)
    assert torch.isfinite(torch.tensor(run()))
    assert torch.isfinite(torch.tensor(run()))
    assert len(calls) >= 3
    assert set(cutoffs) == {5.0}
    assert not (calls[0] == calls[-1]).all()


def test_profile_only_excludes_timing(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))

    def unexpected_timing(*args, **kwargs):
        raise AssertionError("profile-only execution must not collect timings")

    monkeypatch.setattr(bench, "time_step", unexpected_timing)
    out = tmp_path / "profile.jsonl"
    status = bench.main(
        [*TINY.split(), "--steps", "forces,train", "--profile", "--out", str(out)]
    )
    assert status == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert {row["step"] for row in rows} == {"forces", "train"}
    for row in rows:
        assert row["status"] == "ok"
        assert "profile_error" not in row
        assert "samples_ms" not in row
        assert row["measurement"]["mode"] == "profile"
        scopes = [e for e in row["profile"] if e["stage"].startswith("stage/")]
        assert scopes
        assert all("device_ms" not in scope for scope in scopes)


@pytest.mark.parametrize("steps", [("forces", "train"), ("md",)])
def test_sweep_profiles_after_all_timing_trials(tmp_path, monkeypatch, steps):
    spec = importlib.util.spec_from_file_location(
        "compact_sweep", SCRIPT.with_name("sweep.py")
    )
    sweep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sweep)
    calls = []

    def execute(command, **kwargs):
        profiling = "--profile" in command
        calls.append(profiling)
        output = Path(command[command.index("--out") + 1])
        rows = [
            dict(
                step=step,
                status="ok",
                **({"profile": []} if profiling else {"median_ms": 10}),
            )
            for step in command[command.index("--steps") + 1].split(",")
        ]
        output.write_text("".join(json.dumps(row) + "\n" for row in rows))

        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(sweep.subprocess, "run", execute)
    assert (
        sweep.main(
            [
                "--task-index",
                "0",
                "--implementations",
                "dense",
                "triton",
                "--trials",
                "2",
                "--steps",
                *steps,
                "--profile",
                "--out",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert calls == [False, False, False, False, True, True]
    summary = [
        json.loads(line)
        for line in (tmp_path / "task-000/summary.jsonl").read_text().splitlines()
    ]
    assert all(row["successful_trials"] == 2 for row in summary)
    assert {row["step"] for row in summary} == set(steps)


def test_profile_failure_exits_nonzero(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from profiling import stages as profiling

    def failed_profile(*args, **kwargs):
        raise RuntimeError("profiler unavailable")

    monkeypatch.setattr(profiling, "profile_step", failed_profile)
    out = tmp_path / "profile.jsonl"
    status = bench.main(
        [*TINY.split(), "--steps", "forces", "--profile", "--out", str(out)]
    )
    assert status == 1
    record = json.loads(out.read_text())
    assert record["status"].startswith("error:")
    assert "profile_error" in record
    assert "samples_ms" not in record


@pytest.mark.parametrize("layers", [2, 3])
def test_benchmark_initial_parameters_match(layers):
    config = bench.model_config(2, layers, F=4)
    torch.manual_seed(0)
    full = bench._build_benchmark_model("full", config, config)
    torch.manual_seed(0)
    compact = bench._build_benchmark_model("compact", config, config)
    assert bench._parameter_digest(full) == bench._parameter_digest(compact)


def test_cached_inputs_survive_training_step(tmp_path):
    config = bench.model_config(2, 2, F=4)
    cache = bench.BenchmarkCache(tmp_path, {})
    torch.manual_seed(0)
    first = bench._build_benchmark_model("compact", config, config, cache)
    digest = bench._parameter_digest(first)
    graph, pairs = cache.graph(
        {"name": "si:8"}, lambda: bench.build_system("si:8"), True
    )
    graph["reciprocal"] = pairs
    expected = bench.evaluate(first, graph, create_graph=False)
    bench.make_step(
        first, graph, "train", torch.optim.AdamW(first.parameters()), r_cut=5.0
    )()
    assert bench._parameter_digest(first) != digest

    def unexpected_rebuild():
        pytest.fail("Expected to reuse the original benchmark inputs")

    restored = cache.model(
        config, 0, unexpected_rebuild, lambda: bench.build_model("compact", config)
    )
    inputs, pairs = cache.graph({"name": "si:8"}, unexpected_rebuild, True)
    inputs["reciprocal"] = pairs
    assert bench._parameter_digest(restored) == digest
    torch.testing.assert_close(
        bench.evaluate(restored, inputs, create_graph=False), expected, atol=0, rtol=0
    )


def test_profile_excludes_cuda_annotation_ranges(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import torch
    from profiling import stages as profiling

    events = [
        SimpleNamespace(
            key=name,
            device_type=torch.autograd.DeviceType.CUDA,
            is_user_annotation=annotation,
            count=1,
            device_time_total=duration,
        )
        for name, annotation, duration in (
            ("actual_kernel", False, 1000),
            ("optimizer_range", True, 2000),
        )
    ]
    profile = MagicMock()
    profile.__enter__.return_value.key_averages.return_value = events
    monkeypatch.setattr(torch.profiler, "profile", lambda **kwargs: profile)
    records = profiling.profile_step(
        torch.nn.Identity(), lambda: None, torch.device("cpu")
    )
    assert records == [
        dict(stage="kernel/actual_kernel", calls=1, device_ms=1.0),
        dict(stage="device/total_activity", device_ms=1.0),
    ]


def test_tp_attribution_uses_launch_correlation_and_thread():
    from profiling import stages as profiling

    scopes = [
        dict(
            ph="X",
            cat="user_annotation",
            name=f"tp/{slot}",
            pid=1,
            tid=thread,
            ts=10,
            dur=10,
        )
        for slot, thread in (("x/indexed", 7), ("w/shared", 8))
    ]
    launches = [
        dict(
            ph="X",
            cat="cuda_driver",
            name="cuLaunchKernelEx",
            pid=1,
            tid=thread,
            ts=12,
            dur=1,
            args={"correlation": correlation},
        )
        for thread, correlation in ((7, 101), (8, 102))
    ]
    # GPU execution is after both CPU scopes and arrives in reverse order.
    kernels = [
        dict(
            ph="X",
            cat="kernel",
            name="_contract_kernel",
            pid=0,
            tid=1,
            ts=100,
            dur=duration,
            args={"correlation": correlation},
        )
        for correlation, duration in ((102, 2000), (101, 1000))
    ]
    result = profiling._attribute_contractions([*kernels, *scopes, *launches])
    assert {r["stage"]: r["direct_kernel_ms"] for r in result} == {
        "contraction/x/indexed": 1.0,
        "contraction/w/shared": 2.0,
    }
    assert sum(r["direct_kernel_calls"] for r in result) == 2
    with pytest.raises(RuntimeError):
        profiling._attribute_contractions([*scopes, *kernels])


@pytest.mark.parametrize("atoms, repeats", [(512, (4, 4, 4)), (1024, (4, 4, 8))])
def test_benchmark_supercell_sizes(atoms, repeats):
    """Requested sizes preserve density, composition and periodic neighbors."""
    system = bench.build_system(f"si:{atoms}")
    assert system["pos"].shape == (atoms, 3)
    assert system["num_atoms"].item() == atoms
    numbers, counts = torch.unique(system["atomic_number"], return_counts=True)
    assert numbers.tolist() == [14]
    assert counts.tolist() == [atoms]
    expected = torch.tensor(repeats, dtype=system["cell"].dtype) * bench.SI_LATTICE_A
    torch.testing.assert_close(system["cell"], torch.diag(expected))
    assert torch.linalg.det(system["cell"]) > 0
    assert system["edge_idx"].shape == (2, atoms * 28)
    i, j = system["edge_idx"]
    vectors = system["pos"][j] - system["pos"][i] + system["shifts"] @ system["cell"]
    distances = vectors.norm(dim=1)
    assert distances.min() > 2.0
    assert distances.max() < 5.0


def test_timeline_counts_overlapping_gpu_activity_once(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "timeline", SCRIPT.parent / "profiling/summarize_trace.py"
    )
    timeline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(timeline)

    events = [
        dict(ph="X", cat="kernel", name="work", ts=start, dur=duration)
        for start, duration in ((100, 100), (150, 100), (300, 50))
    ]
    # An annotation is not GPU work and must not fill the idle gap.
    events.append(
        dict(ph="X", cat="user_annotation", name="annotation", ts=0, dur=1000)
    )
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(dict(traceEvents=events)))
    result = timeline.summarize(path)
    assert result["span_ms"] == pytest.approx(0.25)
    assert result["busy_ms"] == pytest.approx(0.20)
    assert result["gap_ms"] == pytest.approx(0.05)
    assert result["activity_sum_ms"] == pytest.approx(0.25)


@pytest.mark.parametrize("existing", ["records", "selection"])
def test_shared_weight_screen_rejects_existing_outputs(tmp_path, monkeypatch, existing):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location(
        "shared_weights", SCRIPT.parent / "profiling/screen_weight_gradients.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = tmp_path / "screen.jsonl"
    selection = output.with_suffix(".selection.json")
    path = output if existing == "records" else selection
    path.write_text('{"status": "passed"}\n')
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    def unexpected_capture(*args, **kwargs):
        pytest.fail("Existing outputs must be rejected before GPU capture")

    monkeypatch.setattr(module, "_capture", unexpected_capture)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "screen_weight_gradients.py",
            "--L",
            "2",
            "--backend",
            "triton",
            "--out",
            str(output),
        ],
    )
    with pytest.raises(FileExistsError):
        module.main()
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_capacity_supercell_matches_registered_geometry():
    registered = bench.build_system("si:1024")
    explicit = bench.build_system("si:4x4x8")
    for key in registered:
        torch.testing.assert_close(explicit[key], registered[key])
    with pytest.raises(ValueError):
        bench.build_system("nacl:1024")


@pytest.mark.parametrize(
    ("mode", "system_name"), [("reciprocal", "si:1x1x1"), ("directed", "si:8")]
)
def test_check_uses_selected_radial_rows(monkeypatch, mode, system_name):
    observed = []
    evaluate = bench.evaluate

    def observe(model, system, **kwargs):
        if model.__class__.__module__ == "carnet.model.ip":
            rows = system.get("reciprocal")
            observed.append(
                len(rows.representative_edge)
                if rows is not None
                else system["edge_idx"].shape[1]
            )

        return evaluate(model, system, **kwargs)

    monkeypatch.setattr(bench, "evaluate", observe)
    status = bench.main(
        [
            "--check",
            "--system",
            system_name,
            "--layers",
            "1",
            "--F",
            "4",
            "--L",
            "1",
            "--device",
            "cpu",
            "--radial-sharing",
            mode,
        ]
    )
    assert status == 0
    edges = [
        bench.build_system("si:8", strained=strained)["edge_idx"].shape[1]
        for strained in (False, True)
    ]
    assert observed == [n // 2 if mode == "reciprocal" else n for n in edges] * 2


def test_iron_benchmark_geometry():
    graph = bench.build_system("fe:1024")
    assert graph["pos"].shape == (1024, 3)
    assert (graph["atomic_number"] == 26).all()
    assert (graph["atom_type"] == 25).all()
    assert torch.bincount(graph["edge_idx"][0]).eq(58).all()
    assert torch.linalg.det(graph["cell"]).item() / 1024 == pytest.approx(2.87**3 / 2)


def test_handle_failure_requires_memory_pressure(monkeypatch):
    error = RuntimeError("CUBLAS_STATUS_ALLOC_FAILED")
    device = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (2**20, 32 * 2**30))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 29 * 2**30)
    assert bench._allocation_failure(error, {}, "timing", device)
    assert not bench._allocation_failure(error, {}, "setup", device)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 2**30)
    assert not bench._allocation_failure(error, {}, "timing", device)


def test_perturbed_iron_passes_force_comparison(tmp_path):
    out = tmp_path / "forces.jsonl"
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        status = bench.main(
            [
                "--system",
                "fe:1024",
                "--F",
                "8",
                "--layers",
                "2",
                "--device",
                "cpu",
                "--steps",
                "forces",
                "--warmup",
                "0",
                "--repeats",
                "1",
                "--out",
                str(out),
            ]
        )
    finally:
        torch.set_default_dtype(previous)
    row = json.loads(out.read_text())
    assert status == 0 and row["reference_check"] == "passed"
    assert row["strategy_error"] < bench.TOLERANCES["float32"]


def test_iron_perturbations_are_reproducible(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    import bench_magnetic

    graph = bench.build_system("fe:1024")
    assert torch.equal(graph["pos"], bench.build_system("fe:8x8x8")["pos"])
    moments = torch.from_numpy(bench_magnetic._iron_moments(1024, 0))
    assert torch.equal(moments, torch.from_numpy(bench_magnetic._iron_moments(1024, 0)))
    lengths = moments.norm(dim=1)
    assert 2.1 <= lengths.min() < 2.2 < lengths.max() <= 2.3
