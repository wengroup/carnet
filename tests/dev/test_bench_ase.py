"""End-to-end ASE benchmark regression on a small silicon cell."""

import json
import sys

import numpy as np
import torch
from dev.benchmarks import bench_ase, bench_model

from carnet.data import neighbor
from carnet.inference.export import export_potential


def test_md_step_rebuilds_neighbors(tmp_path, monkeypatch):
    """Each timed step evaluates new coordinates at the potential's cutoff."""
    config = bench_model.model_config(1, 1, F=4)
    config["r_cut"] = 4.5
    model = bench_model.build_model("compact", config)
    checkpoint = tmp_path / "si.ckpt"
    torch.save(
        dict(
            hyper_parameters=dict(other_hparams=dict(model=config)),
            state_dict={"model." + k: v for k, v in model.state_dict().items()},
        ),
        checkpoint,
    )
    path = export_potential(
        checkpoint, backend="torch", freeze=False, weights="running"
    )
    calls = []
    original = neighbor.neighbour_list

    def neighbors(*args, **kwargs):
        calls.append((kwargs["positions"].copy(), kwargs["cutoff"]))

        return original(*args, **kwargs)

    monkeypatch.setattr(neighbor, "neighbour_list", neighbors)
    out = tmp_path / "md.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench_ase.py",
            str(path),
            "--device",
            "cpu",
            "--sizes",
            "8",
            "--warmup",
            "1",
            "--steps",
            "2",
            "--out",
            str(out),
        ],
    )
    bench_ase.main()
    record = json.loads(out.read_text())
    assert len(calls) == 4  # Initial forces, one warmup and two measured steps.
    assert all(cutoff == 4.5 for _, cutoff in calls)
    assert not np.array_equal(calls[0][0], calls[-1][0])
    assert record["rebuilds"] == 2
    assert np.isclose(record["ns_per_day"], 86.4 / np.mean(record["samples_ms"]))
