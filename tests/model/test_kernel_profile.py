"""Regression checks for execution preset selection."""

from types import SimpleNamespace

import pytest
from natto.ops import FixedGPUProfile, TritonSchedule, gpu, gpu_execution

from carnet.model.ip import PotentialBase
from carnet.training.presets import execution_settings


def test_explicit_schedule_overrides_model_preset():
    settings = execution_settings("rtx5090-triton", "no_parity")
    op = SimpleNamespace(_execution=None)

    def channel_tile():
        return gpu._selected_schedule("triton", op, "g", {}).block_f

    model = SimpleNamespace(
        backbone=channel_tile,
        kernel_profile=FixedGPUProfile("triton", **settings["kernel_profile"]),
    )
    assert PotentialBase._backbone_features(model) == 64
    with gpu_execution(triton=TritonSchedule(block_f=16)):
        assert PotentialBase._backbone_features(model) == 16
    assert PotentialBase._backbone_features(model) == 64


def test_frozen_preset_requires_frozen_loader():
    with pytest.raises(ValueError, match="load_potential_frozen"):
        execution_settings("rtx5090-triton-frozen", "no_parity")
