"""Regression checks for execution profile selection."""

import warnings
from types import SimpleNamespace

import pytest
import torch
from natto.ops import FixedGPUProfile, TritonSchedule, gpu, gpu_execution

from carnet.backends.profiles import (
    execution_settings,
    read_execution_profile,
    warn_if_untuned,
)
from carnet.model.ip import PotentialBase


def test_explicit_schedule_overrides_model_preset():
    settings = execution_settings("triton", "no_parity")
    op = SimpleNamespace(_execution=None)

    def channel_tile():
        return gpu._selected_schedule("triton", op, "g", {}).block_f

    model = SimpleNamespace(
        backbone=channel_tile,
        kernel_profile=FixedGPUProfile("triton", **settings["kernel_profile"]),
    )
    default_tile = settings["kernel_profile"]["base"]["block_f"]
    assert PotentialBase._backbone_features(model) == default_tile
    with gpu_execution(triton=TritonSchedule(block_f=16)):
        assert PotentialBase._backbone_features(model) == 16
    assert PotentialBase._backbone_features(model) == default_tile


def test_internal_profile_is_not_a_backend():
    with pytest.raises(ValueError, match="Unknown backend"):
        execution_settings("triton-freeze-rtx5090", "no_parity")


def test_frozen_profile_selection_and_device_warning(monkeypatch):
    profile = read_execution_profile("triton", frozen=True)
    assert "first_layer_tile" in profile["noncollinear"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "NVIDIA A100")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_if_untuned("triton", "cpu")
        warn_if_untuned("triton", "cuda:1")
        warn_if_untuned("triton", "cuda:1")
    assert len(caught) == 1
    assert "NVIDIA A100" in str(caught[0].message)
