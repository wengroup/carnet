"""Opt-in file cache for tests that construct full-storage tensor products."""

import functools

import pytest
import torch


@pytest.fixture(scope="module")
def legacy_couplings():
    # carnet.legacy.product reloads its coupling file for every TP it builds
    # (about 0.7 s each); load it once per dtype in tests
    from carnet.legacy import product

    base = product._TensorProductBase
    original = base.__dict__["_get_H_tensor_and_rule"]
    load = functools.cache(lambda cls, dtype: original.__func__(cls))
    base._get_H_tensor_and_rule = classmethod(
        lambda cls: load(cls, torch.get_default_dtype())
    )
    yield
    base._get_H_tensor_and_rule = original
