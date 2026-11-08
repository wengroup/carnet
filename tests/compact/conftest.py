import pytest
import torch


@pytest.fixture(autouse=True)
def _float64_default():
    # set per test, not at import, so the default does not leak to the rest of the suite
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)
