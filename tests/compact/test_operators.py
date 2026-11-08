import pytest
import torch

from carnet.compact import operators


@pytest.mark.parametrize(
    "get",
    [
        lambda: operators.coupling(2, 2, 2),
        lambda: operators.harmonic(2)[0],
        lambda: operators.metric(2),
        lambda: operators.lift(2),
        lambda: operators.selection(2),
    ],
)
def test_cached_arrays_are_read_only(get):
    array = get()
    before = array.copy()
    with pytest.raises(ValueError):
        array[(0,) * array.ndim] = 7.0
    assert get() is array
    assert (array == before).all()


def test_exact_buffer_owns_its_source():
    source = torch.tensor([1.0, 2.0], dtype=torch.float64)
    module = operators.ExactBuffers()
    module.register_exact("c", source)
    source[0] = 7.0
    assert module.double().c[0] == 1.0
