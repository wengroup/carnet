import pytest

from tests.legacy.helpers import get_NT


@pytest.fixture(autouse=True, scope="module")
def use_legacy_couplings(legacy_couplings):
    """Reuse the full-storage coupling tables within each legacy test module."""


@pytest.fixture(scope="session")
def NT0():
    return get_NT(0)


@pytest.fixture(scope="session")
def NT1():
    return get_NT(1)


@pytest.fixture(scope="session")
def NT2():
    return get_NT(2)


@pytest.fixture(scope="session")
def NT3():
    return get_NT(3)


@pytest.fixture(scope="session")
def NT4():
    return get_NT(4)
