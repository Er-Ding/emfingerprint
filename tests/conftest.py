import pytest

from emfingerprint import generate_dataset


@pytest.fixture(scope="session")
def dataset():
    return generate_dataset(seed=7)
