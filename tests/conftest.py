import pytest

from demand import registry
from demand.data import load


@pytest.fixture(scope="session")
def frame():
    return load()


@pytest.fixture
def client(tmp_path):
    return registry.connect(f"sqlite:///{tmp_path / 'mlflow.db'}")
