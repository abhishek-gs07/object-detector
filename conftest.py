import pytest
from src.config import load_config


@pytest.fixture
def cfg():
    return load_config()
