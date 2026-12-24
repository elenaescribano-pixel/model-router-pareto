from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.settings import Settings
from evals.dataset import load_tasks
from evals.runner import replay
from router.classifier import train_router
from router.engine import Benchmark

ALLOWED_ORIGIN = "http://dashboard.test"


@pytest.fixture(scope="session")
def benchmark() -> Benchmark:
    return Benchmark(load_tasks(), replay(), "qwen2.5-1.5b-local", train_router())


@pytest.fixture
def client() -> Iterator[TestClient]:
    settings = Settings(_env_file=None, database_url="sqlite://", cors_origins=[ALLOWED_ORIGIN])
    with TestClient(create_app(settings)) as test_client:
        yield test_client
