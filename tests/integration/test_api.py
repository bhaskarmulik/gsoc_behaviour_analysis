import pytest


pytest.importorskip("fastapi")

from fastapi.testclient import TestClient
from gsoc_backend.api.app import app


def test_health_endpoint() -> None:
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
