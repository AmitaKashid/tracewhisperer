from __future__ import annotations

from fastapi.testclient import TestClient

from tracewhisperer.api.main import app
from tracewhisperer.domain.enums import FailureCategory


def test_health() -> None:
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"


def test_list_runs() -> None:
    client = TestClient(app)
    response = client.get("/runs")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_ask_missing_run_returns_404() -> None:
    client = TestClient(app)
    response = client.post("/ask", json={"run_id": "missing", "question": "Why latency?"})
    assert response.status_code == 404
