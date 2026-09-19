from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch):
    # Force the deterministic mock provider regardless of the developer's
    # local environment/.env, so these tests never need a real API key.
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    from backend.api.main import app

    return TestClient(app)


def test_health_endpoint(client: TestClient):
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["llm_provider"] == "mock"


def test_analyze_with_sample_dataset_and_mock_llm(client: TestClient):
    response = client.post("/api/analyze", json={"task": "Describe the dataset", "dataset": {"kind": "sample"}})
    assert response.status_code == 200
    body = response.json()

    assert body["task"] == "Describe the dataset"
    assert body["final_answer"]
    assert len(body["observations"]) >= 1
    assert body["observations"][0]["tool_name"] == "data_inspection"
    assert any(e["event_type"] == "TASK_STARTED" for e in body["events"])
    assert any(e["event_type"] == "FINAL_RESULT" for e in body["events"])


def test_analyze_with_csv_text_dataset(client: TestClient):
    csv_text = "a,b\n1,2\n3,4\n"
    response = client.post(
        "/api/analyze", json={"task": "look at this", "dataset": {"kind": "csv_text", "csv_text": csv_text}}
    )
    assert response.status_code == 200
    assert response.json()["dataset_info"]["n_rows"] == 2


def test_analyze_rejects_empty_csv_text(client: TestClient):
    response = client.post(
        "/api/analyze", json={"task": "look at this", "dataset": {"kind": "csv_text", "csv_text": ""}}
    )
    assert response.status_code == 400


def test_analyze_rejects_empty_task(client: TestClient):
    response = client.post("/api/analyze", json={"task": "   ", "dataset": {"kind": "sample"}})
    assert response.status_code == 400


def test_analyze_respects_config_overrides(client: TestClient):
    response = client.post(
        "/api/analyze",
        json={
            "task": "task",
            "dataset": {"kind": "sample"},
            "config": {"verification_enabled": False},
        },
    )
    assert response.status_code == 200
    assert response.json()["verifications"] == []
