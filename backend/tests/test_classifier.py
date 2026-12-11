"""Tests for ML predict endpoint and artifact-backed classifier service."""
from __future__ import annotations

from fastapi.testclient import TestClient

from backend.tests.conftest import register_and_login


def test_ml_predict_returns_calibrated_probabilities(client: TestClient):
    headers = register_and_login(client, "mluser@example.com")
    resp = client.post(
        "/api/v1/ml/predict",
        headers=headers,
        json={
            "title": "Laptop battery swollen",
            "description": "Workstation lithium battery is swelling and lifting the trackpad.",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["category"] == "Hardware"
    assert data["priority"] == "Critical"
    assert abs(sum(data["category_probabilities"].values()) - 1.0) < 0.01
    assert abs(sum(data["priority_probabilities"].values()) - 1.0) < 0.01
    assert data["inference_ms"] < 250.0
