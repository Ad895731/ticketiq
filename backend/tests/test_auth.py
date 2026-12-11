"""Authentication, JWT validation, and RBAC tests."""
from __future__ import annotations

from fastapi.testclient import TestClient

from backend.tests.conftest import register_and_login


def test_health_endpoint(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_register_login_and_me(client: TestClient):
    headers = register_and_login(client, "alice@example.com", full_name="Alice", role="user")
    me = client.get("/api/v1/auth/me", headers=headers)
    assert me.status_code == 200
    body = me.json()
    assert body["email"] == "alice@example.com"
    assert body["role"] == "user"
    assert "hashed_password" not in body


def test_duplicate_email_rejected(client: TestClient):
    register_and_login(client, "dup@example.com")
    resp = client.post(
        "/api/v1/auth/register",
        json={
            "email": "dup@example.com",
            "password": "Password123!",
            "full_name": "Duplicate",
            "role": "user",
        },
    )
    assert resp.status_code == 409


def test_wrong_password_unauthorized(client: TestClient):
    register_and_login(client, "bob@example.com", password="CorrectPassword1!")
    resp = client.post(
        "/api/v1/auth/login",
        data={"username": "bob@example.com", "password": "WrongPassword9!"},
    )
    assert resp.status_code == 401


def test_unauthenticated_access_blocked(client: TestClient):
    resp = client.get("/api/v1/tickets")
    assert resp.status_code == 401
