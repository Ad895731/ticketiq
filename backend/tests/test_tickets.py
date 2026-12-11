"""Ticket CRUD, auto-triage persistence, and RBAC enforcement tests."""
from __future__ import annotations

from fastapi.testclient import TestClient

from backend.tests.conftest import register_and_login


def test_create_list_and_filter_tickets_with_rbac(client: TestClient):
    user_headers = register_and_login(client, "user1@example.com", role="user")
    other_headers = register_and_login(client, "user2@example.com", role="user")
    agent_headers = register_and_login(client, "agent@example.com", role="agent")

    create_resp = client.post(
        "/api/v1/tickets",
        headers=user_headers,
        json={
            "title": "GlobalProtect VPN error 502",
            "description": "GlobalProtect VPN client disconnects immediately with error 502.",
        },
    )
    assert create_resp.status_code == 201
    ticket = create_resp.json()
    assert ticket["category"] == "Network"
    assert ticket["status"] == "Open"
    ticket_id = ticket["id"]

    # Second user cannot read first user's ticket or see it in list
    assert client.get(f"/api/v1/tickets/{ticket_id}", headers=other_headers).status_code == 403
    assert client.get("/api/v1/tickets", headers=other_headers).json()["total"] == 0

    # Standard user cannot patch resolution status
    assert (
        client.patch(
            f"/api/v1/tickets/{ticket_id}",
            headers=user_headers,
            json={"status": "Resolved", "resolution_notes": "Attempted user override"},
        ).status_code
        == 403
    )

    # Agent sees all tickets and can resolve the ticket
    agent_list = client.get("/api/v1/tickets", headers=agent_headers, params={"status": "Open"})
    assert agent_list.status_code == 200
    assert agent_list.json()["total"] == 1

    patch_resp = client.patch(
        f"/api/v1/tickets/{ticket_id}",
        headers=agent_headers,
        json={
            "status": "Resolved",
            "resolution_notes": "Cleared GlobalProtect client cache and renewed VPN certificate.",
        },
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["status"] == "Resolved"
    assert "GlobalProtect" in patch_resp.json()["resolution_notes"]
