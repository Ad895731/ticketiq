"""Tests for vector similarity search, RAG grounding threshold, and mocked Gemini chain."""
from __future__ import annotations

from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from backend.app.api.deps import get_rag_service
from backend.app.models.ticket import Ticket
from backend.app.schemas.ml import StructuredResolution
from backend.app.services.ml.encoder import EmbeddingService
from backend.app.services.ml.rag_chain import ESCALATION_MESSAGE, GroundedRAGService
from backend.app.services.ml.retriever import SimilarityRetriever
from backend.tests.conftest import register_and_login


def _seed_resolved_ticket(
    client: TestClient,
    agent_headers: dict[str, str],
    title: str,
    description: str,
    resolution_notes: str,
) -> str:
    created = client.post(
        "/api/v1/tickets",
        headers=agent_headers,
        json={"title": title, "description": description},
    ).json()
    patched = client.patch(
        f"/api/v1/tickets/{created['id']}",
        headers=agent_headers,
        json={"status": "Resolved", "resolution_notes": resolution_notes},
    )
    assert patched.status_code == 200
    return created["id"]


def test_similar_and_suggest_rbac_blocks_standard_user(client: TestClient):
    user_headers = register_and_login(client, "std@example.com", role="user")
    ticket = client.post(
        "/api/v1/tickets",
        headers=user_headers,
        json={
            "title": "Outlook crashes on launch",
            "description": "Microsoft Outlook crashes after Windows update KB5031.",
        },
    ).json()

    assert (
        client.post(
            "/api/v1/ml/similar",
            headers=user_headers,
            json={"text": "Outlook crashes after update", "limit": 3},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/v1/ml/suggest",
            headers=user_headers,
            json={"ticket_id": ticket["id"]},
        ).status_code
        == 403
    )


def test_rag_halts_and_escalates_when_below_similarity_threshold(
    db_session: Session,
    encoder_service: EmbeddingService,
):
    retriever = SimilarityRetriever(encoder=encoder_service)
    mock_llm = MagicMock()
    rag = GroundedRAGService(retriever=retriever, similarity_threshold=0.65, llm_invoker=mock_llm)

    # Seed an unrelated resolved ticket
    resolved = Ticket(
        title="Printer paper jam on floor 2",
        description="LaserJet printer feeder tray jammed with legal paper.",
        category="Hardware",
        priority="Low",
        status="Resolved",
        created_by_id="00000000-0000-0000-0000-000000000001",
        resolution_notes="Cleared roller path and replaced pickup pad.",
        embedding=encoder_service.embed_ticket(
            "Printer paper jam on floor 2",
            "LaserJet printer feeder tray jammed with legal paper.",
        ),
    )
    query_ticket = Ticket(
        title="Okta MFA token rejected",
        description="Authenticator code fails repeatedly on corporate SSO portal.",
        category="Access",
        priority="High",
        status="Open",
        created_by_id="00000000-0000-0000-0000-000000000001",
        embedding=encoder_service.embed_ticket(
            "Okta MFA token rejected",
            "Authenticator code fails repeatedly on corporate SSO portal.",
        ),
    )
    db_session.add_all([resolved, query_ticket])
    db_session.commit()

    response = rag.suggest_resolution(db_session, query_ticket)
    assert response.grounded is False
    assert response.suggested_fix == ESCALATION_MESSAGE
    assert response.sources == []
    mock_llm.assert_not_called()


def test_similar_and_suggest_with_mocked_llm_endpoint(
    client: TestClient,
    encoder_service: EmbeddingService,
):
    agent_headers = register_and_login(client, "agent2@example.com", role="agent")
    hist_id = _seed_resolved_ticket(
        client,
        agent_headers,
        title="Outlook crashes on launch",
        description="Microsoft Outlook terminates unexpectedly after Windows patch update.",
        resolution_notes="Run Quick Repair on Microsoft 365 and recreate the OST profile.",
    )

    new_ticket = client.post(
        "/api/v1/tickets",
        headers=agent_headers,
        json={
            "title": "Outlook crashes on launch",
            "description": "Microsoft Outlook terminates unexpectedly after Windows patch update.",
        },
    ).json()

    sim_resp = client.post(
        "/api/v1/ml/similar",
        headers=agent_headers,
        json={
            "text": "Microsoft Outlook terminates unexpectedly after Windows patch update",
            "limit": 3,
            "status_filter": "Resolved",
        },
    )
    assert sim_resp.status_code == 200
    results = sim_resp.json()["results"]
    assert len(results) == 1
    assert results[0]["id"] == hist_id
    assert results[0]["similarity_score"] >= 0.65

    # Wire mocked LLM invoker via FastAPI dependency override
    mock_llm = MagicMock(
        return_value=StructuredResolution(
            suggested_fix="1. Run Microsoft 365 Quick Repair.\n2. Recreate the OST mail profile.",
            sources=[hist_id],
            confidence_note="Grounded in 1 identical resolved incident.",
        )
    )
    retriever = SimilarityRetriever(encoder=encoder_service)
    client.app.dependency_overrides[get_rag_service] = lambda: GroundedRAGService(
        retriever=retriever,
        similarity_threshold=0.65,
        llm_invoker=mock_llm,
    )

    suggest_resp = client.post(
        "/api/v1/ml/suggest",
        headers=agent_headers,
        json={"ticket_id": new_ticket["id"]},
    )
    assert suggest_resp.status_code == 200
    body = suggest_resp.json()
    assert body["grounded"] is True
    assert "Quick Repair" in body["suggested_fix"]
    assert len(body["sources"]) == 1
    assert body["sources"][0]["ticket_id"] == hist_id
    mock_llm.assert_called_once()
