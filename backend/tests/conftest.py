"""Shared Pytest fixtures for TicketIQ FastAPI integration and unit tests."""
from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.app.api.deps import (
    get_classifier_service,
    get_embedding_service,
    get_rag_service,
    get_retriever,
)
from backend.app.db.base import Base
from backend.app.db.session import get_db
from backend.app.main import create_app
from backend.app.services.ml.classifier import TriageClassifierService
from backend.app.services.ml.encoder import EmbeddingService
from backend.app.services.ml.rag_chain import GroundedRAGService
from backend.app.services.ml.retriever import SimilarityRetriever


@pytest.fixture()
def db_session(tmp_path: Path) -> Generator[Session, None, None]:
    """Provide a clean isolated SQLite database per test."""
    db_file = tmp_path / "test_ticketiq.db"
    engine = create_engine(
        f"sqlite:///{db_file}", connect_args={"check_same_thread": False}
    )
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = TestingSession()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)


@pytest.fixture()
def encoder_service() -> EmbeddingService:
    return EmbeddingService(backend="hash")


@pytest.fixture()
def classifier_service(tmp_path: Path) -> TriageClassifierService:
    return TriageClassifierService(models_dir=tmp_path / "empty-models")


@pytest.fixture()
def client(
    db_session: Session,
    encoder_service: EmbeddingService,
    classifier_service: TriageClassifierService,
) -> Generator[TestClient, None, None]:
    """FastAPI TestClient wired with isolated DB and deterministic offline ML services."""
    app = create_app()
    retriever = SimilarityRetriever(encoder=encoder_service)
    rag_service = GroundedRAGService(retriever=retriever, similarity_threshold=0.65)

    def _override_db():
        yield db_session

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_embedding_service] = lambda: encoder_service
    app.dependency_overrides[get_classifier_service] = lambda: classifier_service
    app.dependency_overrides[get_retriever] = lambda: retriever
    app.dependency_overrides[get_rag_service] = lambda: rag_service

    with TestClient(app) as test_client:
        yield test_client


def register_and_login(
    client: TestClient,
    email: str,
    password: str = "StrongPass123!",
    full_name: str = "Test User",
    role: str = "user",
) -> dict[str, str]:
    """Helper to register a user and return Authorization headers."""
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "full_name": full_name, "role": role},
    )
    assert reg.status_code == 201, reg.text
    login = client.post(
        "/api/v1/auth/login",
        data={"username": email, "password": password},
    )
    assert login.status_code == 200, login.text
    token = login.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}
