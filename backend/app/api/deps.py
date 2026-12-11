"""FastAPI dependency providers for auth, RBAC, and singleton ML/RAG services."""
from __future__ import annotations

from functools import lru_cache
from typing import Callable

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.core.security import decode_access_token
from backend.app.db.session import get_db
from backend.app.models.user import User
from backend.app.services.ml.classifier import TriageClassifierService
from backend.app.services.ml.encoder import EmbeddingService
from backend.app.services.ml.rag_chain import GroundedRAGService
from backend.app.services.ml.retriever import SimilarityRetriever

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login")


def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: Session = Depends(get_db),
) -> User:
    """Validate JWT bearer token and return the corresponding database user."""
    credentials_error = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = decode_access_token(token)
        user_id = payload.get("sub")
        if not user_id:
            raise credentials_error
    except jwt.PyJWTError as exc:
        raise credentials_error from exc

    user = db.execute(select(User).where(User.id == user_id)).scalar_one_or_none()
    if user is None:
        raise credentials_error
    return user


def require_roles(*allowed_roles: str) -> Callable[[User], User]:
    """Build a FastAPI dependency enforcing that the caller holds an allowed role."""

    def _checker(current_user: User = Depends(get_current_user)) -> User:
        if current_user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permissions for this operation.",
            )
        return current_user

    return _checker


@lru_cache
def get_embedding_service() -> EmbeddingService:
    """Return cached 384-dim embedding service."""
    return EmbeddingService()


@lru_cache
def get_classifier_service() -> TriageClassifierService:
    """Return cached auto-triage classifier service."""
    return TriageClassifierService(models_dir=get_settings().MODELS_DIR)


@lru_cache
def get_retriever() -> SimilarityRetriever:
    """Return cached vector similarity retriever."""
    return SimilarityRetriever(encoder=get_embedding_service())


@lru_cache
def get_rag_service() -> GroundedRAGService:
    """Return cached grounded RAG resolution service."""
    return GroundedRAGService(retriever=get_retriever())
