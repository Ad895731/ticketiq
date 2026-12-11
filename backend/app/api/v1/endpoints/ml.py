"""Machine learning triage, vector similarity search, and RAG resolution endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.api.deps import (
    get_classifier_service,
    get_current_user,
    get_rag_service,
    get_retriever,
    require_roles,
)
from backend.app.db.session import get_db
from backend.app.models.user import User
from backend.app.schemas.ml import (
    PredictRequest,
    PredictResponse,
    SimilarRequest,
    SimilarResponse,
    SuggestRequest,
    SuggestResponse,
)
from backend.app.services.ml.classifier import TriageClassifierService
from backend.app.services.ml.rag_chain import GroundedRAGService
from backend.app.services.ml.retriever import SimilarityRetriever
from backend.app.services.ticket_service import get_ticket_or_404

router = APIRouter(prefix="/ml", tags=["ML & RAG"])


@router.post("/predict", response_model=PredictResponse)
def predict_triage(
    payload: PredictRequest,
    _: User = Depends(get_current_user),
    classifier: TriageClassifierService = Depends(get_classifier_service),
):
    """Predict ticket category and priority without persisting a record."""
    return PredictResponse(**classifier.predict(payload.title, payload.description))


@router.post("/similar", response_model=SimilarResponse)
def find_similar_tickets(
    payload: SimilarRequest,
    db: Session = Depends(get_db),
    _: User = Depends(require_roles("agent", "admin")),
    retriever: SimilarityRetriever = Depends(get_retriever),
):
    """Retrieve top-K semantically similar historical tickets (agent/admin only)."""
    results = retriever.search(
        db=db,
        query_text=payload.text,
        limit=payload.limit,
        status_filter=payload.status_filter,
        exclude_ticket_id=payload.exclude_ticket_id,
    )
    return SimilarResponse(query=payload.text, results=results)


@router.post("/suggest", response_model=SuggestResponse)
def suggest_resolution(
    payload: SuggestRequest,
    db: Session = Depends(get_db),
    _: User = Depends(require_roles("agent", "admin")),
    rag_service: GroundedRAGService = Depends(get_rag_service),
):
    """Generate a grounded RAG fix for a ticket from top-3 resolved matches (agent/admin only)."""
    ticket = get_ticket_or_404(db=db, ticket_id=payload.ticket_id)
    return rag_service.suggest_resolution(db=db, ticket=ticket)
