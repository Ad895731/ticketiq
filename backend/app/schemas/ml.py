"""Schemas for ML triage prediction, vector similarity search, and RAG suggestions."""
from __future__ import annotations

from pydantic import BaseModel, Field

from backend.app.schemas.ticket import TicketCategory, TicketPriority, TicketStatus


class PredictRequest(BaseModel):
    """Request payload for standalone ticket auto-triage prediction."""

    title: str = Field(min_length=2, max_length=255)
    description: str = Field(min_length=10, max_length=10000)


class PredictResponse(BaseModel):
    """Predicted category, priority, calibrated probabilities, and inference latency."""

    category: TicketCategory
    category_confidence: float
    category_probabilities: dict[str, float]
    priority: TicketPriority
    priority_confidence: float
    priority_probabilities: dict[str, float]
    model_backend: str
    inference_ms: float


class SimilarRequest(BaseModel):
    """Semantic similarity search query against historical tickets."""

    text: str = Field(min_length=5, max_length=10000)
    limit: int = Field(default=3, ge=1, le=20)
    status_filter: TicketStatus | None = "Resolved"
    exclude_ticket_id: str | None = None


class SimilarTicketItem(BaseModel):
    """Single similar historical ticket match with cosine similarity score."""

    id: str
    title: str
    description: str
    category: TicketCategory
    status: TicketStatus
    resolution_notes: str | None = None
    similarity_score: float


class SimilarResponse(BaseModel):
    """Vector similarity search response."""

    query: str
    results: list[SimilarTicketItem]


class SuggestRequest(BaseModel):
    """Request payload to generate a grounded RAG fix for an existing ticket."""

    ticket_id: str


class SuggestSourceItem(BaseModel):
    """Historical resolved ticket cited as grounding evidence."""

    ticket_id: str
    title: str
    similarity_score: float


class StructuredResolution(BaseModel):
    """Strict structured output expected from the RAG resolution generator."""

    suggested_fix: str
    sources: list[str]
    confidence_note: str


class SuggestResponse(BaseModel):
    """RAG suggestion response returned to the support agent dashboard."""

    ticket_id: str
    grounded: bool
    suggested_fix: str
    sources: list[SuggestSourceItem]
    confidence_note: str
