"""Ticket CRUD and auto-triage endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from backend.app.api.deps import (
    get_classifier_service,
    get_current_user,
    get_embedding_service,
    require_roles,
)
from backend.app.db.session import get_db
from backend.app.models.user import User
from backend.app.schemas.ticket import (
    TicketCategory,
    TicketCreate,
    TicketListResponse,
    TicketPriority,
    TicketRead,
    TicketStatus,
    TicketUpdate,
)
from backend.app.services import ticket_service
from backend.app.services.ml.classifier import TriageClassifierService
from backend.app.services.ml.encoder import EmbeddingService

router = APIRouter(prefix="/tickets", tags=["Tickets"])


@router.post("", response_model=TicketRead, status_code=status.HTTP_201_CREATED)
def create_ticket(
    payload: TicketCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    classifier: TriageClassifierService = Depends(get_classifier_service),
    encoder: EmbeddingService = Depends(get_embedding_service),
):
    """Create a ticket with automatic ML category/priority triage and vector embedding."""
    return ticket_service.create_ticket(
        db=db,
        payload=payload,
        current_user=current_user,
        classifier=classifier,
        encoder=encoder,
    )


@router.get("", response_model=TicketListResponse)
def list_tickets(
    status_filter: TicketStatus | None = Query(default=None, alias="status"),
    category: TicketCategory | None = Query(default=None),
    priority: TicketPriority | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """List tickets; standard users see their own tickets, agents/admins see all."""
    owner_filter = str(current_user.id) if current_user.role == "user" else None
    total, items = ticket_service.list_tickets(
        db=db,
        status_filter=status_filter,
        category=category,
        priority=priority,
        created_by_id=owner_filter,
        limit=limit,
        offset=offset,
    )
    return TicketListResponse(total=total, items=items)


@router.get("/{ticket_id}", response_model=TicketRead)
def get_ticket(
    ticket_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Retrieve a single ticket by ID (owners, agents, and admins only)."""
    ticket = ticket_service.get_ticket_or_404(db=db, ticket_id=ticket_id)
    if current_user.role == "user" and str(ticket.created_by_id) != str(current_user.id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You may only view tickets you created.",
        )
    return ticket


@router.patch("/{ticket_id}", response_model=TicketRead)
def update_ticket(
    ticket_id: str,
    payload: TicketUpdate,
    db: Session = Depends(get_db),
    _: User = Depends(require_roles("agent", "admin")),
):
    """Update ticket status, classification, assignee, or resolution notes (agent/admin)."""
    return ticket_service.update_ticket(db=db, ticket_id=ticket_id, payload=payload)
