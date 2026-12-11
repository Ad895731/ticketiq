"""Ticket CRUD and auto-triage orchestration service."""
from __future__ import annotations

from fastapi import HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.models.ticket import Ticket
from backend.app.models.user import User
from backend.app.schemas.ticket import TicketCreate, TicketUpdate
from backend.app.services.ml.classifier import TriageClassifierService
from backend.app.services.ml.encoder import EmbeddingService


def create_ticket(
    db: Session,
    payload: TicketCreate,
    current_user: User,
    classifier: TriageClassifierService,
    encoder: EmbeddingService,
) -> Ticket:
    """Auto-triage category & priority, compute 384-dim embedding, and persist ticket."""
    prediction = classifier.predict(payload.title, payload.description)
    embedding = encoder.embed_ticket(payload.title, payload.description)

    ticket = Ticket(
        title=payload.title.strip(),
        description=payload.description.strip(),
        category=prediction["category"],
        priority=prediction["priority"],
        status="Open",
        created_by_id=str(current_user.id),
        embedding=embedding,
    )
    db.add(ticket)
    db.commit()
    db.refresh(ticket)
    return ticket


def list_tickets(
    db: Session,
    status_filter: str | None = None,
    category: str | None = None,
    priority: str | None = None,
    created_by_id: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[int, list[Ticket]]:
    """Return filtered tickets ordered newest-first alongside total match count."""
    stmt = select(Ticket)
    count_stmt = select(func.count()).select_from(Ticket)

    for col, val in (
        (Ticket.status, status_filter),
        (Ticket.category, category),
        (Ticket.priority, priority),
        (Ticket.created_by_id, created_by_id),
    ):
        if val is not None:
            stmt = stmt.where(col == val)
            count_stmt = count_stmt.where(col == val)

    total = int(db.execute(count_stmt).scalar_one())
    items = (
        db.execute(stmt.order_by(Ticket.created_at.desc()).offset(offset).limit(limit))
        .scalars()
        .all()
    )
    return total, list(items)


def get_ticket_or_404(db: Session, ticket_id: str) -> Ticket:
    """Fetch a ticket by ID or raise HTTP 404."""
    ticket = db.execute(select(Ticket).where(Ticket.id == ticket_id)).scalar_one_or_none()
    if ticket is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ticket {ticket_id} not found.",
        )
    return ticket


def update_ticket(db: Session, ticket_id: str, payload: TicketUpdate) -> Ticket:
    """Apply partial updates to ticket status, labels, assignment, or resolution notes."""
    ticket = get_ticket_or_404(db, ticket_id)
    for field, value in payload.model_dump(exclude_unset=True).items():
        setattr(ticket, field, value)
    db.commit()
    db.refresh(ticket)
    return ticket
