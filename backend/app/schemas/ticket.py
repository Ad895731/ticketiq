"""Ticket CRUD and triage Pydantic schemas."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

TicketCategory = Literal["Hardware", "Software", "Network", "Access"]
TicketPriority = Literal["Low", "Medium", "High", "Critical"]
TicketStatus = Literal["Open", "In_Progress", "Resolved", "Closed"]


class TicketCreate(BaseModel):
    """Incoming support ticket submission payload."""

    title: str = Field(min_length=3, max_length=255)
    description: str = Field(min_length=10, max_length=10000)


class TicketUpdate(BaseModel):
    """Agent/admin ticket update payload."""

    status: TicketStatus | None = None
    category: TicketCategory | None = None
    priority: TicketPriority | None = None
    assigned_to_id: str | None = None
    resolution_notes: str | None = Field(default=None, max_length=10000)


class TicketRead(BaseModel):
    """Ticket details serialized for API consumers."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    description: str
    category: TicketCategory
    priority: TicketPriority
    status: TicketStatus
    created_by_id: str
    assigned_to_id: str | None = None
    resolution_notes: str | None = None
    created_at: datetime
    updated_at: datetime


class TicketListResponse(BaseModel):
    """Paginated ticket listing payload."""

    total: int
    items: list[TicketRead]
