"""Version 1 API router aggregation."""
from __future__ import annotations

from fastapi import APIRouter

from backend.app.api.v1.endpoints import auth, ml, tickets

api_router = APIRouter()
api_router.include_router(auth.router)
api_router.include_router(tickets.router)
api_router.include_router(ml.router)
