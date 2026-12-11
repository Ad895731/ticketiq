"""TicketIQ FastAPI application factory and health endpoint."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.deps import get_db as _get_db_dep
from backend.app.api.v1.router import api_router
from backend.app.core.config import get_settings
from backend.app.db.base import Base
from backend.app.db.session import engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize metadata tables for lightweight local SQLite runs."""
    if _get_db_dep not in app.dependency_overrides and engine.dialect.name == "sqlite":
        Base.metadata.create_all(bind=engine)
    yield


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    settings = get_settings()
    application = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="AI-powered IT helpdesk triage and grounded RAG resolution API.",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(api_router, prefix="/api/v1")

    @application.get("/health", tags=["Health"])
    def health_check():
        return {"status": "ok", "service": settings.APP_NAME, "version": settings.APP_VERSION}

    return application


app = create_app()
