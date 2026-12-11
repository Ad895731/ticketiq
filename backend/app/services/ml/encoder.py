"""Embedding service delegating to the shared 384-dim TicketIQ encoder."""
from __future__ import annotations

from ml.embedder import EmbeddingEncoder
from ml.preprocess import combine_ticket_fields


class EmbeddingService:
    """Generate normalized 384-dimensional ticket embeddings for search and triage."""

    def __init__(self, backend: str | None = None) -> None:
        self._encoder = EmbeddingEncoder(backend=backend)

    @property
    def backend_name(self) -> str:
        return self._encoder.backend_name

    def embed_text(self, text: str) -> list[float]:
        """Encode arbitrary text query into a 384-dim unit vector."""
        return self._encoder.encode_one(text)

    def embed_ticket(self, title: str, description: str) -> list[float]:
        """Combine title and description cleanly before computing the ticket vector."""
        return self._encoder.encode_one(combine_ticket_fields(title, description))
