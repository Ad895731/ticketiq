"""Vector similarity search over historical tickets using pgvector or cosine fallback."""
from __future__ import annotations

import numpy as np
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from backend.app.models.ticket import Ticket
from backend.app.schemas.ml import SimilarTicketItem
from backend.app.services.ml.encoder import EmbeddingService


class SimilarityRetriever:
    """Retrieve top-K semantically similar historical tickets."""

    def __init__(self, encoder: EmbeddingService) -> None:
        self.encoder = encoder

    def search(
        self,
        db: Session,
        query_text: str,
        limit: int = 3,
        status_filter: str | None = "Resolved",
        exclude_ticket_id: str | None = None,
    ) -> list[SimilarTicketItem]:
        """Return top-K tickets ranked by descending cosine similarity."""
        query_vector = self.encoder.embed_text(query_text)
        dialect_name = db.bind.dialect.name if db.bind is not None else "sqlite"

        if dialect_name == "postgresql":
            return self._search_postgres(
                db=db,
                query_vector=query_vector,
                limit=limit,
                status_filter=status_filter,
                exclude_ticket_id=exclude_ticket_id,
            )
        return self._search_python(
            db=db,
            query_vector=query_vector,
            limit=limit,
            status_filter=status_filter,
            exclude_ticket_id=exclude_ticket_id,
        )

    @staticmethod
    def _search_postgres(
        db: Session,
        query_vector: list[float],
        limit: int,
        status_filter: str | None,
        exclude_ticket_id: str | None,
    ) -> list[SimilarTicketItem]:
        clauses = ["embedding IS NOT NULL"]
        params: dict = {
            "q": "[" + ",".join(f"{float(v):.6f}" for v in query_vector) + "]",
            "limit": limit,
        }
        if status_filter:
            clauses.append("status = :status_filter")
            params["status_filter"] = status_filter
        if exclude_ticket_id:
            clauses.append("id != CAST(:exclude_id AS uuid)")
            params["exclude_id"] = exclude_ticket_id

        sql = text(
            f"""
            SELECT id::text, title, description, category, status, resolution_notes,
                   1 - (embedding <=> CAST(:q AS vector)) AS similarity_score
            FROM tickets
            WHERE {' AND '.join(clauses)}
            ORDER BY embedding <=> CAST(:q AS vector) ASC
            LIMIT :limit
            """
        )
        rows = db.execute(sql, params).mappings().all()
        return [
            SimilarTicketItem(
                id=row["id"],
                title=row["title"],
                description=row["description"],
                category=row["category"],
                status=row["status"],
                resolution_notes=row["resolution_notes"],
                similarity_score=round(max(0.0, min(1.0, float(row["similarity_score"]))), 4),
            )
            for row in rows
        ]

    @staticmethod
    def _search_python(
        db: Session,
        query_vector: list[float],
        limit: int,
        status_filter: str | None,
        exclude_ticket_id: str | None,
    ) -> list[SimilarTicketItem]:
        stmt = select(Ticket).where(Ticket.embedding.is_not(None))
        if status_filter:
            stmt = stmt.where(Ticket.status == status_filter)
        if exclude_ticket_id:
            stmt = stmt.where(Ticket.id != exclude_ticket_id)

        candidates = db.execute(stmt).scalars().all()
        if not candidates:
            return []

        q = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q)) or 1.0
        q_unit = q / q_norm

        scored: list[tuple[float, Ticket]] = []
        for ticket in candidates:
            vec = np.asarray(ticket.embedding, dtype=np.float32)
            denom = (float(np.linalg.norm(vec)) or 1.0)
            score = float(np.dot(vec / denom, q_unit))
            scored.append((max(0.0, min(1.0, score)), ticket))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            SimilarTicketItem(
                id=str(ticket.id),
                title=ticket.title,
                description=ticket.description,
                category=ticket.category,
                status=ticket.status,
                resolution_notes=ticket.resolution_notes,
                similarity_score=round(score, 4),
            )
            for score, ticket in scored[:limit]
        ]
