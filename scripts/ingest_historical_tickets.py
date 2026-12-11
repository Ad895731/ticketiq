#!/usr/bin/env python3
"""Batch-ingest cleaned, resolved historical tickets and 384-dim embeddings into SQL."""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.embedder import EmbeddingEncoder
from ml.preprocess import clean_ticket_text, combine_ticket_fields

BOILERPLATE_NOTES = {"", "n/a", "na", "none", "closed by user", "resolved"}


def filter_resolved_tickets(df: pd.DataFrame, min_description_length: int = 15) -> pd.DataFrame:
    """Validate columns and retain only Resolved tickets with actionable resolution notes."""
    required = {
        "ticket_title",
        "ticket_description",
        "ticket_category",
        "ticket_priority",
        "ticket_status",
        "resolution_notes",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")

    filtered = df.copy()
    filtered["ticket_status"] = filtered["ticket_status"].astype(str).str.strip()
    filtered = filtered[filtered["ticket_status"].str.lower() == "resolved"]

    filtered["ticket_description_clean"] = (
        filtered["ticket_description"].fillna("").astype(str).map(clean_ticket_text)
    )
    filtered = filtered[filtered["ticket_description_clean"].str.len() >= min_description_length]

    filtered["resolution_notes"] = filtered["resolution_notes"].fillna("").astype(str).str.strip()
    filtered = filtered[
        ~filtered["resolution_notes"].str.lower().isin(BOILERPLATE_NOTES)
    ].copy()
    return filtered.reset_index(drop=True)


def ingest_csv(
    csv_path: Path,
    database_url: str | None = None,
    embedding_backend: str | None = None,
    dry_run: bool = False,
) -> dict:
    """Filter, embed, and optionally upsert resolved tickets into a database."""
    raw_df = pd.read_csv(csv_path)
    resolved_df = filter_resolved_tickets(raw_df)
    if resolved_df.empty:
        return {"total_rows": len(raw_df), "ingested": 0, "dry_run": dry_run}

    encoder = EmbeddingEncoder(backend=embedding_backend)
    texts = [
        combine_ticket_fields(row.ticket_title, row.ticket_description)
        for row in resolved_df.itertuples(index=False)
    ]
    embeddings = encoder.encode(texts)

    if dry_run or not database_url:
        return {
            "total_rows": int(len(raw_df)),
            "ingested": int(len(resolved_df)),
            "embedding_backend": encoder.backend_name,
            "embedding_dim": int(embeddings.shape[1]),
            "dry_run": True,
        }

    engine = create_engine(database_url)
    is_postgres = engine.dialect.name == "postgresql"
    system_user_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, "system@ticketiq.local"))

    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO users (id, email, hashed_password, full_name, role) "
                "VALUES (:id, :email, :pw, :name, :role) "
                "ON CONFLICT (email) DO NOTHING"
                if is_postgres
                else "INSERT OR IGNORE INTO users (id, email, hashed_password, full_name, role) "
                "VALUES (:id, :email, :pw, :name, :role)"
            ),
            {
                "id": system_user_id,
                "email": "system@ticketiq.local",
                "pw": "disabled-system-account",
                "name": "Historical Import",
                "role": "admin",
            },
        )
        user_row = conn.execute(
            text("SELECT id FROM users WHERE email = :email"),
            {"email": "system@ticketiq.local"},
        ).first()
        creator_id = str(user_row[0])

        for row, vector in zip(resolved_df.itertuples(index=False), embeddings):
            ticket_id = str(
                getattr(row, "ticket_id", "")
                or uuid.uuid5(uuid.NAMESPACE_DNS, f"{row.ticket_title}:{row.ticket_description}")
            )
            try:
                uuid.UUID(ticket_id)
            except ValueError:
                ticket_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, ticket_id))

            emb_value = (
                "[" + ",".join(f"{float(v):.6f}" for v in vector.tolist()) + "]"
                if is_postgres
                else json.dumps([round(float(v), 6) for v in vector.tolist()])
            )
            sql = (
                "INSERT INTO tickets (id, title, description, category, priority, status, "
                "created_by_id, resolution_notes, embedding) "
                "VALUES (:id, :title, :desc, :cat, :pri, 'Resolved', :uid, :notes, CAST(:emb AS vector)) "
                "ON CONFLICT (id) DO NOTHING"
                if is_postgres
                else "INSERT OR IGNORE INTO tickets (id, title, description, category, priority, status, "
                "created_by_id, resolution_notes, embedding) "
                "VALUES (:id, :title, :desc, :cat, :pri, 'Resolved', :uid, :notes, :emb)"
            )
            conn.execute(
                text(sql),
                {
                    "id": ticket_id,
                    "title": str(row.ticket_title)[:255],
                    "desc": str(row.ticket_description),
                    "cat": str(row.ticket_category).strip(),
                    "pri": str(row.ticket_priority).strip(),
                    "uid": creator_id,
                    "notes": str(row.resolution_notes),
                    "emb": emb_value,
                },
            )

    return {
        "total_rows": int(len(raw_df)),
        "ingested": int(len(resolved_df)),
        "embedding_backend": encoder.backend_name,
        "embedding_dim": int(embeddings.shape[1]),
        "dry_run": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Historical tickets CSV path")
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--embedding-backend", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    result = ingest_csv(
        csv_path=args.csv,
        database_url=args.database_url,
        embedding_backend=args.embedding_backend,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
