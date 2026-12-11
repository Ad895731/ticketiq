"""Tests for Phase 2 embeddings, ingestion filtering, and Hit@3 retrieval evaluation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

from ml.embedder import EMBEDDING_DIM, EmbeddingEncoder
from ml.evaluate_retrieval import evaluate_hit_at_k
from scripts.ingest_historical_tickets import filter_resolved_tickets, ingest_csv


def test_embedding_encoder_produces_unit_384_vectors():
    encoder = EmbeddingEncoder(backend="hash")
    vecs = encoder.encode(
        [
            "GlobalProtect VPN error 502 on remote laptop",
            "GlobalProtect VPN disconnects with error 502",
            "Mechanical keyboard spacebar stuck physically",
        ]
    )
    assert vecs.shape == (3, EMBEDDING_DIM)
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    assert float(vecs[0] @ vecs[1]) > float(vecs[0] @ vecs[2])


def test_filter_and_ingest_resolved_tickets(tmp_path: Path):
    csv_path = tmp_path / "historical.csv"
    pd.DataFrame(
        [
            ("VPN error 502", "GlobalProtect VPN fails after password reset on macOS.", "Network", "High", "Resolved", "Reset VPN cert and reconnect client."),
            ("Open issue", "Outlook hangs when opening calendar invitations.", "Software", "Medium", "Open", "Investigating"),
            ("No notes", "Monitor flickers intermittently on HDMI cable.", "Hardware", "Low", "Resolved", "N/A"),
            ("Too short", "broken", "Hardware", "Low", "Resolved", "Replaced unit."),
        ],
        columns=[
            "ticket_title",
            "ticket_description",
            "ticket_category",
            "ticket_priority",
            "ticket_status",
            "resolution_notes",
        ],
    ).to_csv(csv_path, index=False)

    filtered = filter_resolved_tickets(pd.read_csv(csv_path))
    assert len(filtered) == 1
    assert filtered.iloc[0]["ticket_title"] == "VPN error 502"

    db_path = tmp_path / "test_ingest.db"
    db_url = f"sqlite:///{db_path}"
    engine = create_engine(db_url)
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE users (id TEXT PRIMARY KEY, email TEXT UNIQUE, hashed_password TEXT, full_name TEXT, role TEXT)"
            )
        )
        conn.execute(
            text(
                "CREATE TABLE tickets (id TEXT PRIMARY KEY, title TEXT, description TEXT, category TEXT, "
                "priority TEXT, status TEXT, created_by_id TEXT, resolution_notes TEXT, embedding TEXT)"
            )
        )

    summary = ingest_csv(csv_path=csv_path, database_url=db_url, embedding_backend="hash")
    assert summary["ingested"] == 1
    with engine.connect() as conn:
        count = conn.execute(text("SELECT COUNT(*) FROM tickets")).scalar_one()
    assert count == 1


def test_evaluate_hit_at_3_benchmark():
    corpus = pd.DataFrame(
        [
            ("VPN timeout error", "GlobalProtect VPN error 502 on laptop", "Network"),
            ("Outlook launch crash", "Microsoft Outlook crashes after Windows patch", "Software"),
            ("HDMI monitor blackout", "External Dell monitor flickers on HDMI", "Hardware"),
            ("Okta MFA locked", "Okta authenticator token rejected after phone swap", "Access"),
        ],
        columns=["ticket_title", "ticket_description", "ticket_category"],
    )
    queries = pd.DataFrame(
        [
            ("VPN client 502", "GlobalProtect VPN disconnects with error 502", "Network"),
            ("Outlook crash", "Microsoft Outlook crashes after update patch", "Software"),
        ],
        columns=["ticket_title", "ticket_description", "ticket_category"],
    )
    metrics = evaluate_hit_at_k(corpus, queries, k=3, min_similarity=0.3, embedding_backend="hash")
    assert metrics["hit_at_k"] == 1.0
    assert metrics["avg_query_ms"] < 100.0
