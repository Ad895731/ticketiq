"""Evaluate Hit@K retrieval accuracy and latency on historical resolved tickets."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.embedder import EmbeddingEncoder
from ml.preprocess import combine_ticket_fields


def evaluate_hit_at_k(
    corpus_df: pd.DataFrame,
    queries_df: pd.DataFrame,
    k: int = 3,
    min_similarity: float = 0.65,
    embedding_backend: str | None = None,
) -> dict:
    """Measure Hit@K category match rate and average retrieval latency in milliseconds."""
    encoder = EmbeddingEncoder(backend=embedding_backend)
    corpus_texts = [
        combine_ticket_fields(r.ticket_title, r.ticket_description)
        for r in corpus_df.itertuples(index=False)
    ]
    query_texts = [
        combine_ticket_fields(r.ticket_title, r.ticket_description)
        for r in queries_df.itertuples(index=False)
    ]
    corpus_vecs = encoder.encode(corpus_texts)
    query_vecs = encoder.encode(query_texts)

    corpus_cats = corpus_df["ticket_category"].astype(str).str.strip().tolist()
    query_cats = queries_df["ticket_category"].astype(str).str.strip().tolist()

    hits = 0
    above_threshold = 0
    latencies_ms: list[float] = []

    for q_vec, expected_cat in zip(query_vecs, query_cats):
        start = time.perf_counter()
        scores = corpus_vecs @ q_vec
        top_indices = np.argsort(scores)[::-1][:k]
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

        top_scores = [float(scores[idx]) for idx in top_indices]
        if top_scores and top_scores[0] >= min_similarity:
            above_threshold += 1
        if any(corpus_cats[idx] == expected_cat for idx in top_indices):
            hits += 1

    total = max(len(query_cats), 1)
    return {
        "queries": len(query_cats),
        "corpus_size": len(corpus_cats),
        "k": k,
        "hit_at_k": round(hits / total, 4),
        "above_threshold_rate": round(above_threshold / total, 4),
        "avg_query_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 3),
        "embedding_backend": encoder.backend_name,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus_csv", type=Path)
    parser.add_argument("queries_csv", type=Path)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--min-similarity", type=float, default=0.65)
    args = parser.parse_args()

    corpus_df = pd.read_csv(args.corpus_csv)
    queries_df = pd.read_csv(args.queries_csv)
    metrics = evaluate_hit_at_k(
        corpus_df=corpus_df,
        queries_df=queries_df,
        k=args.k,
        min_similarity=args.min_similarity,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
