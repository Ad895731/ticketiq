"""Shared 384-dimensional text embedding encoder for TicketIQ ML and RAG services."""
from __future__ import annotations

import os
from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from ml.preprocess import clean_ticket_text

EMBEDDING_DIM = 384
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class EmbeddingEncoder:
    """Produce unit-normalized 384-dim embeddings via sentence-transformers or hash fallback."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        backend: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.requested_backend = backend or os.getenv("TICKETIQ_EMBEDDING_BACKEND", "auto")
        self._st_model = None
        self._active_backend: str | None = None
        self._hash_vectorizer = HashingVectorizer(
            n_features=EMBEDDING_DIM,
            ngram_range=(1, 2),
            alternate_sign=True,
            norm="l2",
        )

    def _resolve_backend(self) -> str:
        if self._active_backend is not None:
            return self._active_backend

        mode = self.requested_backend.lower()
        if mode == "hash":
            self._active_backend = "hash"
            return self._active_backend

        if mode in ("auto", "sentence-transformers"):
            try:
                from sentence_transformers import SentenceTransformer

                kwargs = {"local_files_only": True} if mode == "auto" else {}
                self._st_model = SentenceTransformer(self.model_name, **kwargs)
                self._active_backend = "sentence-transformers"
                return self._active_backend
            except Exception:
                if mode == "sentence-transformers":
                    raise
                self._active_backend = "hash"
                return self._active_backend

        raise ValueError(f"Unsupported embedding backend: {self.requested_backend}")

    @property
    def backend_name(self) -> str:
        return self._resolve_backend()

    def encode(self, texts: Iterable[str]) -> np.ndarray:
        """Encode an iterable of strings into an (N, 384) float32 array with unit L2 norm."""
        cleaned = [clean_ticket_text(item) or "empty ticket" for item in texts]
        if not cleaned:
            return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

        backend = self._resolve_backend()
        if backend == "sentence-transformers":
            vectors = self._st_model.encode(
                cleaned, normalize_embeddings=True, show_progress_bar=False
            )
            return np.asarray(vectors, dtype=np.float32)

        sparse_matrix = self._hash_vectorizer.transform(cleaned)
        dense = sparse_matrix.toarray().astype(np.float32)
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return dense / norms

    def encode_one(self, text: str) -> list[float]:
        """Encode a single text string into a 384-element unit vector."""
        return self.encode([text])[0].tolist()
