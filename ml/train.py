"""Train and evaluate TicketIQ's auto-triage classifiers from a labelled CSV."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.preprocess import load_and_clean_tickets


class SentenceTransformerEmbedder(BaseEstimator, TransformerMixin):
    """Scikit-Learn transformer wrapping a sentence-transformers encoder."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._encoder = None

    def _get_encoder(self):
        if self._encoder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is required for --mode embeddings. "
                    "Install it with: pip install sentence-transformers"
                ) from exc
            self._encoder = SentenceTransformer(self.model_name)
        return self._encoder

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        encoder = self._get_encoder()
        return encoder.encode(list(X), normalize_embeddings=True, show_progress_bar=False)

    def __getstate__(self):
        return {"model_name": self.model_name}

    def __setstate__(self, state):
        self.model_name = state["model_name"]
        self._encoder = None


def _build_vectorizer(mode: str, embedding_model: str):
    if mode == "tfidf":
        return TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")
    if mode == "embeddings":
        return SentenceTransformerEmbedder(model_name=embedding_model)
    raise ValueError(f"Unsupported training mode: {mode}")


def train_models(
    csv_path: Path,
    output_dir: Path,
    mode: str = "tfidf",
    embedding_model: str = "all-MiniLM-L6-v2",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """Train Category and Priority classifiers and serialize artifacts + metrics."""
    data = load_and_clean_tickets(csv_path)
    texts = data["combined_text"]
    output_dir.mkdir(parents=True, exist_ok=True)

    prefix = "baseline" if mode == "tfidf" else "embedding"
    reports: dict[str, dict] = {}
    targets = (("ticket_category", "category"), ("ticket_priority", "priority"))

    for column, short_name in targets:
        y = data[column]
        if y.nunique() < 2 or y.value_counts().min() < 2:
            raise ValueError(f"{column} needs at least two classes with two examples each")

        x_train, x_test, y_train, y_test = train_test_split(
            texts,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )
        pipeline = make_pipeline(
            _build_vectorizer(mode=mode, embedding_model=embedding_model),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state),
        )
        pipeline.fit(x_train, y_train)
        y_pred = pipeline.predict(x_test)
        labels = sorted(y.unique().tolist())

        reports[column] = {
            "macro_f1": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "labels": labels,
            "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels).tolist(),
            "classification_report": classification_report(
                y_test, y_pred, output_dict=True, zero_division=0
            ),
            "model_file": f"{prefix}_{short_name}_lr.joblib",
        }
        joblib.dump(pipeline, output_dir / f"{prefix}_{short_name}_lr.joblib")

    summary = {"mode": mode, "records": int(len(data)), "targets": reports}
    (output_dir / "evaluation.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Labelled ticket CSV")
    parser.add_argument("--output", type=Path, default=Path("ml/models"))
    parser.add_argument("--mode", choices=("tfidf", "embeddings"), default="tfidf")
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2")
    args = parser.parse_args()

    try:
        summary = train_models(
            csv_path=args.csv,
            output_dir=args.output,
            mode=args.mode,
            embedding_model=args.embedding_model,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Saved {summary['mode']} classifiers and evaluation to {args.output}")


if __name__ == "__main__":
    main()
