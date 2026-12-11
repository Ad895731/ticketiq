"""Inference utility for TicketIQ's trained Category and Priority classifiers."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.preprocess import combine_ticket_fields


def _predict_single(model, text: str) -> tuple[str, float, dict[str, float]]:
    probs = model.predict_proba([text])[0]
    classes = [str(label) for label in model.classes_]
    prob_map = {label: round(float(score), 4) for label, score in zip(classes, probs)}
    best_idx = int(probs.argmax())
    return classes[best_idx], round(float(probs[best_idx]), 4), prob_map


def predict_with_models(
    category_model,
    priority_model,
    title: str,
    description: str,
    backend: str = "baseline",
) -> dict:
    """Run category and priority inference with calibrated probability distributions."""
    cleaned = combine_ticket_fields(title, description)
    start = time.perf_counter()
    category, category_conf, category_probs = _predict_single(category_model, cleaned)
    priority, priority_conf, priority_probs = _predict_single(priority_model, cleaned)
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return {
        "category": category,
        "category_confidence": category_conf,
        "category_probabilities": category_probs,
        "priority": priority,
        "priority_confidence": priority_conf,
        "priority_probabilities": priority_probs,
        "model_backend": backend,
        "inference_ms": elapsed_ms,
    }


class TicketTriagePredictor:
    """Load serialized category and priority pipelines and return calibrated predictions."""

    def __init__(self, models_dir: Path, prefer_embeddings: bool = True) -> None:
        self.models_dir = Path(models_dir)
        self.category_model, self.priority_model, self.backend = self._load_models(prefer_embeddings)

    def _load_models(self, prefer_embeddings: bool):
        candidates = (
            [("embedding", "embedding_category_lr.joblib", "embedding_priority_lr.joblib")]
            if prefer_embeddings
            else []
        ) + [("baseline", "baseline_category_lr.joblib", "baseline_priority_lr.joblib")]

        for name, cat_file, pri_file in candidates:
            cat_path = self.models_dir / cat_file
            pri_path = self.models_dir / pri_file
            if cat_path.exists() and pri_path.exists():
                return joblib.load(cat_path), joblib.load(pri_path), name
        raise FileNotFoundError(f"No trained model pairs found in {self.models_dir}")

    def predict(self, title: str, description: str) -> dict:
        """Predict category, priority, and class probability distributions."""
        return predict_with_models(
            self.category_model,
            self.priority_model,
            title,
            description,
            backend=self.backend,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=Path("ml/models"))
    parser.add_argument("--title", required=True)
    parser.add_argument("--description", required=True)
    args = parser.parse_args()

    predictor = TicketTriagePredictor(args.models_dir)
    print(json.dumps(predictor.predict(args.title, args.description), indent=2))


if __name__ == "__main__":
    main()
