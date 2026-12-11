"""Auto-triage classifier service with .joblib artifact loading and curated seed fallback."""
from __future__ import annotations

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from ml.predict import TicketTriagePredictor, predict_with_models
from ml.preprocess import combine_ticket_fields

_SEED_TICKETS: list[tuple[str, str, str, str]] = [
    ("VPN connection timeout 502", "GlobalProtect VPN disconnects with error 502 after login", "Network", "High"),
    ("Wi-Fi drops repeatedly", "Corporate wireless drops packets every few minutes in office", "Network", "Medium"),
    ("DNS outage on subnet", "Internal services unreachable due to DNS resolution failure", "Network", "Critical"),
    ("Desk ethernet port dead", "Wall jack ethernet port has no link light on dock", "Network", "Low"),
    ("Outlook crashes on launch", "Microsoft Outlook crashes immediately after Windows patch update", "Software", "High"),
    ("Excel macro blocked", "Spreadsheet macro security error prevents opening monthly report", "Software", "Medium"),
    ("ERP billing server 500", "Production SAP billing system returns HTTP 500 for all users", "Software", "Critical"),
    ("Headset audio echo", "Zoom meeting audio echoes on USB headset", "Software", "Low"),
    ("Laptop battery swollen", "Battery swelling pushes trackpad upward and poses safety risk", "Hardware", "Critical"),
    ("Monitor flickers HDMI", "External Dell monitor blacks out intermittently via HDMI adapter", "Hardware", "Medium"),
    ("Spacebar key stuck", "Laptop mechanical spacebar sticks and duplicates spaces", "Hardware", "Low"),
    ("NVMe drive SMART error", "BIOS warns of imminent SSD failure on workstation startup", "Hardware", "High"),
    ("Okta MFA locked out", "Authenticator token rejected after phone replacement", "Access", "High"),
    ("SharePoint folder access", "Need read-write permissions to Q4 budget folder", "Access", "Low"),
    ("Workstation docker group", "Developer needs temporary docker group membership on Ubuntu", "Access", "Medium"),
    ("IAM root anomaly alert", "Unexpected admin IAM console session requires immediate lockdown", "Access", "Critical"),
]


class TriageClassifierService:
    """Predict ticket category and priority using serialized or seed-fitted Scikit-Learn models."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = Path(models_dir)
        self._predictor: TicketTriagePredictor | None = None
        self._fallback_models = None
        self._load_or_build()

    def _load_or_build(self) -> None:
        try:
            self._predictor = TicketTriagePredictor(self.models_dir)
        except FileNotFoundError:
            texts = [combine_ticket_fields(t, d) for t, d, _, _ in _SEED_TICKETS]
            cats = [c for _, _, c, _ in _SEED_TICKETS]
            pris = [p for _, _, _, p in _SEED_TICKETS]

            cat_pipe = make_pipeline(
                TfidfVectorizer(max_features=2000, ngram_range=(1, 2), stop_words="english"),
                LogisticRegression(max_iter=500, class_weight="balanced", random_state=42),
            ).fit(texts, cats)
            pri_pipe = make_pipeline(
                TfidfVectorizer(max_features=2000, ngram_range=(1, 2), stop_words="english"),
                LogisticRegression(max_iter=500, class_weight="balanced", random_state=42),
            ).fit(texts, pris)
            self._fallback_models = (cat_pipe, pri_pipe)

    def predict(self, title: str, description: str) -> dict:
        """Return category, priority, calibrated probabilities, and inference timing."""
        if self._predictor is not None:
            return self._predictor.predict(title, description)
        cat_pipe, pri_pipe = self._fallback_models
        return predict_with_models(cat_pipe, pri_pipe, title, description, backend="seed-baseline")
