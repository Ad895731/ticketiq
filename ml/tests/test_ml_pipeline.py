"""Unit and integration tests for TicketIQ Phase 1 ML pipeline."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ml.predict import TicketTriagePredictor
from ml.preprocess import clean_ticket_text, combine_ticket_fields, load_and_clean_tickets
from ml.train import train_models


def _build_synthetic_csv(csv_path: Path) -> Path:
    rows = [
        ("VPN timeout error 502", "GlobalProtect VPN fails to connect from remote laptop after password reset.", "Network", "High"),
        ("Wi-Fi drops on floor 3", "Corporate wireless disconnects every ten minutes near conference rooms.", "Network", "Medium"),
        ("DNS resolution failure", "Internal intranet hostnames fail to resolve on corporate subnet.", "Network", "Critical"),
        ("Ethernet wall jack dead", "Desk ethernet port shows no link light when docking laptop.", "Network", "Low"),
        ("Outlook crashes on launch", "Microsoft Outlook terminates immediately after Windows patch update.", "Software", "High"),
        ("Excel macro blocked", "Finance workbook throws security policy error when opening macro tab.", "Software", "Medium"),
        ("ERP production outage", "SAP billing application throws HTTP 500 for all payroll users.", "Software", "Critical"),
        ("Zoom audio echo issue", "Meeting audio echoes on headset during weekly team calls.", "Software", "Low"),
        ("Laptop battery swollen", "Workstation trackpad lifted due to expanding lithium battery pack.", "Hardware", "Critical"),
        ("HDMI monitor flickering", "External Dell monitor blacks out intermittently via USB-C adapter.", "Hardware", "Medium"),
        ("Keyboard key stuck", "Mechanical spacebar key registers double inputs during typing.", "Hardware", "Low"),
        ("SSD smart warning", "Laptop BIOS reports imminent NVMe drive failure on boot screen.", "Hardware", "High"),
        ("SSO MFA locked out", "Okta authenticator token rejected after phone replacement.", "Access", "High"),
        ("Shared drive permission", "Need read-write access to marketing Q4 budget folder on SharePoint.", "Access", "Low"),
        ("Admin sudo elevation", "Developer workstation requires temporary docker group membership.", "Access", "Medium"),
        ("Root account alert", "Production IAM console login anomaly requires immediate revocation.", "Access", "Critical"),
    ]
    # Duplicate with slight phrasing variations so 80/20 stratified split has enough examples per class.
    expanded = []
    for idx, (title, desc, cat, pri) in enumerate(rows):
        expanded.append((title, desc, cat, pri))
        expanded.append((f"{title} #{idx}", f"{desc} Reported by engineering desk.", cat, pri))
        expanded.append((f"Followup {title}", f"{desc} Reproducible after reboot.", cat, pri))

    df = pd.DataFrame(
        expanded,
        columns=["ticket_title", "ticket_description", "ticket_category", "ticket_priority"],
    )
    df.to_csv(csv_path, index=False)
    return csv_path


def test_clean_ticket_text_strips_html_urls_and_headers():
    raw = (
        "From: user@example.com\n"
        "Sent: Monday\n"
        "<p>VPN fails at https://portal.example.com/login</p>\n"
        "Best regards,\nAlice"
    )
    cleaned = clean_ticket_text(raw)
    assert "<p>" not in cleaned
    assert "https://" not in cleaned
    assert "from:" not in cleaned
    assert "vpn fails at" in cleaned
    assert clean_ticket_text(None) == ""


def test_combine_ticket_fields_skips_empty_parts():
    assert combine_ticket_fields(None, "Laptop screen flickers when plugged in") == (
        "laptop screen flickers when plugged in"
    )


def test_load_and_clean_tickets_filters_short_descriptions(tmp_path: Path):
    csv_path = tmp_path / "tickets.csv"
    pd.DataFrame(
        [
            ("Short", "help", "Software", "Low"),
            ("Valid", "Outlook crashes whenever opening PDF attachments.", "Software", "High"),
        ],
        columns=["ticket_title", "ticket_description", "ticket_category", "ticket_priority"],
    ).to_csv(csv_path, index=False)

    df = load_and_clean_tickets(csv_path)
    assert len(df) == 1
    assert df.iloc[0]["ticket_title"] == "valid"


def test_load_and_clean_tickets_validates_columns(tmp_path: Path):
    csv_path = tmp_path / "bad.csv"
    pd.DataFrame([{"ticket_title": "Only title"}]).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="Missing columns"):
        load_and_clean_tickets(csv_path)


def test_train_and_predict_end_to_end(tmp_path: Path):
    csv_path = _build_synthetic_csv(tmp_path / "synthetic.csv")
    models_dir = tmp_path / "models"

    summary = train_models(csv_path=csv_path, output_dir=models_dir, mode="tfidf")
    assert summary["mode"] == "tfidf"
    assert (models_dir / "baseline_category_lr.joblib").exists()
    assert (models_dir / "baseline_priority_lr.joblib").exists()
    assert (models_dir / "evaluation.json").exists()
    assert summary["targets"]["ticket_category"]["macro_f1"] >= 0.75

    predictor = TicketTriagePredictor(models_dir)
    result = predictor.predict(
        "GlobalProtect VPN down",
        "Remote VPN client disconnects with error 502 right after login.",
    )
    assert result["category"] == "Network"
    assert result["model_backend"] == "baseline"
    assert abs(sum(result["category_probabilities"].values()) - 1.0) < 0.01
    assert abs(sum(result["priority_probabilities"].values()) - 1.0) < 0.01
    assert result["inference_ms"] < 250.0
