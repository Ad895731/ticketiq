"""Text cleaning and dataset validation utilities for TicketIQ ML workflows."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

REQUIRED_TICKET_COLUMNS = (
    "ticket_title",
    "ticket_description",
    "ticket_category",
    "ticket_priority",
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL_HEADER_RE = re.compile(
    r"(?im)^(?:from|sent|to|cc|subject)\s*:.*$|(?:best\s+regards|kind\s+regards|thanks\s*&?\s*regards),?.*$"
)
_WHITESPACE_RE = re.compile(r"\s+")


def clean_ticket_text(text: str | None) -> str:
    """Normalize ticket text by stripping HTML, URLs, email headers, and extra whitespace."""
    if not isinstance(text, str):
        return ""
    cleaned = _HTML_TAG_RE.sub(" ", text)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _EMAIL_HEADER_RE.sub(" ", cleaned)
    cleaned = cleaned.lower()
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def combine_ticket_fields(title: str | None, description: str | None) -> str:
    """Return a single cleaned text string from ticket title and description."""
    parts = [clean_ticket_text(title), clean_ticket_text(description)]
    return " ".join(part for part in parts if part).strip()


def load_and_clean_tickets(
    csv_path: Path,
    min_description_length: int = 15,
) -> pd.DataFrame:
    """Load a labelled ticket CSV, validate required columns, and apply hygiene filters."""
    df = pd.read_csv(csv_path)
    missing = set(REQUIRED_TICKET_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")

    cleaned = df.dropna(subset=list(REQUIRED_TICKET_COLUMNS[1:])).copy()
    cleaned["ticket_title"] = cleaned["ticket_title"].fillna("").astype(str).map(clean_ticket_text)
    cleaned["ticket_description"] = (
        cleaned["ticket_description"].astype(str).map(clean_ticket_text)
    )
    cleaned = cleaned[cleaned["ticket_description"].str.len() >= min_description_length].copy()
    if cleaned.empty:
        raise ValueError("No usable tickets remain after cleaning")

    cleaned["ticket_category"] = cleaned["ticket_category"].astype(str).str.strip()
    cleaned["ticket_priority"] = cleaned["ticket_priority"].astype(str).str.strip()
    cleaned["combined_text"] = (
        cleaned["ticket_title"] + " " + cleaned["ticket_description"]
    ).str.strip()
    return cleaned.reset_index(drop=True)
