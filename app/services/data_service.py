"""Cached readers for repository-owned aggregate evidence and documentation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]


@st.cache_data(show_spinner=False)
def read_json(relative_path: str) -> dict:
    path = ROOT / relative_path
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


@st.cache_data(show_spinner=False)
def read_csv(relative_path: str) -> pd.DataFrame:
    path = ROOT / relative_path
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError):
        return pd.DataFrame()


def existing_file(relative_path: str) -> Path | None:
    """Return only an existing repository-relative file."""
    path = (ROOT / relative_path).resolve()
    try:
        path.relative_to(ROOT.resolve())
    except ValueError:
        return None
    return path if path.is_file() else None