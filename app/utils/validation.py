"""Strict, memory-only validation for synthetic batch demonstrations."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def validate_batch_frame(
    frame: pd.DataFrame,
    schema: dict,
    *,
    max_rows: int = 500,
) -> tuple[pd.DataFrame | None, list[str]]:
    """Validate exact feature columns and values; return typed, ordered data."""
    features = schema.get("features", [])
    expected = list(schema.get("feature_names_in_order", []))
    if not expected or {item.get("name") for item in features} != set(expected):
        return None, ["The approved inference schema is missing or inconsistent."]
    if frame.columns.duplicated().any():
        return None, ["CSV contains duplicate column names."]
    if frame.empty:
        return None, ["CSV must contain at least one data row."]
    if len(frame) > max_rows:
        return None, [f"CSV exceeds the {max_rows}-row limit."]
    missing = [name for name in expected if name not in frame.columns]
    extra = [str(name) for name in frame.columns if name not in expected]
    if missing or extra:
        errors = []
        if missing:
            errors.append(f"Missing required columns: {', '.join(missing)}.")
        if extra:
            errors.append(
                "Unsupported columns (including identifiers and targets) are rejected: "
                + ", ".join(extra[:8])
                + ("…" if len(extra) > 8 else "")
                + "."
            )
        return None, errors

    normalized: dict[str, list[Any]] = {name: [] for name in expected}
    errors: list[str] = []
    specs = {item["name"]: item for item in features}
    for name in expected:
        spec = specs[name]
        for row_number, value in enumerate(frame[name].tolist(), start=2):
            if _is_missing(value):
                normalized[name].append(None)
                continue
            if spec["kind"] == "numeric":
                if isinstance(value, bool):
                    errors.append(f"Row {row_number}: {name} must be numeric.")
                    continue
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    errors.append(f"Row {row_number}: {name} must be numeric.")
                    continue
                if not math.isfinite(number):
                    errors.append(f"Row {row_number}: {name} must be finite.")
                    continue
                if number < 0:
                    errors.append(f"Row {row_number}: {name} must be non-negative.")
                    continue
                if spec.get("input_type") == "integer" and not number.is_integer():
                    errors.append(f"Row {row_number}: {name} must be an integer.")
                    continue
                normalized[name].append(
                    int(number) if spec.get("input_type") == "integer" else number
                )
            elif str(value) in spec.get("allowed_values", []):
                normalized[name].append(str(value))
            else:
                errors.append(f"Row {row_number}: {name} has an unsupported category.")

    if errors:
        return None, errors[:20]
    return pd.DataFrame(normalized, columns=expected, dtype=object), []


def records_from_frame(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Return serializable records with true nulls and no hidden index."""
    values = frame.astype(object).where(pd.notna(frame), None)
    return values.to_dict(orient="records")