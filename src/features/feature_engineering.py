"""Conservative, explicitly defined features derived from supplied columns."""

from __future__ import annotations

import pandas as pd

COMORBIDITY_COLUMNS = (
    "Hypertension",
    "Diabetes",
    "Chronic_Kidney_Disease",
    "Coronary_Artery_Disease",
    "Previous_Stroke",
    "Atrial_Fibrillation",
)


def add_comorbidity_count(
    frame: pd.DataFrame,
    columns: tuple[str, ...] = COMORBIDITY_COLUMNS,
    output_name: str = "comorbidity_count_research",
) -> pd.DataFrame:
    """Add a count across the available binary condition indicators.

    This is a derived research feature, not a validated clinical score. Missing
    any required component leaves the count missing rather than silently
    treating an unknown condition as absent.
    """
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise ValueError(f"Cannot derive count; required source columns missing: {missing}")
    for name in columns:
        observed = set(frame[name].dropna().unique().tolist())
        if not observed.issubset({0, 1, False, True}):
            raise ValueError(f"{name} must contain only binary 0/1 values.")
    result = frame.copy()
    result[output_name] = result[list(columns)].sum(axis=1, min_count=len(columns))
    return result