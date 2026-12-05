"""Empirical input-support checks for research demonstrations.

These checks compare inputs to the training sample. They are not clinical
validity limits and must not be represented as medical plausibility checks.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def build_support_profile(reference: pd.DataFrame) -> dict[str, Any]:
    profile: dict[str, Any] = {"features": {}}
    for name in reference.columns:
        series = reference[name]
        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce").dropna()
            profile["features"][name] = {
                "kind": "numeric",
                "p01": float(values.quantile(0.01)) if len(values) else None,
                "p99": float(values.quantile(0.99)) if len(values) else None,
                "min": float(values.min()) if len(values) else None,
                "max": float(values.max()) if len(values) else None,
            }
        else:
            categories = sorted(series.dropna().astype(str).unique().tolist())
            profile["features"][name] = {
                "kind": "categorical",
                "known_categories": categories,
            }
    profile["warning"] = (
        "Empirical training support only; not a clinical range or validation rule."
    )
    return profile


def assess_input_support(
    inputs: pd.DataFrame,
    profile: dict[str, Any],
) -> dict[str, Any]:
    """Return aggregate support warnings without returning input values."""
    expected = list(profile.get("features", {}))
    missing_columns = [name for name in expected if name not in inputs.columns]
    extra_columns = [name for name in inputs.columns if name not in expected]
    warnings: list[str] = []
    if missing_columns:
        warnings.append(f"Required feature columns missing: {missing_columns}")
    if extra_columns:
        warnings.append(f"Unrecognized feature columns present: {extra_columns}")
    fields = []
    for name in expected:
        if name not in inputs.columns:
            continue
        ref = profile["features"][name]
        values = inputs[name]
        missing_count = int(values.isna().sum())
        out_count = 0
        unknown_count = 0
        if ref["kind"] == "numeric":
            numeric = pd.to_numeric(values, errors="coerce")
            lower, upper = ref.get("p01"), ref.get("p99")
            if lower is not None and upper is not None:
                out_count = int(((numeric < lower) | (numeric > upper)).sum())
            invalid_numeric = int((values.notna() & numeric.isna()).sum())
        else:
            known = set(ref.get("known_categories", []))
            unknown_count = int(
                (~values.isna() & ~values.astype(str).isin(known)).sum()
            )
            invalid_numeric = 0
        fields.append(
            {
                "feature": name,
                "missing_count": missing_count,
                "outside_empirical_p01_p99_count": out_count,
                "unknown_category_count": unknown_count,
                "invalid_numeric_count": invalid_numeric,
            }
        )
        if missing_count:
            warnings.append(f"{name}: {missing_count} missing input(s).")
        if out_count:
            warnings.append(
                f"{name}: {out_count} value(s) outside empirical training 1st–99th percentile range."
            )
        if unknown_count:
            warnings.append(f"{name}: {unknown_count} unseen category value(s).")
        if invalid_numeric:
            warnings.append(f"{name}: {invalid_numeric} non-numeric value(s).")
    return {
        "status": "warning" if warnings else "within_empirical_support",
        "row_count": int(len(inputs)),
        "fields": fields,
        "warnings": warnings,
        "scope": "Empirical support check only; not clinical validation.",
    }