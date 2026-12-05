"""Pinned-artifact loading and privacy-conscious inference utilities."""

from __future__ import annotations

import hashlib
import json
import os
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.robustness.support import assess_input_support

DISCLAIMER = "For educational and research demonstration only. Not for clinical decision-making."
EXPLANATION_LIMITATIONS = (
    "One-feature-at-a-time substitution against a training-derived reference profile; "
    "not SHAP, not additive, and not causal. It describes model sensitivity only."
)
UNCERTAINTY_NOTE = (
    "No individual prediction interval is provided. A model probability is not certainty "
    "and is not an estimate of clinical outcome for a real person."
)


class Predictor:
    def __init__(
        self,
        *,
        model_path: str | Path,
        metadata_path: str | Path,
        schema_path: str | Path,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.schema_path = Path(schema_path)
        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.schema = json.loads(self.schema_path.read_text(encoding="utf-8"))
        if not self.model_path.is_file():
            raise FileNotFoundError("Configured model artifact does not exist.")
        expected_hash = self.metadata.get("artifact_sha256")
        if not expected_hash:
            raise ValueError("Model metadata is missing the artifact integrity checksum.")
        actual_hash = hashlib.sha256(self.model_path.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError("Model artifact checksum does not match the trusted metadata.")
        # joblib/pickle can execute code during loading. Check the recorded runtime
        # versions first, and only load locally trusted artifacts with a matching hash.
        expected_versions = self.metadata.get("library_versions", {})
        for package in ("numpy", "pandas", "scikit-learn", "catboost"):
            expected = expected_versions.get(package)
            if expected:
                try:
                    actual = package_version(package)
                except PackageNotFoundError as exc:
                    raise ValueError(f"Required model runtime package is missing: {package}.") from exc
                if actual != expected:
                    raise ValueError(f"Runtime version mismatch for {package}; expected {expected}, found {actual}.")
        self.model = joblib.load(self.model_path)
        self.features = list(self.metadata["feature_names_in_order"])
        if self.features != list(self.schema["feature_names_in_order"]):
            raise ValueError("Model metadata and inference schema feature order differ.")
        model_features = list(getattr(self.model, "feature_names_in_", self.features))
        if model_features != self.features:
            raise ValueError("Artifact feature order does not match approved schema.")
        self.feature_specs = {item["name"]: item for item in self.schema["features"]}
        self.reference = {
            name: self.feature_specs[name]["reference_value"] for name in self.features
        }
        self.support_profile = {
            "features": {
                name: (
                    {
                        "kind": "numeric",
                        "p01": spec.get("p01"),
                        "p99": spec.get("p99"),
                    }
                    if spec["kind"] == "numeric"
                    else {"kind": "categorical", "known_categories": spec["allowed_values"]}
                )
                for name, spec in self.feature_specs.items()
            }
        }
        self.threshold = float(self.metadata.get("threshold", 0.5))
        self.model_name = str(self.metadata.get("model_name", "Research model"))
        self.model_version = str(self.metadata.get("model_version", "unknown"))
        categories = self.metadata.get("risk_categories", {})
        self.risk_categories = categories if isinstance(categories, dict) else {}
        self.lower_boundary = float(self.risk_categories.get("lower_boundary", 0.0))
        self.upper_boundary = float(self.risk_categories.get("upper_boundary", 1.0))

    @classmethod
    def from_environment(cls, root: str | Path | None = None) -> "Predictor":
        project_root = Path(root or os.environ.get("HF_PROJECT_ROOT", Path(__file__).resolve().parents[2]))
        model_path = Path(os.environ.get("HF_MODEL_PATH", project_root / "models/calibrated_selected_model.joblib"))
        metadata_path = Path(os.environ.get("HF_MODEL_METADATA_PATH", project_root / "models/calibrated_model_metadata.json"))
        schema_path = Path(os.environ.get("HF_INFERENCE_SCHEMA_PATH", project_root / "configs/inference_schema.json"))
        return cls(model_path=model_path, metadata_path=metadata_path, schema_path=schema_path)

    def _positive_probability(self, frame: pd.DataFrame) -> np.ndarray:
        probabilities = np.asarray(self.model.predict_proba(frame), dtype=float)
        classes = list(self.model.classes_)
        if 1 not in classes:
            raise ValueError("Loaded artifact has no positive class 1.")
        values = probabilities[:, classes.index(1)]
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError("Artifact returned invalid probabilities.")
        return values

    def _local_reference_effects(self, row: pd.DataFrame, probability: float) -> list[dict[str, float | str]]:
        alternatives = []
        for feature in self.features:
            changed = row.copy()
            changed.loc[:, feature] = self.reference[feature]
            alternatives.append(changed)
        combined = pd.concat(alternatives, ignore_index=True)
        alternate_probabilities = self._positive_probability(combined)
        contributions = []
        for index, feature in enumerate(self.features):
            contributions.append({
                "feature": feature,
                "probability_delta_vs_reference": float(probability - alternate_probabilities[index]),
            })
        return sorted(contributions, key=lambda item: abs(float(item["probability_delta_vs_reference"])), reverse=True)

    def predict(self, records: list[dict[str, Any]], *, explain: bool = False) -> list[dict[str, Any]]:
        if not records:
            raise ValueError("At least one input record is required.")
        expected = set(self.features)
        for record in records:
            if set(record) != expected:
                raise ValueError("Input feature names must exactly match the approved model schema.")
            for name, value in record.items():
                spec = self.feature_specs[name]
                if value is None:
                    continue
                if spec["kind"] == "numeric":
                    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value):
                        raise ValueError(f"{name} must be a finite numeric value or null.")
                    if value < 0:
                        raise ValueError(f"{name} must be non-negative.")
                    if spec.get("input_type") == "integer" and not float(value).is_integer():
                        raise ValueError(f"{name} must be an integer count/value.")
                elif str(value) not in spec["allowed_values"]:
                    raise ValueError(f"{name} is not an allowed category.")
        frame = pd.DataFrame(records, columns=self.features)
        probabilities = self._positive_probability(frame)
        support = assess_input_support(frame, self.support_profile)
        warnings_by_feature = {entry["feature"]: entry for entry in support["fields"]}
        labels = self.risk_categories.get("category_names", ["Lower predicted risk", "Intermediate predicted risk", "Higher predicted risk"])
        results = []
        for index, probability in enumerate(probabilities):
            p = float(probability)
            if p < self.lower_boundary:
                category = labels[0]
            elif p < self.upper_boundary:
                category = labels[min(1, len(labels)-1)]
            else:
                category = labels[min(2, len(labels)-1)]
            row_warnings = []
            for name in self.features:
                entry = warnings_by_feature.get(name, {})
                if entry.get("missing_count", 0) and pd.isna(frame.iloc[index][name]):
                    row_warnings.append(f"{name} is missing; the fitted preprocessing pipeline will impute it.")
                val = frame.iloc[index][name]
                if entry.get("outside_empirical_p01_p99_count", 0) and pd.notna(val):
                    spec = self.feature_specs[name]
                    if val < spec.get("p01", -np.inf) or val > spec.get("p99", np.inf):
                        row_warnings.append(f"{name} is outside the training 1st–99th percentile support; this is not a clinical validity check.")
            explanation = None
            if explain:
                local = frame.iloc[[index]].copy()
                effects = self._local_reference_effects(local, p)
                explanation = {
                    "method": "one-feature-at-a-time reference substitution",
                    "items": effects,
                    "limitations": EXPLANATION_LIMITATIONS,
                }
            results.append({
                "probability": p,
                "risk_category": category,
                "threshold": self.threshold,
                "research_flag": bool(p >= self.threshold),
                "model_name": self.model_name,
                "model_version": self.model_version,
                "warnings": row_warnings,
                "uncertainty_note": UNCERTAINTY_NOTE,
                "explanation": explanation,
            })
        return results


