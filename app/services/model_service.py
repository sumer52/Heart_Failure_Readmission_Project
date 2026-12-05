"""Integrity-checked model discovery and lazy loading."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIGS = {
    "calibrated": {
        "label": "Calibrated CatBoost · isotonic",
        "model": "models/calibrated_selected_model.joblib",
        "metadata": "models/calibrated_model_metadata.json",
    },
    "base": {
        "label": "CatBoost · uncalibrated",
        "model": "models/selected_model.joblib",
        "metadata": "models/model_metadata.json",
    },
}


def _verify_model(model_key: str) -> tuple[dict | None, str | None]:
    config = MODEL_CONFIGS.get(model_key)
    if not config:
        return None, "Unknown model selection."
    model_path = ROOT / config["model"]
    metadata_path = ROOT / config["metadata"]
    if not model_path.is_file() or not metadata_path.is_file():
        return None, "Model file or metadata is missing."
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        schema = json.loads((ROOT / "configs/inference_schema.json").read_text(encoding="utf-8"))
        expected = metadata.get("artifact_sha256")
        actual = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if not expected or actual != expected:
            return None, "Model checksum does not match trusted metadata."
        if metadata.get("feature_names_in_order") != schema.get("feature_names_in_order"):
            return None, "Model input order differs from the approved schema."
        required = {feature["name"] for feature in schema.get("features", [])}
        if set(schema.get("feature_names_in_order", [])) != required:
            return None, "Inference schema is inconsistent."
        return metadata, None
    except (OSError, json.JSONDecodeError, TypeError):
        return None, "Model metadata or schema could not be read."


def available_models() -> list[dict]:
    """List only artifacts with valid checksums and an exact input schema."""
    result = []
    for key, config in MODEL_CONFIGS.items():
        metadata, error = _verify_model(key)
        if metadata is None:
            continue
        result.append(
            {
                "key": key,
                "label": config["label"],
                "model_name": metadata.get("model_name", "Model"),
                "version": metadata.get("model_version", "unknown"),
                "calibration": metadata.get("calibration_method", "none"),
            }
        )
    return result


def model_metadata(model_key: str) -> dict:
    metadata, error = _verify_model(model_key)
    if metadata is None:
        return {}
    return metadata


@st.cache_resource(show_spinner=False)
def load_predictor(model_key: str):
    """Load a checksum-validated local artifact; never accept uploaded objects."""
    config = MODEL_CONFIGS.get(model_key)
    metadata, error = _verify_model(model_key)
    if config is None or metadata is None:
        raise ValueError(error or "Selected model is unavailable.")
    # Import only when a user requests inference, so artifact absence or an
    # incompatible runtime does not prevent report pages from opening.
    from api.services.predictor import Predictor

    return Predictor(
        model_path=ROOT / config["model"],
        metadata_path=ROOT / config["metadata"],
        schema_path=ROOT / "configs/inference_schema.json",
    )


def selected_model_key() -> str:
    key = st.session_state.get("selected_model", "calibrated")
    return key if key in MODEL_CONFIGS else "calibrated"