"""Single-record synthetic research prediction."""

from __future__ import annotations

import streamlit as st

from app.components.prediction_form import render_feature_controls
from app.components.risk_display import render_prediction_result
from app.components.ui import page_header, research_disclaimer
from app.services.data_service import read_json
from app.services.model_service import load_predictor, selected_model_key


def render() -> None:
    page_header(
        "Readmission risk prediction",
        "Explore a single synthetic feature profile using the verified model input schema.",
        "Prediction workspace",
    )
    research_disclaimer()
    schema = read_json("configs/inference_schema.json")
    features = schema.get("features", [])
    if not features:
        st.error("The approved inference schema is missing or invalid.")
        return

    st.caption(
        "Controls use model-accepted values, not medically validated ranges. "
        "Reference defaults are aggregate training-derived values, not a patient."
    )
    submitted_values = {}
    with st.form("single_prediction_form", clear_on_submit=False):
        submitted_values = render_feature_controls(features, key_prefix="prediction")
        submitted = st.form_submit_button("Run research prediction", type="primary")

    if not submitted:
        return
    try:
        with st.spinner("Validating inputs and evaluating the local model…"):
            predictor = load_predictor(selected_model_key())
            result = predictor.predict([submitted_values], explain=True)[0]
    except Exception:
        st.error(
            "Prediction could not be completed. The selected model may be "
            "missing, incompatible with this runtime, or unable to validate the input."
        )
        return

    st.markdown("### Prediction result")
    render_prediction_result(result)
    explanation = result.get("explanation") or {}
    items = explanation.get("items", [])
    if items:
        st.markdown("### Local model sensitivity")
        st.caption(
            "One-feature-at-a-time reference substitution versus aggregate "
            "training-reference values. This is not SHAP, is not additive, "
            "and does not describe causal effects."
        )
        st.dataframe(items, hide_index=True, width="stretch")
    if explanation.get("limitations"):
        st.caption(explanation["limitations"])


render()