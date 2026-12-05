"""Non-causal what-if comparison for eligible synthetic model inputs."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app.components.prediction_form import render_feature_controls
from app.components.risk_display import render_probability_comparison
from app.components.ui import page_header, plotly_layout, research_disclaimer
from app.services.data_service import read_json
from app.services.model_service import load_predictor, selected_model_key


def _explanation_frame(result: dict):
    items = (result.get("explanation") or {}).get("items", [])
    return items if items else None


def render() -> None:
    page_header(
        "What-if scenario simulator",
        "Compare two hypothetical feature profiles without interpreting changes as interventions or treatment effects.",
        "Scenario analysis",
    )
    research_disclaimer()
    st.warning(
        "Changing an input does not establish a causal effect, medical treatment "
        "benefit, or a real patient's outcome. Use synthetic examples only."
    )
    schema = read_json("configs/inference_schema.json")
    features = schema.get("features", [])
    if not features:
        st.error("The approved inference schema is unavailable.")
        return

    baseline: dict[str, object] = {}
    scenario: dict[str, object] = {}
    with st.form("scenario_comparison_form", clear_on_submit=False):
        left, right = st.columns(2)
        with left:
            st.markdown("### Original profile")
            baseline = render_feature_controls(
                features,
                key_prefix="scenario_original",
                columns_per_group=1,
            )
        with right:
            st.markdown("### Modified profile")
            scenario = render_feature_controls(
                features,
                key_prefix="scenario_modified",
                columns_per_group=1,
            )
        submitted = st.form_submit_button("Compare hypothetical predictions", type="primary")

    if not submitted:
        return
    try:
        with st.spinner("Evaluating both profiles…"):
            predictor = load_predictor(selected_model_key())
            original_result = predictor.predict([baseline], explain=True)[0]
            modified_result = predictor.predict([scenario], explain=True)[0]
    except Exception:
        st.error(
            "Scenario comparison could not be completed. Check the selected "
            "model and supported feature values."
        )
        return

    original_probability = float(original_result["probability"])
    modified_probability = float(modified_result["probability"])
    difference = modified_probability - original_probability
    st.markdown("### Comparison")
    render_probability_comparison(original_probability, modified_probability)
    st.metric("Probability difference", f"{difference:+.1%}")
    changed = [
        {
            "Feature": name,
            "Original": baseline.get(name),
            "Modified scenario": scenario.get(name),
        }
        for name in baseline
        if baseline.get(name) != scenario.get(name)
    ]
    if changed:
        st.dataframe(changed, hide_index=True, width="stretch")
    else:
        st.info("No feature values changed between the two profiles.")

    warnings = sorted(set((original_result.get("warnings") or []) + (modified_result.get("warnings") or [])))
    if warnings:
        for warning in warnings:
            st.warning(warning)
    else:
        st.caption("Neither profile returned an empirical-support warning.")

    original_effects = _explanation_frame(original_result)
    modified_effects = _explanation_frame(modified_result)
    if original_effects and modified_effects:
        effect_left, effect_right = st.columns(2)
        for container, title, effects in [
            (effect_left, "Original reference sensitivities", original_effects),
            (effect_right, "Modified reference sensitivities", modified_effects),
        ]:
            with container:
                st.markdown(f"#### {title}")
                frame = pd.DataFrame(effects)
                value_col = "probability_delta_vs_reference"
                fig = px.bar(
                    frame.sort_values(value_col),
                    x=value_col,
                    y="feature",
                    orientation="h",
                    labels={
                        value_col: "Probability delta vs reference",
                        "feature": "Feature",
                    },
                    color=value_col,
                    color_continuous_scale=["#4c8da8", "#bdc9d2", "#d67a74"],
                )
                fig.update_layout(title="One-feature reference substitution")
                st.plotly_chart(
                    plotly_layout(fig, height=330),
                    width="stretch",
                    key=f"scenario_effects_{title}",
                )
    st.caption(
        "Local bars are one-feature-at-a-time substitutions against the model's "
        "training reference. They are not SHAP, are non-additive, and do not establish causality."
    )
    st.caption(
        f"Model version {original_result.get('model_version', 'unknown')} · "
        "probabilities are model outputs, not clinical outcome estimates."
    )


render()