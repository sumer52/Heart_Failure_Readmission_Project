"""Existing explainability evidence with explicit scope and limitations."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from app.components.ui import page_header, plotly_layout, research_disclaimer, show_artifact_status
from app.services.data_service import ROOT, read_csv, read_json


def render() -> None:
    page_header(
        "Explainable AI",
        "Review the saved global, local-reference, permutation, and partial-dependence artifacts.",
        "Model interpretation",
    )
    research_disclaimer(compact=True)
    summary = read_json("reports/explainability/explainability_summary.json")
    global_importance = read_csv("reports/explainability/shap_global_importance.csv")
    comparison = read_csv("reports/explainability/feature_importance_comparison.csv")
    local = read_json("reports/explainability/local_reference_explanation.json")
    stability = read_json("reports/explainability/explanation_stability.json")

    if summary:
        st.info(
            f"Saved SHAP artifacts: {summary.get('explainer', 'unknown')} · "
            f"sample n={summary.get('explanation_sample_size', '—')} · "
            f"output space: {summary.get('output_space', 'not documented')}."
        )
    else:
        st.info("No saved SHAP metadata was found in this project snapshot.")

    shap_path = ROOT / "reports/explainability/shap_summary.png"
    show_artifact_status("SHAP summary plot", shap_path)
    if shap_path.is_file():
        st.image(
            str(shap_path),
            caption=(
                "Global SHAP summary for the saved base CatBoost model. "
                "The output scale is not a clinical effect."
            ),
            width="stretch",
        )

    if not global_importance.empty and {
        "Feature",
        "Mean_Absolute_SHAP",
    }.issubset(global_importance.columns):
        st.markdown("### Global SHAP feature importance")
        st.caption(
            "Mean absolute contribution magnitude in the saved explainer output "
            "space. Importance describes model behavior, not causality."
        )
        ordered = global_importance.sort_values("Mean_Absolute_SHAP")
        fig = px.bar(
            ordered,
            x="Mean_Absolute_SHAP",
            y="Feature",
            orientation="h",
            labels={
                "Mean_Absolute_SHAP": "Mean absolute SHAP value",
                "Feature": "Model input",
            },
            color_discrete_sequence=["#33b7b1"],
            title="Mean absolute SHAP value by feature",
        )
        st.plotly_chart(plotly_layout(fig, height=360), width="stretch")
    else:
        st.info("Global SHAP importance data is not available.")

    if not comparison.empty:
        st.markdown("### Other saved importance methods")
        tabs = st.tabs(["Permutation importance", "Native model importance"])
        with tabs[0]:
            if "Permutation_Importance_Mean" in comparison:
                fig = px.bar(
                    comparison.sort_values("Permutation_Importance_Mean"),
                    x="Permutation_Importance_Mean",
                    y="Feature",
                    orientation="h",
                    error_x="Permutation_Importance_Std"
                    if "Permutation_Importance_Std" in comparison
                    else None,
                    labels={
                        "Permutation_Importance_Mean": "ROC-AUC decrease after permutation",
                        "Feature": "Model input",
                    },
                    color_discrete_sequence=["#4c8da8"],
                    title="Saved permutation importance",
                )
                st.plotly_chart(plotly_layout(fig, height=350), width="stretch")
                st.caption(
                    "Permutation importance uses the already-consumed holdout. "
                    "It is an exploratory model diagnostic, not a future test."
                )
            else:
                st.info("Permutation importance artifact is unavailable.")
        with tabs[1]:
            if "Native_Importance" in comparison:
                fig = px.bar(
                    comparison.sort_values("Native_Importance"),
                    x="Native_Importance",
                    y="Feature",
                    orientation="h",
                    labels={"Native_Importance": "Model-native importance", "Feature": "Model input"},
                    color_discrete_sequence=["#6f9f81"],
                    title="Saved native model importance",
                )
                st.plotly_chart(plotly_layout(fig, height=350), width="stretch")
                st.caption("Native importance scales are model-specific and not directly comparable to SHAP.")
            else:
                st.info("Native importance artifact is unavailable.")

    st.markdown("### Local reference explanation")
    if local:
        st.caption(
            f"Constructed reference profile · predicted probability "
            f"{float(local.get('predicted_probability', 0)):.1%} · "
            f"saved output: {local.get('attribution_output_space', 'not specified')}."
        )
        st.caption(local.get("input_profile_type", "No input-profile description is available."))
        contributions = local.get("most_influential_features", [])
        if contributions:
            fig = px.bar(
                contributions,
                x="signed_contribution",
                y="feature",
                orientation="h",
                labels={"signed_contribution": "Signed model contribution", "feature": "Model input"},
                color="signed_contribution",
                color_continuous_scale=["#4c8da8", "#c5d4df", "#d67a74"],
                title="Saved local explanation for a constructed reference profile",
            )
            st.plotly_chart(plotly_layout(fig, height=340), width="stretch")
        st.warning(local.get("limitations", "The saved explanation has research-only limitations."))
    else:
        st.info("No saved local reference explanation is available.")

    pdp_path = ROOT / "reports/explainability/pdp_ice.png"
    st.markdown("### Partial dependence and ICE")
    show_artifact_status("PDP/ICE plot", pdp_path)
    if pdp_path.is_file():
        st.image(
            str(pdp_path),
            caption="Exploratory partial dependence and ICE; these curves do not establish causality.",
            width="stretch",
        )
    if stability:
        st.caption(
            f"Explanation stability: {stability.get('runs', 0)} repeated fits. "
            f"{stability.get('warning', '')}"
        )
    st.warning(
        "Explanations depend on the fitted model, reference sample, and provisional "
        "features. They do not prove causality, clinical relevance, or individual certainty."
    )


render()