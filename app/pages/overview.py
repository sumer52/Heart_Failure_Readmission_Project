"""Overview and measured project evidence."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from app.components.ui import page_header, plotly_layout, research_disclaimer
from app.services.data_service import read_csv, read_json
from app.services.model_service import model_metadata, selected_model_key


def _metrics(metadata: dict, model_key: str) -> dict:
    if model_key == "calibrated":
        return metadata.get("calibrated_test_metrics", {})
    return metadata.get("test_metrics", {})


def render() -> None:
    page_header(
        "Heart Failure 30-Day Readmission",
        "A measured, research-only machine-learning dashboard for exploring the supplied dataset and model evidence.",
        "Clinical analytics · research prototype",
    )
    research_disclaimer(compact=True)

    model_key = selected_model_key()
    metadata = model_metadata(model_key)
    metrics = _metrics(metadata, model_key)
    validation = read_json("reports/data_quality/validation_summary.json")
    checks = validation.get("checks", {})
    balance = read_csv("reports/data_quality/class_balance.csv")

    top = st.columns(4)
    top[0].metric("Dataset rows", f"{checks.get('row_count', 12000):,}")
    top[1].metric("Dataset fields", str(checks.get("observed_column_count", 36)))
    top[2].metric("Model inputs", str(len(metadata.get("feature_names_in_order", [])) or 4))
    top[3].metric("Evaluation status", "Internal holdout · n=2,400")

    st.markdown("### Selected model performance")
    if metrics:
        test_rows = [
            ("Accuracy", metrics.get("accuracy", metrics.get("Accuracy"))),
            ("Precision", metrics.get("precision", metrics.get("Precision"))),
            ("Recall", metrics.get("recall", metrics.get("Recall"))),
            ("F1", metrics.get("f1", metrics.get("F1"))),
            ("ROC-AUC", metrics.get("roc_auc", metrics.get("ROC_AUC"))),
        ]
        cols = st.columns(5)
        for col, (label, value) in zip(cols, test_rows):
            col.metric(label, f"{float(value):.3f}" if value is not None else "—")
        st.caption(
            f"{metadata.get('model_name', 'Model')} · {metadata.get('model_version', 'unknown')} "
            f"· threshold {metadata.get('threshold', 0.5):.2f} · "
            f"{metadata.get('calibration_method', 'uncalibrated')} probabilities"
        )
    else:
        st.error("No verified performance metrics were found for the selected model.")

    left, right = st.columns([1.05, 1])
    with left:
        st.markdown("### Target distribution")
        if not balance.empty and {"Class", "Count"}.issubset(balance.columns):
            labels = balance["Class"].map(
                {0: "Not readmitted within 30 days", 1: "Readmitted within 30 days"}
            ).fillna(balance["Class"].astype(str))
            fig = px.bar(
                x=labels,
                y=balance["Count"],
                color=labels,
                color_discrete_sequence=["#4c8da8", "#33b7b1"],
                labels={"x": "Observed label", "y": "Records"},
                text=balance["Count"],
            )
            fig.update_layout(showlegend=False, title="Observed class counts")
            st.plotly_chart(plotly_layout(fig, height=340), width="stretch")
        else:
            st.info("Saved target-distribution aggregate is unavailable.")
    with right:
        st.markdown("### Project snapshot")
        st.markdown(
            """
            - **Observed dataset:** 12,000 rows and 36 fields
            - **Target:** `Readmitted_30_Days` (8,400 class 0; 3,600 class 1)
            - **Inference schema:** 4 features; identifiers and target are excluded
            - **Validation:** stratified random 80/20 internal split
            - **Calibration:** isotonic selected from cross-fitted training Brier score
            """
        )
        st.info(
            "The held-out test split has already been evaluated. Its results are "
            "descriptive and must not be reused for tuning."
        )

    st.markdown("### Research limitations")
    st.markdown(
        """
        The dataset's source, collection period, licensing, feature meanings, units,
        and measurement timing are not verified. The four model features are
        provisional. No external or temporal validation, clinical utility, or
        clinical approval is established. Calibration did not improve the
        uncalibrated model's held-out Brier score.
        """
    )


render()