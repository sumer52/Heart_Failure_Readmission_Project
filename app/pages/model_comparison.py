"""Saved benchmark comparison with separate compatible-artifact controls."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from app.components.ui import page_header, plotly_layout, research_disclaimer
from app.services.data_service import read_csv
from app.services.model_service import available_models


def render() -> None:
    page_header(
        "Model comparison",
        "Compare saved benchmark results while keeping incompatible historical experiments clearly separated.",
        "Benchmark evidence",
    )
    research_disclaimer(compact=True)
    benchmark = read_csv("reports/model_comparison/model_comparison.csv")
    cv = read_csv("reports/model_comparison/cv_selection.csv")
    if benchmark.empty:
        st.info("The saved model-comparison benchmark is unavailable.")
        return

    st.caption(
        "All rows below belong to the saved four-feature benchmark and use the "
        "same internal split protocol. Test metrics are descriptive; model selection "
        "used training-only cross-validation."
    )
    metric_options = {
        "ROC-AUC": "Test_ROC_AUC",
        "Average precision": "Test_Average_Precision",
        "Accuracy": "Test_Accuracy",
        "Precision": "Test_Precision",
        "Recall": "Test_Recall",
        "F1": "Test_F1",
        "Brier score": "Test_Brier_Score",
    }
    selected_metric = st.selectbox("Chart metric", list(metric_options))
    metric_column = metric_options[selected_metric]
    if metric_column in benchmark.columns and "Model" in benchmark:
        sorted_frame = benchmark.sort_values(metric_column, ascending=selected_metric == "Brier score")
        fig = px.bar(
            sorted_frame,
            x=metric_column,
            y="Model",
            orientation="h",
            color="Selected_By_CV" if "Selected_By_CV" in sorted_frame else None,
            color_discrete_map={True: "#33b7b1", False: "#4c8da8"},
            labels={metric_column: selected_metric, "Model": "Model family"},
            title=f"Saved held-out {selected_metric} by model",
            hover_data={
                "Best_CV_ROC_AUC": ":.4f",
                "CV_Std": ":.4f",
                "Trials": True,
            },
        )
        st.plotly_chart(plotly_layout(fig, height=440), width="stretch")

    columns = [
        "Model",
        "Best_CV_ROC_AUC",
        "CV_Std",
        "Test_Accuracy",
        "Test_Precision",
        "Test_Recall",
        "Test_F1",
        "Test_ROC_AUC",
        "Test_Average_Precision",
        "Test_Brier_Score",
        "Selected_By_CV",
    ]
    available_columns = [name for name in columns if name in benchmark.columns]
    display = benchmark[available_columns].copy()
    numeric = [name for name in display.columns if name != "Model" and name != "Selected_By_CV"]
    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        column_config={
            name: st.column_config.NumberColumn(name.replace("_", " "), format="%.4f")
            for name in numeric
        },
    )

    with st.expander("Training configuration and cross-validation summary"):
        if not cv.empty:
            config_columns = [
                name
                for name in [
                    "Model",
                    "Best_CV_ROC_AUC",
                    "CV_Std",
                    "Trials_Completed",
                    "Selection_Uses_Test",
                    "Best_Params_JSON",
                ]
                if name in cv.columns
            ]
            st.dataframe(cv[config_columns], hide_index=True, width="stretch")
            st.caption(
                "The saved training configuration contains fold-only model selection; "
                "test-set results were not used to choose the winning benchmark model."
            )
        else:
            st.info("Cross-validation configuration summary is not available.")

    st.markdown("### Prediction-ready artifacts")
    models = available_models()
    if models:
        st.dataframe(
            [
                {
                    "Model": item["label"],
                    "Version": item["version"],
                    "Calibration": item["calibration"],
                    "Selection": "Available for inference",
                }
                for item in models
            ],
            hide_index=True,
            width="stretch",
        )
    else:
        st.warning("No model artifacts passed integrity and schema checks.")
    st.caption(
        "Other benchmark families have saved evaluation results but no compatible "
        "prediction artifact in this project snapshot; they cannot be selected for inference."
    )

    calibration = read_csv("reports/evaluation/calibration_test_metrics.csv")
    if not calibration.empty:
        st.markdown("### Calibration comparison")
        st.dataframe(calibration, hide_index=True, width="stretch")
        st.caption(
            "Calibration method selection used cross-fitted training Brier scores. "
            "The isotonic method was selected by that rule; calibration did not "
            "improve the base model's held-out Brier score."
        )

    st.warning(
        "Do not treat small metric differences as evidence of clinical superiority. "
        "The internal random holdout is already consumed."
    )


render()