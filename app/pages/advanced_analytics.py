"""Interactive evaluation charts based only on saved evidence."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from app.components.ui import page_header, plotly_layout, research_disclaimer
from app.services.data_service import read_csv
from app.services.model_service import model_metadata, selected_model_key


def _metric(metadata: dict, key: str) -> float | None:
    raw = metadata.get("calibrated_test_metrics", {}) if selected_model_key() == "calibrated" else metadata.get("test_metrics", {})
    candidates = {
        "accuracy": ("accuracy", "Accuracy"),
        "precision": ("precision", "Precision"),
        "recall": ("recall", "Recall"),
        "f1": ("f1", "F1"),
        "roc_auc": ("roc_auc", "ROC_AUC"),
        "brier_score": ("brier_score", "Brier_Score"),
        "tn": ("tn", "TN"),
        "fp": ("fp", "FP"),
        "fn": ("fn", "FN"),
        "tp": ("tp", "TP"),
    }
    return next((raw.get(name) for name in candidates[key] if raw.get(name) is not None), None)


def _confusion_matrix(metadata: dict):
    keys = ["tn", "fp", "fn", "tp"]
    values = [_metric(metadata, key) for key in keys]
    if any(value is None for value in values):
        st.info("A saved confusion matrix is unavailable for this selected model.")
        return
    tn, fp, fn, tp = [int(value) for value in values]
    fig = go.Figure(
        data=go.Heatmap(
            z=[[tn, fp], [fn, tp]],
            x=["Predicted 0", "Predicted 1"],
            y=["Observed 0", "Observed 1"],
            colorscale=[[0, "#18324a"], [0.55, "#287c87"], [1, "#33b7b1"]],
            text=[[tn, fp], [fn, tp]],
            texttemplate="%{text:,}",
            hovertemplate="%{y}<br>%{x}<br>Records: %{z:,}<extra></extra>",
            showscale=False,
        )
    )
    fig.update_layout(title="Held-out confusion matrix · threshold 0.50")
    fig.update_yaxes(autorange="reversed", title="")
    fig.update_xaxes(title="")
    st.plotly_chart(plotly_layout(fig, height=350), width="stretch")
    cols = st.columns(2)
    cols[0].metric("False positives", f"{fp:,}")
    cols[1].metric("False negatives", f"{fn:,}")


def _feature_summary_chart():
    summary = read_csv("reports/data_quality/eda_numeric_summary.csv")
    wanted = [
        "Age",
        "Previous_HF_Admissions",
        "Previous_Hospital_Admissions",
    ]
    if summary.empty or "Feature" not in summary.columns:
        st.info("Saved feature summary data is unavailable.")
        return
    subset = summary[summary["Feature"].isin(wanted)].set_index("Feature")
    if subset.empty or not {"min", "25%", "50%", "75%", "max"}.issubset(subset.columns):
        st.info("Required quartile summaries for model features are unavailable.")
        return
    fig = make_subplots(
        rows=1,
        cols=len(subset),
        subplot_titles=list(subset.index),
        shared_yaxes=False,
        horizontal_spacing=0.12,
    )
    for column, (feature, row) in enumerate(subset.iterrows(), start=1):
        fig.add_trace(
            go.Box(
                x=[feature],
                q1=[float(row["25%"])],
                median=[float(row["50%"])],
                q3=[float(row["75%"])],
                lowerfence=[float(row["min"])],
                upperfence=[float(row["max"])],
                name=feature,
                boxpoints=False,
                showlegend=False,
                marker_color="#33b7b1",
                hovertemplate=(
                    f"{feature}<br>Q1: {float(row['25%']):.2f}"
                    f"<br>Median: {float(row['50%']):.2f}"
                    f"<br>Q3: {float(row['75%']):.2f}<extra></extra>"
                ),
            ),
            row=1,
            col=column,
        )
        fig.update_xaxes(title_text="Empirical summary", row=1, col=column)
        fig.update_yaxes(title_text="Value · source units unverified", row=1, col=column)
    fig.update_layout(title="Model-input quartiles and observed range", showlegend=False)
    st.plotly_chart(plotly_layout(fig, height=380), width="stretch")
    st.caption(
        "Boxes show saved 25th, 50th, and 75th percentiles; whiskers show observed "
        "minimum and maximum. The source units and measurement semantics are not verified."
    )


def render() -> None:
    page_header(
        "Advanced analytics",
        "Explore saved internal-holdout curves, calibration, threshold validation, errors, and data summaries.",
        "Evaluation workspace",
    )
    research_disclaimer(compact=True)
    metadata = model_metadata(selected_model_key())
    st.caption(
        f"Selected inference model: {metadata.get('model_name', 'unavailable')} · "
        f"{metadata.get('model_version', 'unknown')}. Curve, calibration, and threshold "
        "artifacts below refer to the saved calibrated-model evaluation."
    )

    tabs = st.tabs(
        ["Discrimination", "Errors", "Calibration", "Thresholds", "Dataset & subgroups"]
    )
    with tabs[0]:
        roc = read_csv("reports/evaluation/roc_curve_points.csv")
        pr = read_csv("reports/evaluation/precision_recall_curve_points.csv")
        left, right = st.columns(2)
        if not roc.empty and {"false_positive_rate", "true_positive_rate"}.issubset(roc.columns):
            fig = go.Figure()
            fig.add_scatter(
                x=roc["false_positive_rate"],
                y=roc["true_positive_rate"],
                mode="lines",
                name="Calibrated CatBoost",
                line={"color": "#33b7b1", "width": 3},
                hovertemplate="FPR %{x:.3f}<br>TPR %{y:.3f}<extra></extra>",
            )
            fig.add_scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Chance reference",
                line={"color": "#728096", "dash": "dash"},
                hoverinfo="skip",
            )
            fig.update_layout(title="ROC curve · internal holdout", xaxis_title="False-positive rate", yaxis_title="True-positive rate")
            with left:
                st.plotly_chart(plotly_layout(fig), width="stretch")
                st.caption("ROC-AUC measures ranking discrimination across thresholds.")
        else:
            with left:
                st.info("Saved ROC curve points are unavailable.")
        if not pr.empty and {"recall", "precision"}.issubset(pr.columns):
            fig = go.Figure()
            fig.add_scatter(
                x=pr["recall"],
                y=pr["precision"],
                mode="lines",
                name="Calibrated CatBoost",
                line={"color": "#4c8da8", "width": 3},
                hovertemplate="Recall %{x:.3f}<br>Precision %{y:.3f}<extra></extra>",
            )
            fig.update_layout(title="Precision–recall curve · internal holdout", xaxis_title="Recall", yaxis_title="Precision")
            with right:
                st.plotly_chart(plotly_layout(fig), width="stretch")
                st.caption("Average precision summarizes precision across recall levels.")
        else:
            with right:
                st.info("Saved precision–recall curve points are unavailable.")

    with tabs[1]:
        _confusion_matrix(metadata)
        st.caption(
            "False positives and false negatives are aggregate counts only. "
            "No row-level records are displayed."
        )

    with tabs[2]:
        reliability = read_csv("reports/evaluation/calibration_reliability.csv")
        calibration_metrics = read_csv("reports/evaluation/calibration_test_metrics.csv")
        if not reliability.empty:
            fig = go.Figure()
            for method, frame in reliability.groupby("Method"):
                fig.add_scatter(
                    x=frame["Mean_Predicted_Probability"],
                    y=frame["Observed_Event_Rate"],
                    mode="lines+markers",
                    name=str(method),
                    hovertemplate=(
                        f"{method}<br>Mean predicted: "
                        "%{x:.1%}<br>Observed rate: %{y:.1%}<extra></extra>"
                    ),
                )
            fig.add_scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Perfect calibration",
                line={"color": "#728096", "dash": "dash"},
            )
            fig.update_layout(
                title="Reliability curves · held-out evaluation",
                xaxis_title="Mean predicted probability",
                yaxis_title="Observed event rate",
            )
            st.plotly_chart(plotly_layout(fig), width="stretch")
        else:
            st.info("Saved calibration reliability points are unavailable.")
        if not calibration_metrics.empty:
            st.dataframe(calibration_metrics, hide_index=True, width="stretch")
        st.caption(
            "A Brier score combines calibration and discrimination. Isotonic was "
            "selected by cross-fitted training Brier score; neither calibration "
            "nor probabilities are clinically validated."
        )

    with tabs[3]:
        oof = read_csv("reports/evaluation/threshold_validation_oof.csv")
        test = read_csv("reports/evaluation/threshold_test_evaluation.csv")
        if not oof.empty and "threshold" in oof:
            oof = oof.sort_values("threshold")
            thresholds = sorted(float(value) for value in oof["threshold"].dropna().unique())
            default = min(thresholds, key=lambda value: abs(value - 0.5))
            chosen = st.select_slider(
                "Hypothetical threshold · cross-fitted training predictions only",
                options=thresholds,
                value=default,
                format_func=lambda value: f"{value:.3f}",
            )
            row = oof.iloc[(oof["threshold"] - chosen).abs().argsort()[:1]].iloc[0]
            metric_cols = st.columns(4)
            for col, label, key in zip(
                metric_cols,
                ["Precision", "Recall", "F1", "Flag rate"],
                ["precision", "recall", "f1", "predicted_positive_rate"],
            ):
                value = row.get(key)
                col.metric(label, f"{float(value):.3f}" if value is not None else "—")
            fig = go.Figure()
            for name, color in [
                ("precision", "#4c8da8"),
                ("recall", "#33b7b1"),
                ("f1", "#d6a85f"),
                ("predicted_positive_rate", "#ac83c6"),
            ]:
                if name in oof:
                    fig.add_scatter(
                        x=oof["threshold"],
                        y=oof[name],
                        mode="lines",
                        name=name.replace("_", " ").title(),
                        line={"color": color},
                    )
            fig.add_vline(x=chosen, line_dash="dash", line_color="#e68a77")
            fig.update_layout(title="Threshold trade-offs · training OOF only", xaxis_title="Threshold", yaxis_title="Metric")
            st.plotly_chart(plotly_layout(fig), width="stretch")
        else:
            st.info("Saved cross-fitted training threshold table is unavailable.")
        st.caption(
            "The interactive selector reads cross-fitted training predictions only. "
            "Thresholds shown below were chosen on training validation and then "
            "evaluated on the already-consumed holdout; the holdout was not optimized."
        )
        if not test.empty:
            st.dataframe(test, hide_index=True, width="stretch")

    with tabs[4]:
        balance = read_csv("reports/data_quality/class_balance.csv")
        if not balance.empty and {"Class", "Count"}.issubset(balance.columns):
            st.markdown("#### Target class counts")
            fig = go.Figure(
                go.Bar(
                    x=balance["Class"].astype(str),
                    y=balance["Count"],
                    marker_color=["#4c8da8", "#33b7b1"],
                    hovertemplate="Class %{x}<br>Records %{y:,}<extra></extra>",
                )
            )
            fig.update_layout(title="Observed target distribution", xaxis_title="Readmitted_30_Days", yaxis_title="Records")
            st.plotly_chart(plotly_layout(fig, height=310), width="stretch")
        else:
            st.info("Saved class distribution is unavailable.")
        st.markdown("#### Eligible model-feature summaries")
        _feature_summary_chart()
        subgroup = read_csv("reports/fairness/subgroup_metrics.csv")
        if not subgroup.empty:
            st.markdown("#### Descriptive subgroup metrics")
            st.dataframe(subgroup, hide_index=True, width="stretch")
            st.warning(
                "Subgroup figures are descriptive internal-split results, not a "
                "fairness certification or evidence of equal harms."
            )


render()