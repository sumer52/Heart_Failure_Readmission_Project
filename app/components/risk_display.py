"""Prediction result and support-warning presentation."""

from __future__ import annotations

from datetime import datetime, timezone

import plotly.graph_objects as go
import streamlit as st

from app.components.ui import plotly_layout


def render_prediction_result(result: dict, *, prefix: str = "") -> None:
    cols = st.columns(3)
    cols[0].metric("Predicted probability", f"{result['probability']:.1%}")
    cols[1].metric("Demonstration threshold", f"{result['threshold']:.2f}")
    cols[2].metric(
        "Threshold flag",
        "Above threshold" if result.get("research_flag") else "Below threshold",
    )
    category = result.get("risk_category")
    if category:
        st.info(f"Research quantile band: **{category}** — not a clinical risk category.")
    st.caption(
        f"{result.get('model_name', 'Model')} · {result.get('model_version', 'unknown')} "
        f"· generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
    )
    warnings = result.get("warnings") or []
    if warnings:
        for warning in warnings:
            st.warning(warning)
    else:
        st.success("No empirical-support warning was returned.")
    st.caption(result.get("uncertainty_note", ""))


def render_probability_comparison(original: float, modified: float) -> None:
    difference = modified - original
    fig = go.Figure()
    fig.add_bar(
        x=["Original", "Modified scenario"],
        y=[original, modified],
        marker_color=["#4c8da8", "#33b7b1"],
        text=[f"{original:.1%}", f"{modified:.1%}"],
        textposition="outside",
        hovertemplate="%{x}<br>Predicted probability: %{y:.1%}<extra></extra>",
    )
    fig.update_yaxes(title="Predicted probability", range=[0, 1], tickformat=".0%")
    fig.update_layout(title=f"Probability difference: {difference:+.1%}", showlegend=False)
    st.plotly_chart(plotly_layout(fig, height=340), width="stretch")