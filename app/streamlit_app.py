"""Entry point for the research-only Streamlit dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.ui import apply_theme  # noqa: E402
from app.services.model_service import available_models  # noqa: E402

st.set_page_config(
    page_title="Heart Failure Readmission | Research Dashboard",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

with st.sidebar:
    st.markdown("## 🫀 Readmission Research")
    st.caption("30-day heart-failure readmission · research demonstration")
    theme = st.selectbox(
        "Appearance",
        options=["Dark", "Light"],
        index=0,
        key="ui_theme",
    )
    models = available_models()
    model_labels = {model["key"]: model["label"] for model in models}
    available_keys = list(model_labels)
    if available_keys:
        current = st.session_state.get("selected_model", "calibrated")
        if current not in available_keys:
            current = available_keys[0]
        selected = st.selectbox(
            "Prediction model",
            options=available_keys,
            index=available_keys.index(current),
            format_func=lambda key: model_labels[key],
            key="selected_model",
            help="Only checksum- and schema-verified artifacts are selectable.",
        )
        selected_model = next(item for item in models if item["key"] == selected)
        st.success("Checksum & schema verified", icon="✅")
        st.caption(f"{selected_model['model_name']} · {selected_model['version']}")
    else:
        st.session_state["selected_model"] = "calibrated"
        st.error("No verified model artifact is available.")

    st.divider()
    st.caption("Dataset: 12,000 rows · 36 fields")
    st.caption("Model input: 4 provisional features")
    st.warning(
        "For educational and research demonstration only. Not for clinical "
        "diagnosis, treatment, or decision-making.",
        icon="⚠️",
    )

apply_theme(theme)

dashboard_pages = [
    st.Page("pages/overview.py", title="Overview", url_path="overview", icon=":material/dashboard:", default=True),
    st.Page("pages/prediction.py", title="Risk Prediction", url_path="risk-prediction", icon=":material/monitor_heart:"),
    st.Page("pages/explainability.py", title="Explainable AI", url_path="explainability", icon=":material/search_insights:"),
    st.Page("pages/model_comparison.py", title="Model Comparison", url_path="model-comparison", icon=":material/compare_arrows:"),
    st.Page("pages/advanced_analytics.py", title="Advanced Analytics", url_path="advanced-analytics", icon=":material/analytics:"),
    st.Page("pages/scenario_simulator.py", title="What-if Simulator", url_path="scenario-simulator", icon=":material/tune:"),
    st.Page("pages/batch_prediction.py", title="Batch Prediction", url_path="batch-prediction", icon=":material/upload_file:"),
    st.Page("pages/reports.py", title="Reports & Documentation", url_path="reports", icon=":material/library_books:"),
]

navigation = st.navigation(
    {
        "Dashboard": dashboard_pages[:1],
        "Prediction": dashboard_pages[1:2] + dashboard_pages[5:7],
        "Model research": dashboard_pages[2:5],
        "Reference": dashboard_pages[7:],
    },
    position="sidebar",
)
navigation.run()