"""Reusable visual and research-safety components."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
DISCLAIMER = (
    "For educational and research demonstration only. Not for clinical "
    "diagnosis, treatment, or decision-making."
)


def apply_theme(theme: str) -> None:
    """Apply restrained visual styling without changing Streamlit behavior."""
    dark = theme == "Dark"
    background = "#0b1220" if dark else "#f5f7fa"
    surface = "#111c2e" if dark else "#ffffff"
    text = "#e7eef8" if dark else "#142033"
    muted = "#9aaec5" if dark else "#53657a"
    border = "#26364b" if dark else "#d9e1eb"
    accent = "#3cc9c4"
    st.markdown(
        f"""
        <style>
        :root {{
          color-scheme: {"dark" if dark else "light"};
          --hf-bg: {background};
          --hf-surface: {surface};
          --hf-text: {text};
          --hf-muted: {muted};
          --hf-border: {border};
          --hf-accent: {accent};
        }}
        .stApp {{ background: var(--hf-bg); color: var(--hf-text); }}
        .stApp, .stApp p, .stApp label, .stApp li {{
          color: var(--hf-text);
        }}
        .stApp h1, .stApp h2, .stApp h3 {{
          color: var(--hf-text); letter-spacing: -0.025em;
        }}
        .stApp h1 {{ font-size: clamp(1.75rem, 4vw, 2.55rem); }}
        [data-testid="stSidebar"] {{
          background: var(--hf-surface);
          border-right: 1px solid var(--hf-border);
        }}
        [data-testid="stMetric"] {{
          background: var(--hf-surface);
          border: 1px solid var(--hf-border);
          border-radius: 12px;
          padding: 0.85rem 1rem;
        }}
        [data-testid="stMetricLabel"] {{ color: var(--hf-muted); }}
        [data-testid="stMetricValue"] {{ color: var(--hf-text); }}
        div[data-testid="stVerticalBlockBorderWrapper"] {{
          border-radius: 12px;
        }}
        .hf-eyebrow {{
          color: var(--hf-accent); font-size: .75rem; font-weight: 700;
          letter-spacing: .12em; text-transform: uppercase;
          margin: 0 0 .35rem 0;
        }}
        .hf-muted {{ color: var(--hf-muted); font-size: .92rem; }}
        .hf-card {{
          background: var(--hf-surface);
          border: 1px solid var(--hf-border);
          border-radius: 12px;
          padding: 1rem 1.1rem;
        }}
        @media (max-width: 768px) {{
          .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
          .stApp h1 {{ line-height: 1.15; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, description: str, eyebrow: str = "Research dashboard") -> None:
    st.markdown(f'<p class="hf-eyebrow">{eyebrow}</p>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="hf-muted">{description}</p>', unsafe_allow_html=True)


def research_disclaimer(compact: bool = False) -> None:
    st.warning(DISCLAIMER, icon="⚠️")
    if not compact:
        st.caption(
            "Use synthetic demonstration values only. Do not enter real patient "
            "information. Uploaded files are processed in memory and are not "
            "written to disk or logged by this application."
        )


def empty_state(message: str, detail: str | None = None) -> None:
    st.info(message)
    if detail:
        st.caption(detail)


def plotly_layout(fig, theme: str | None = None, *, height: int = 380):
    """Set shared chart colors and responsive presentation."""
    theme = theme or st.session_state.get("ui_theme", "Dark")
    dark = theme == "Dark"
    text = "#e7eef8" if dark else "#142033"
    muted = "#9aaec5" if dark else "#53657a"
    surface = "#111c2e" if dark else "#ffffff"
    grid = "#26364b" if dark else "#e3e8ef"
    fig.update_layout(
        height=height,
        template="plotly_dark" if dark else "plotly_white",
        paper_bgcolor=surface,
        plot_bgcolor=surface,
        font={"family": "Inter, Arial, sans-serif", "color": text, "size": 13},
        margin={"l": 44, "r": 22, "t": 48, "b": 44},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        hoverlabel={"font": {"color": text}},
    )
    fig.update_xaxes(gridcolor=grid, zerolinecolor=grid, tickfont={"color": muted})
    fig.update_yaxes(gridcolor=grid, zerolinecolor=grid, tickfont={"color": muted})
    return fig


def show_artifact_status(label: str, path: Path) -> None:
    if path.is_file():
        st.caption(f"Available artifact · {label}")
    else:
        st.info(f"{label} is not present in this project snapshot.")