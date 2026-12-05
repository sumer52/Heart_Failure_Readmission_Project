"""Schema-driven, non-identifying patient-feature demonstration controls."""

from __future__ import annotations

import streamlit as st


def feature_groups(features: list[dict]) -> list[tuple[str, list[dict]]]:
    grouped = {
        "Demographic features": [],
        "Admission history": [],
        "Other approved inputs": [],
    }
    for spec in features:
        if spec["name"] in {"Age", "Gender"}:
            grouped["Demographic features"].append(spec)
        elif "Admission" in spec["name"]:
            grouped["Admission history"].append(spec)
        else:
            grouped["Other approved inputs"].append(spec)
    return [(name, items) for name, items in grouped.items() if items]


def render_feature_controls(
    features: list[dict],
    *,
    key_prefix: str,
    columns_per_group: int = 2,
) -> dict[str, object]:
    """Generate controls from the approved model schema and its value contract."""
    values: dict[str, object] = {}
    for group_name, group_features in feature_groups(features):
        st.markdown(f"#### {group_name}")
        columns = st.columns(columns_per_group)
        for index, spec in enumerate(group_features):
            name = spec["name"]
            label = name.replace("_", " ")
            with columns[index % columns_per_group]:
                help_text = spec.get("note", "")
                if spec["kind"] == "numeric":
                    if spec.get("input_type") == "integer":
                        empirical = (
                            f"Observed range {spec.get('observed_min', '—')}–"
                            f"{spec.get('observed_max', '—')}; empirical only."
                        )
                        missing = st.checkbox(
                            f"{label} unavailable",
                            key=f"{key_prefix}_missing_{name}",
                            help="Leave blank only when the input is unavailable.",
                        )
                        value = st.number_input(
                            label,
                            min_value=0,
                            value=max(0, int(spec.get("reference_value", 0))),
                            step=1,
                            key=f"{key_prefix}_{name}",
                            help=f"{help_text} {empirical}",
                            disabled=missing,
                        )
                    else:
                        missing = st.checkbox(
                            f"{label} unavailable",
                            key=f"{key_prefix}_missing_{name}",
                            help="Leave blank only when the input is unavailable.",
                        )
                        value = st.number_input(
                            label,
                            min_value=0.0,
                            value=max(0.0, float(spec.get("reference_value", 0.0))),
                            step=0.1,
                            key=f"{key_prefix}_{name}",
                            help=help_text,
                            disabled=missing,
                        )
                    values[name] = None if missing else value
                else:
                    allowed = list(spec.get("allowed_values", []))
                    if not allowed:
                        st.error(f"No allowed categories are configured for {label}.")
                        values[name] = None
                        continue
                    default = spec.get("reference_value")
                    index_default = allowed.index(default) if default in allowed else 0
                    values[name] = st.selectbox(
                        label,
                        options=allowed,
                        index=index_default,
                        key=f"{key_prefix}_{name}",
                        help=help_text,
                    )
                if spec.get("kind") == "numeric":
                    low, high = spec.get("p01"), spec.get("p99")
                    if low is not None and high is not None:
                        st.caption(f"Training 1st–99th percentile support: {low:g}–{high:g}")
    return values