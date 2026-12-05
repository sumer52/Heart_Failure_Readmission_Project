"""Strict in-memory CSV batch inference for synthetic demonstration data."""

from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from app.components.ui import empty_state, page_header, research_disclaimer
from app.services.data_service import read_json
from app.services.model_service import load_predictor, selected_model_key
from app.utils.validation import records_from_frame, validate_batch_frame

MAX_UPLOAD_BYTES = 2 * 1024 * 1024
MAX_ROWS = 500
BATCH_SIZE = 100


def render() -> None:
    page_header(
        "Batch prediction",
        "Validate a small CSV against the exact four-feature model schema and export in-memory results.",
        "Synthetic batch workflow",
    )
    research_disclaimer()
    st.caption(
        f"Limits: {MAX_UPLOAD_BYTES // (1024 * 1024)} MB and {MAX_ROWS} rows. "
        "Patient identifiers and target labels are rejected. Uploads are not "
        "written to disk, cached, or logged."
    )
    schema = read_json("configs/inference_schema.json")
    expected = schema.get("feature_names_in_order", [])
    upload = st.file_uploader(
        "Choose a CSV with exactly the approved model inputs",
        type=["csv"],
        key="batch_csv",
        help="Do not include identifiers, outcome columns, or real patient information.",
    )
    if upload is None:
        empty_state(
            "No file selected.",
            "A header-only schema example is not generated here; use the four exact feature names shown below.",
        )
        st.code(", ".join(expected), language="text")
        return
    if upload.size > MAX_UPLOAD_BYTES:
        st.error("The selected file is larger than the 2 MB limit.")
        return

    try:
        raw_frame = pd.read_csv(io.BytesIO(upload.getvalue()), dtype=object)
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError):
        st.error("The CSV could not be parsed. Check that it is a UTF-8 comma-separated file.")
        return
    normalized, errors = validate_batch_frame(raw_frame, schema, max_rows=MAX_ROWS)
    if errors:
        st.error("CSV validation failed.")
        for message in errors:
            st.write(f"- {message}")
        st.caption(f"Expected exact columns: {', '.join(expected)}")
        return
    if normalized is None:
        st.error("CSV validation failed for an unspecified reason.")
        return

    st.success(f"Schema valid · {len(normalized):,} rows · {len(expected)} features.")
    st.dataframe(normalized.head(10), hide_index=True, width="stretch")
    if not st.button("Generate batch predictions", type="primary"):
        return

    progress = st.progress(0, text="Preparing in-memory inference…")
    results = []
    try:
        predictor = load_predictor(selected_model_key())
        chunks = [
            normalized.iloc[start : start + BATCH_SIZE]
            for start in range(0, len(normalized), BATCH_SIZE)
        ]
        for index, chunk in enumerate(chunks, start=1):
            records = records_from_frame(chunk)
            results.extend(predictor.predict(records, explain=False))
            progress.progress(
                index / len(chunks),
                text=f"Processed {min(index * BATCH_SIZE, len(normalized)):,} of {len(normalized):,}",
            )
    except Exception:
        progress.empty()
        st.error(
            "Batch prediction could not be completed. The selected artifact may "
            "be unavailable or incompatible with the current runtime."
        )
        return

    output = normalized.copy()
    output["predicted_probability"] = [row["probability"] for row in results]
    output["research_risk_category"] = [row["risk_category"] for row in results]
    output["demonstration_threshold"] = [row["threshold"] for row in results]
    output["threshold_flag"] = [row["research_flag"] for row in results]
    output["support_warnings"] = ["; ".join(row["warnings"]) for row in results]
    st.success(f"Generated {len(output):,} research-only predictions in memory.")
    st.dataframe(output.head(25), hide_index=True, width="stretch")
    try:
        csv_bytes = output.to_csv(index=False).encode("utf-8")
    except (OSError, UnicodeEncodeError, ValueError):
        st.error("The results could not be prepared for CSV download.")
        return
    st.download_button(
        "Download results CSV",
        data=csv_bytes,
        file_name="research_predictions.csv",
        mime="text/csv",
        key="download_batch_results",
    )
    st.caption(
        "Remove the uploaded file from the active session when finished. "
        "The application does not persist uploaded files or prediction rows."
    )


render()