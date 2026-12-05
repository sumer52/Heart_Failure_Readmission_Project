from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd

from app.utils.validation import records_from_frame, validate_batch_frame

ROOT = Path(__file__).resolve().parents[1]


def load_schema() -> dict:
    return json.loads((ROOT / "configs/inference_schema.json").read_text(encoding="utf-8"))


def valid_row() -> dict:
    return {
        "Age": 68,
        "Gender": "Male",
        "Previous_HF_Admissions": 0,
        "Previous_Hospital_Admissions": 1,
    }


class FrontendValidationTests(unittest.TestCase):
    def test_reference_schema_has_exactly_four_ordered_model_inputs(self) -> None:
        schema = load_schema()
        self.assertEqual(
            schema["feature_names_in_order"],
            ["Age", "Gender", "Previous_HF_Admissions", "Previous_Hospital_Admissions"],
        )
        self.assertEqual({feature["name"] for feature in schema["features"]}, set(schema["feature_names_in_order"]))

    def test_valid_batch_is_typed_and_reordered_to_schema(self) -> None:
        schema = load_schema()
        row = valid_row()
        frame = pd.DataFrame([row], columns=list(reversed(row)))
        normalized, errors = validate_batch_frame(frame, schema)
        self.assertEqual(errors, [])
        self.assertEqual(list(normalized.columns), schema["feature_names_in_order"])
        self.assertIsInstance(normalized.iloc[0]["Age"], int)
        self.assertEqual(records_from_frame(normalized)[0]["Gender"], "Male")

    def test_missing_and_extra_columns_are_rejected(self) -> None:
        schema = load_schema()
        row = {
            "Age": 68,
            "Gender": "Male",
            "Previous_HF_Admissions": 0,
            "Patient_ID": "not-accepted",
        }
        frame = pd.DataFrame([row])
        normalized, errors = validate_batch_frame(frame, schema)
        self.assertIsNone(normalized)
        self.assertTrue(any("Missing required columns" in error for error in errors))
        self.assertTrue(any("identifiers and targets" in error for error in errors))

    def test_invalid_numeric_and_category_values_are_rejected(self) -> None:
        schema = load_schema()
        row = {**valid_row(), "Age": 68.5, "Gender": "Unknown"}
        _, errors = validate_batch_frame(pd.DataFrame([row]), schema)
        self.assertTrue(any("Age must be an integer" in error for error in errors))
        self.assertTrue(any("Gender has an unsupported category" in error for error in errors))

    def test_missing_values_are_allowed_but_negative_values_are_not(self) -> None:
        schema = load_schema()
        row = {**valid_row(), "Gender": None, "Previous_HF_Admissions": -1}
        _, errors = validate_batch_frame(pd.DataFrame([row]), schema)
        self.assertTrue(any("Previous_HF_Admissions must be non-negative" in error for error in errors))
        row["Previous_HF_Admissions"] = 1
        normalized, errors = validate_batch_frame(pd.DataFrame([row]), schema)
        self.assertEqual(errors, [])
        self.assertIsNone(normalized.iloc[0]["Gender"])

    def test_row_limit_and_duplicate_columns_are_enforced(self) -> None:
        schema = load_schema()
        row = valid_row()
        too_many = pd.DataFrame([row] * 3)
        _, errors = validate_batch_frame(too_many, schema, max_rows=2)
        self.assertTrue(any("2-row limit" in error for error in errors))
        duplicate = pd.DataFrame([[68, "Male", 0, 1, 2]], columns=[
            "Age", "Gender", "Previous_HF_Admissions", "Previous_Hospital_Admissions",
            "Previous_Hospital_Admissions",
        ])
        _, errors = validate_batch_frame(duplicate, schema)
        self.assertTrue(any("duplicate column" in error for error in errors))

    def test_app_declares_eight_native_streamlit_pages(self) -> None:
        source = (ROOT / "app/streamlit_app.py").read_text(encoding="utf-8")
        self.assertEqual(source.count("st.Page("), 8)
        for file_name in [
            "overview.py",
            "prediction.py",
            "explainability.py",
            "model_comparison.py",
            "advanced_analytics.py",
            "scenario_simulator.py",
            "batch_prediction.py",
            "reports.py",
        ]:
            self.assertTrue((ROOT / "app/pages" / file_name).is_file())


if __name__ == "__main__":
    unittest.main()