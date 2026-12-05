from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.audit import run_audit
from src.data.validation import (
    infer_schema,
    schema_with_integer_flags,
    validate_dataframe,
)
from src.features.feature_engineering import add_comorbidity_count

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset_12000_records.csv"
SCHEMA = ROOT / "configs" / "data_schema.json"


class DatasetValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not DATA.exists():
            raise unittest.SkipTest("Supplied dataset is intentionally not bundled in CI.")
        cls.frame = pd.read_csv(DATA)
        cls.schema = json.loads(SCHEMA.read_text(encoding="utf-8"))

    def test_reference_dataset_matches_observed_schema(self) -> None:
        result = validate_dataframe(self.frame, self.schema)
        self.assertTrue(result.is_valid, result.errors)
        self.assertEqual(result.checks["row_count"], 12_000)
        self.assertEqual(result.checks["exact_duplicate_rows"], 0)
        self.assertEqual(result.checks["duplicate_identifier_rows"], 0)

    def test_invalid_target_value_is_rejected(self) -> None:
        changed = self.frame.copy()
        changed.loc[0, "Readmitted_30_Days"] = 7
        result = validate_dataframe(changed, self.schema)
        self.assertFalse(result.is_valid)
        self.assertTrue(any("Readmitted_30_Days" in error for error in result.errors))

    def test_duplicate_identifier_is_reported(self) -> None:
        changed = self.frame.copy()
        changed.loc[1, "Patient_ID"] = changed.loc[0, "Patient_ID"]
        result = validate_dataframe(changed, self.schema)
        self.assertTrue(
            any("repeated identifier" in warning for warning in result.warnings)
        )

    def test_schema_inference_uses_observed_columns(self) -> None:
        sample = pd.DataFrame({"custom_id": ["a", "b"], "label": [0, 1], "x": [1.2, 2.3]})
        schema = schema_with_integer_flags(
            sample, infer_schema(sample, target="label", identifier="custom_id")
        )
        self.assertEqual([x["name"] for x in schema["columns"]], list(sample.columns))
        self.assertEqual(validate_dataframe(sample, schema).is_valid, True)

    def test_comorbidity_count_uses_only_observed_binary_fields(self) -> None:
        result = add_comorbidity_count(self.frame.iloc[:5])
        expected = self.frame.iloc[:5][
            [
                "Hypertension",
                "Diabetes",
                "Chronic_Kidney_Disease",
                "Coronary_Artery_Disease",
                "Previous_Stroke",
                "Atrial_Fibrillation",
            ]
        ].sum(axis=1)
        self.assertListEqual(
            result["comorbidity_count_research"].tolist(), expected.tolist()
        )

    def test_audit_writes_required_reports_without_mutating_source(self) -> None:
        before = DATA.read_bytes()
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "data_quality"
            summary = run_audit(DATA, output, SCHEMA)
            self.assertTrue(summary["validation_passed"])
            outliers = pd.read_csv(output / "iqr_outlier_screen.csv")
            self.assertTrue(
                (
                    outliers["Applicability"]
                    == "not_applicable_binary_or_constant"
                ).any()
            )
            self.assertEqual(
                outliers.loc[
                    outliers["Feature"] == "Readmitted_30_Days",
                    "Applicability",
                ].iloc[0],
                "not_applicable_target",
            )
            for name in (
                "validation_summary.json",
                "missingness.csv",
                "missingness.svg",
                "duplicate_identity_audit.json",
                "iqr_outlier_screen.csv",
                "class_balance.csv",
                "feature_eligibility.csv",
                "data_manifest.json",
                "eda_overview.html",
            ):
                self.assertTrue((output / name).is_file(), name)
        self.assertEqual(before, DATA.read_bytes())


if __name__ == "__main__":
    unittest.main()