from __future__ import annotations

import json
import unittest
from pathlib import Path

import joblib
import pandas as pd

from src.explainability.explanations import explain_prediction

ROOT = Path(__file__).resolve().parents[1]


class ExplainabilityTests(unittest.TestCase):
    def test_local_explanation_returns_probability_and_limitations(self) -> None:
        artifact = ROOT / "models" / "selected_model.joblib"
        metadata_path = ROOT / "models" / "model_metadata.json"
        data_path = ROOT / "dataset_12000_records.csv"
        if not all(path.exists() for path in (artifact, metadata_path, data_path)):
            self.skipTest("Requires the locally trained artifact and supplied CSV.")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        data = pd.read_csv(data_path)[metadata["feature_names_in_order"]]
        pipeline = joblib.load(artifact)
        result = explain_prediction(
            pipeline,
            data.iloc[[0]],
            data.iloc[1:30],
            model_version=metadata["model_version"],
            decision_threshold=float(metadata["threshold"]),
        )
        self.assertGreaterEqual(result["predicted_probability"], 0)
        self.assertLessEqual(result["predicted_probability"], 1)
        self.assertEqual(result["model_version"], metadata["model_version"])
        self.assertTrue(result["most_influential_features"])
        self.assertIn("causation", result["limitations"])
        self.assertNotIn("Patient_ID", str(result))


if __name__ == "__main__":
    unittest.main()