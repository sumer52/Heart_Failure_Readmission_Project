from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sklearn.dummy import DummyClassifier

from api import main
from api.schemas import PatientFeatures
from api.services.predictor import Predictor

VALID = {
    "Age": 65,
    "Gender": "Female",
    "Previous_HF_Admissions": 1,
    "Previous_Hospital_Admissions": 2,
}


class ApiContractTests(unittest.TestCase):
    def test_schema_rejects_extra_identifier_and_bad_ranges(self) -> None:
        with self.assertRaises(ValidationError):
            PatientFeatures.model_validate({**VALID, "Patient_ID": "x"})
        with self.assertRaises(ValidationError):
            PatientFeatures.model_validate({**VALID, "Age": -1})
        with self.assertRaises(ValidationError):
            PatientFeatures.model_validate({**VALID, "Gender": "unknown"})
        with self.assertRaises(ValidationError):
            PatientFeatures.model_validate({**VALID, "Age": 65.2})

    def test_predictor_loads_pinned_artifact_and_returns_bounded_probability(self) -> None:
        features = list(VALID)
        X = pd.DataFrame(
            {
                "Age": [40, 70, 60, 80],
                "Gender": ["Female", "Male", "Female", "Male"],
                "Previous_HF_Admissions": [0, 1, 2, 3],
                "Previous_Hospital_Admissions": [0, 1, 2, 4],
            },
            columns=features,
        )
        y = [0, 0, 1, 1]
        model = DummyClassifier(strategy="prior").fit(X, y)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            joblib.dump(model, root / "model.joblib")
            import hashlib
            artifact_hash = hashlib.sha256((root / "model.joblib").read_bytes()).hexdigest()
            metadata = {
                "artifact_sha256": artifact_hash,
                "feature_names_in_order": features,
                "model_name": "TestDummy",
                "model_version": "test-0",
                "threshold": 0.5,
                "risk_categories": {
                    "lower_boundary": 0.2,
                    "upper_boundary": 0.7,
                    "category_names": ["Lower", "Middle", "Higher"],
                },
            }
            schema = {
                "feature_names_in_order": features,
                "features": [
                    {"name": "Age", "kind": "numeric", "input_type": "integer", "minimum": 0, "p01": 42, "p99": 79, "reference_value": 65},
                    {"name": "Gender", "kind": "categorical", "allowed_values": ["Female", "Male"], "reference_value": "Female"},
                    {"name": "Previous_HF_Admissions", "kind": "numeric", "input_type": "integer", "minimum": 0, "p01": 0, "p99": 3, "reference_value": 1},
                    {"name": "Previous_Hospital_Admissions", "kind": "numeric", "input_type": "integer", "minimum": 0, "p01": 0, "p99": 4, "reference_value": 2},
                ],
            }
            (root / "metadata.json").write_text(json.dumps(metadata))
            (root / "schema.json").write_text(json.dumps(schema))
            predictor = Predictor(
                model_path=root / "model.joblib",
                metadata_path=root / "metadata.json",
                schema_path=root / "schema.json",
            )
            result = predictor.predict([VALID], explain=True)[0]
        self.assertGreaterEqual(result["probability"], 0)
        self.assertLessEqual(result["probability"], 1)
        self.assertEqual(result["model_version"], "test-0")
        self.assertEqual(len(result["explanation"]["items"]), 4)

    def test_checksum_mismatch_is_rejected_before_artifact_loading(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            features = list(VALID)
            X = pd.DataFrame([VALID, {**VALID, "Age": 80}], columns=features)
            model = DummyClassifier(strategy="prior").fit(X, [0, 1])
            artifact = root / "model.joblib"
            joblib.dump(model, artifact)
            import hashlib
            expected_hash = hashlib.sha256(artifact.read_bytes()).hexdigest()
            (root / "metadata.json").write_text(json.dumps({
                "feature_names_in_order": features,
                "artifact_sha256": expected_hash,
            }))
            schema = {"feature_names_in_order": features, "features": [
                {"name": name, "kind": "numeric" if name != "Gender" else "categorical", "input_type": "integer", "allowed_values": ["Female", "Male"], "p01": 0, "p99": 100, "reference_value": 1}
                for name in features
            ]}
            (root / "schema.json").write_text(json.dumps(schema))
            artifact.write_bytes(b"changed artifact")
            with self.assertRaisesRegex(ValueError, "checksum"):
                Predictor(model_path=artifact, metadata_path=root / "metadata.json", schema_path=root / "schema.json")

    def test_predictor_rejects_unapproved_features_and_negative_counts(self) -> None:
        with self.assertRaisesRegex(ValueError, "exactly match"):
            _small_test_predictor().predict([{**VALID, "Patient_ID": "x"}])
        with self.assertRaisesRegex(ValueError, "non-negative"):
            _small_test_predictor().predict([{**VALID, "Previous_HF_Admissions": -1}])

    def test_api_health_info_single_and_batch_contracts(self) -> None:
        engine = _FakePredictor()
        original = main.get_predictor
        main.get_predictor = lambda: engine
        try:
            with TestClient(main.app) as client:
                self.assertEqual(client.get("/health").json()["status"], "ok")
                info = client.get("/model/info").json()
                self.assertEqual(info["model_version"], "test-0")
                single = client.post("/predict", json=VALID)
                self.assertEqual(single.status_code, 200)
                self.assertEqual(single.json()["prediction"]["probability"], 0.4)
                batch = client.post("/predict/batch", json={"records": [VALID, VALID]})
                self.assertEqual(batch.status_code, 200)
                self.assertEqual(len(batch.json()["predictions"]), 2)
                self.assertIn("no raw features", client.get("/metrics").json()["privacy_note"])
        finally:
            main.get_predictor = original

    def test_api_rejects_invalid_schema_and_overlarge_batch(self) -> None:
        with TestClient(main.app) as client:
            self.assertEqual(client.post("/predict", json={**VALID, "Patient_ID": "x"}).status_code, 422)
            self.assertEqual(client.post("/predict", json={**VALID, "Age": -1}).status_code, 422)
            response = client.post("/predict/batch", json={"records": [VALID] * 501})
            self.assertEqual(response.status_code, 422)


def _small_test_predictor() -> Predictor:
    features = list(VALID)
    X = pd.DataFrame([VALID, {**VALID, "Age": 80}], columns=features)
    model = DummyClassifier(strategy="prior").fit(X, [0, 1])
    # Use the package's real schema/artifact via in-memory temporary files.
    directory = tempfile.mkdtemp()
    root = Path(directory)
    joblib.dump(model, root / "model.joblib")
    import hashlib
    artifact_hash = hashlib.sha256((root / "model.joblib").read_bytes()).hexdigest()
    metadata = {"feature_names_in_order": features, "model_version": "test", "threshold": 0.5, "artifact_sha256": artifact_hash}
    schema = {"feature_names_in_order": features, "features": [
        {"name": "Age", "kind": "numeric", "input_type": "integer", "minimum": 0, "p01": 40, "p99": 80, "reference_value": 65},
        {"name": "Gender", "kind": "categorical", "allowed_values": ["Female", "Male"], "reference_value": "Female"},
        {"name": "Previous_HF_Admissions", "kind": "numeric", "input_type": "integer", "minimum": 0, "p01": 0, "p99": 3, "reference_value": 1},
        {"name": "Previous_Hospital_Admissions", "kind": "numeric", "input_type": "integer", "minimum": 0, "p01": 0, "p99": 4, "reference_value": 2},
    ]}
    (root / "metadata.json").write_text(json.dumps(metadata))
    (root / "schema.json").write_text(json.dumps(schema))
    return Predictor(model_path=root / "model.joblib", metadata_path=root / "metadata.json", schema_path=root / "schema.json")


class _FakePredictor:
    features = list(VALID)
    metadata = {"target": "Readmitted_30_Days", "dataset_sha256": "demo"}
    model_name = "Test"
    model_version = "test-0"
    threshold = 0.5
    lower_boundary = 0.2
    upper_boundary = 0.7

    def predict(self, records, explain=False):
        result = {
            "probability": 0.4,
            "risk_category": "Middle",
            "threshold": 0.5,
            "research_flag": False,
            "model_name": "Test",
            "model_version": "test-0",
            "warnings": [],
            "uncertainty_note": "research only",
            "explanation": {"method": "test", "items": [], "limitations": "test"} if explain else None,
        }
        return [result.copy() for _ in records]


if __name__ == "__main__":
    unittest.main()
