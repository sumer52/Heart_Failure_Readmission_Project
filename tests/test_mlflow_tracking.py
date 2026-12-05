from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.models.benchmark import _log_mlflow_run


@unittest.skipUnless(importlib.util.find_spec("mlflow"), "Optional MLflow dependency not installed.")
class MlflowTrackingTests(unittest.TestCase):
    def test_local_tracking_logs_metadata_metrics_and_artifacts_only(self) -> None:
        from mlflow.tracking import MlflowClient

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tracking_uri = f"sqlite:///{root / 'mlflow.db'}"
            model = root / "model.bin"
            metadata = root / "metadata.json"
            model.write_text("synthetic-model-placeholder")
            metadata.write_text('{"dataset_sha256":"synthetic-fingerprint"}')
            experiment = root / "experiment"
            experiment.mkdir()
            (experiment / "benchmark_summary.json").write_text('{"test_rows":2}')
            comparison = pd.DataFrame([{
                "Model": "Demo",
                "Best_CV_ROC_AUC": 0.7,
                "Test_ROC_AUC": 0.6,
                "Test_Average_Precision": 0.5,
                "Test_Brier_Score": 0.2,
                "Test_Recall": 0.4,
                "Test_Precision": 0.6,
                "Test_F1": 0.48,
                "Test_Accuracy": 0.65,
            }])
            run_id = _log_mlflow_run(
                run_hash="test123",
                data_checksum="a" * 64,
                features=["feature_a"],
                split_strategy="synthetic_test",
                seed=42,
                trials=1,
                cv_folds=2,
                test_fraction=0.2,
                threshold=0.5,
                selected="Demo",
                comparison=comparison,
                model_path=model,
                metadata_path=metadata,
                experiment_dir=experiment,
                tracking_uri=tracking_uri,
            )
            client = MlflowClient(tracking_uri=tracking_uri)
            run = client.get_run(run_id)
            self.assertEqual(run.data.params["dataset_sha256"], "a" * 64)
            self.assertAlmostEqual(run.data.metrics["demo.test_roc_auc"], 0.6)
            artifact_names = client.list_artifacts(run_id)
            self.assertTrue(any(item.path == "model_artifacts" for item in artifact_names))
            self.assertNotIn("patient_rows", str(run.data.params).lower())


if __name__ == "__main__":
    unittest.main()
