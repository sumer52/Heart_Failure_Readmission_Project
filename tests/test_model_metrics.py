from __future__ import annotations

import unittest

import numpy as np

from src.models.benchmark import _bootstrap_intervals, _metric_values


class ModelMetricTests(unittest.TestCase):
    def test_metrics_report_all_requested_core_measures(self) -> None:
        y = np.array([0, 0, 1, 1])
        probability = np.array([0.1, 0.7, 0.4, 0.9])
        metrics = _metric_values(y, probability, threshold=0.5)
        self.assertAlmostEqual(metrics["Accuracy"], 0.5)
        self.assertAlmostEqual(metrics["ROC_AUC"], 0.75)
        self.assertAlmostEqual(metrics["Average_Precision"], 0.8333333333)
        self.assertIn("Brier_Score", metrics)
        self.assertEqual(
            (metrics["TN"], metrics["FP"], metrics["FN"], metrics["TP"]),
            (1, 1, 1, 1),
        )

    def test_stratified_bootstrap_produces_reproducible_intervals(self) -> None:
        y = np.array([0] * 20 + [1] * 10)
        probability = np.linspace(0.05, 0.95, len(y))
        one = _bootstrap_intervals(
            y, probability, groups=None, samples=50, seed=42
        )
        two = _bootstrap_intervals(
            y, probability, groups=None, samples=50, seed=42
        )
        self.assertEqual(one, two)
        self.assertEqual(one["strategy"], "stratified_row_bootstrap")
        self.assertEqual(
            one["metrics"]["ROC_AUC"]["valid_replicates"], 50
        )

    def test_group_bootstrap_is_selected_when_patient_groups_repeat(self) -> None:
        y = np.array([0, 0, 1, 1, 0, 1])
        probability = np.array([0.1, 0.2, 0.8, 0.9, 0.4, 0.6])
        groups = np.array(["a", "a", "b", "b", "c", "c"])
        result = _bootstrap_intervals(
            y, probability, groups=groups, samples=50, seed=42
        )
        self.assertEqual(result["strategy"], "patient_group_bootstrap")
        self.assertGreater(result["metrics"]["F1"]["valid_replicates"], 0)


if __name__ == "__main__":
    unittest.main()