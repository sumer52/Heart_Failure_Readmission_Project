from __future__ import annotations

import unittest

import numpy as np

from src.evaluation.calibration import (
    _decision_curve,
    _metrics,
    _recommend_thresholds,
    _threshold_table,
)


class EvaluationTests(unittest.TestCase):
    def test_threshold_metrics_include_sensitivity_specificity_and_confusion(self) -> None:
        y = np.array([0, 0, 1, 1])
        probability = np.array([0.1, 0.7, 0.4, 0.9])
        result = _metrics(y, probability, threshold=0.5)
        self.assertEqual(result["tn"], 1)
        self.assertEqual(result["fp"], 1)
        self.assertEqual(result["fn"], 1)
        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["specificity"], 0.5)

    def test_threshold_recommendations_are_validation_table_driven(self) -> None:
        y = np.array([0] * 50 + [1] * 50)
        probabilities = np.linspace(0.01, 0.99, 100)
        table = _threshold_table(y, probabilities, np.linspace(0.1, 0.9, 9))
        recommendations = _recommend_thresholds(table)
        self.assertIn("threshold_maximizing_validation_f1", recommendations)
        self.assertIn("recall_objective", recommendations)
        self.assertIn("not clinically approved", recommendations["warning"])

    def test_decision_curve_uses_explicit_threshold_probability_range(self) -> None:
        y = np.array([0, 0, 1, 1])
        probability = np.array([0.1, 0.3, 0.6, 0.9])
        result = _decision_curve(y, probability)
        self.assertEqual(len(result), 50)
        self.assertAlmostEqual(result.iloc[0]["threshold_probability"], 0.01)
        self.assertAlmostEqual(result.iloc[-1]["threshold_probability"], 0.50)
        self.assertTrue((result["treat_none_net_benefit"] == 0).all())


if __name__ == "__main__":
    unittest.main()