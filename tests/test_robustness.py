from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.robustness.run_robustness import _psi, _subgroup_bootstrap, _subgroup_metrics
from src.robustness.support import assess_input_support, build_support_profile


class RobustnessTests(unittest.TestCase):
    def test_empirical_support_flags_missing_unknown_and_outlying_values(self) -> None:
        reference = pd.DataFrame(
            {"Age": [40, 50, 60, 70, 80], "Gender": ["F", "M", "F", "M", "F"]}
        )
        profile = build_support_profile(reference)
        inputs = pd.DataFrame({"Age": [20, np.nan], "Gender": ["X", "M"]})
        result = assess_input_support(inputs, profile)
        self.assertEqual(result["status"], "warning")
        self.assertTrue(any("outside empirical" in warning for warning in result["warnings"]))
        self.assertTrue(any("unseen category" in warning for warning in result["warnings"]))
        self.assertNotIn("20", str(result))

    def test_population_stability_index_is_zero_for_identical_counts(self) -> None:
        self.assertAlmostEqual(_psi(np.array([10, 20]), np.array([10, 20])), 0.0)

    def test_subgroup_metrics_include_error_rates_and_calibration(self) -> None:
        result = _subgroup_metrics(
            np.array([0, 0, 1, 1]),
            np.array([0.1, 0.7, 0.4, 0.9]),
            threshold=0.5,
        )
        self.assertEqual(result["False_Negative_Rate"], 0.5)
        self.assertEqual(result["False_Positive_Rate"], 0.5)
        self.assertIn("Calibration_Gap_MeanPredMinusObserved", result)

    def test_subgroup_bootstrap_uses_group_resampling_when_needed(self) -> None:
        result = _subgroup_bootstrap(
            np.array([0, 0, 1, 1, 0, 1]),
            np.array([0.1, 0.2, 0.8, 0.9, 0.4, 0.6]),
            groups=np.array(["a", "a", "b", "b", "c", "c"]),
            threshold=0.5,
            samples=50,
        )
        self.assertEqual(result["strategy"], "patient_group_bootstrap")
        self.assertGreater(result["metrics"]["Recall"]["valid_replicates"], 0)


if __name__ == "__main__":
    unittest.main()