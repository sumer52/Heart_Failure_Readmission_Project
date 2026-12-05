from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data.preprocessing import make_preprocessor
from src.models.splitting import make_split_plan


class SplitAndPreprocessingTests(unittest.TestCase):
    def test_independent_rows_use_stratified_split(self) -> None:
        x = pd.DataFrame({"x": range(100)})
        y = pd.Series([0] * 70 + [1] * 30)
        plan = make_split_plan(x, y)
        self.assertEqual(plan.strategy, "stratified_random_independent_rows")
        self.assertEqual(len(plan.test_positions), 20)
        self.assertEqual(set(y.iloc[plan.train_positions]), {0, 1})
        self.assertEqual(set(y.iloc[plan.test_positions]), {0, 1})

    def test_repeated_patient_ids_never_cross_holdout_boundary(self) -> None:
        x = pd.DataFrame({"value": np.arange(120)})
        y = pd.Series([label for label in [0, 1] * 30 for _ in range(2)])
        ids = pd.Series([f"patient-{i}" for i in range(60) for _ in range(2)])
        plan = make_split_plan(x, y, patient_ids=ids)
        self.assertEqual(plan.strategy, "StratifiedGroupKFold_patient_grouped")
        train_ids = set(ids.iloc[plan.train_positions])
        test_ids = set(ids.iloc[plan.test_positions])
        self.assertTrue(train_ids.isdisjoint(test_ids))

    def test_temporal_split_uses_future_rows_as_holdout(self) -> None:
        x = pd.DataFrame({"value": range(100)})
        y = pd.Series([0, 1] * 50)
        times = pd.Series(pd.date_range("2020-01-01", periods=100, freq="D"))
        plan = make_split_plan(x, y, time_values=times)
        self.assertTrue(plan.time_ordered)
        self.assertLess(plan.train_positions.max(), plan.test_positions.min())

    def test_temporal_and_repeated_groups_fail_closed(self) -> None:
        x = pd.DataFrame({"value": range(100)})
        y = pd.Series([0, 1] * 50)
        times = pd.Series(pd.date_range("2020-01-01", periods=100, freq="D"))
        ids = pd.Series([f"patient-{i // 2}" for i in range(100)])
        with self.assertRaisesRegex(ValueError, "combined grouped-temporal"):
            make_split_plan(x, y, patient_ids=ids, time_values=times)

    def test_preprocessing_is_train_fitted_and_handles_missing_unseen_values(self) -> None:
        x_train = pd.DataFrame(
            {
                "number": [1.0, np.nan, 3.0, 4.0],
                "category": ["a", "a", "b", "b"],
            }
        )
        model = Pipeline(
            [
                ("preprocessor", make_preprocessor(x_train)),
                ("model", LogisticRegression()),
            ]
        )
        y = pd.Series([0, 0, 1, 1])
        model.fit(x_train, y)
        transformed = model.named_steps["preprocessor"].transform(
            pd.DataFrame({"number": [np.nan], "category": ["new-level"]})
        )
        self.assertEqual(transformed.shape[0], 1)
        self.assertTrue(np.isfinite(transformed.toarray() if hasattr(transformed, "toarray") else transformed).all())


if __name__ == "__main__":
    unittest.main()