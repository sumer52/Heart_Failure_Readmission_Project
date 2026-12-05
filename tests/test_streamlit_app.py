from __future__ import annotations

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class StreamlitSmokeTests(unittest.TestCase):
    def test_all_multipage_routes_render_without_exception(self) -> None:
        path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
        app = AppTest.from_file(str(path), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0, "Overview route raised an exception.")
        self.assertTrue(any("Heart Failure 30-Day Readmission" in item.value for item in app.title))
        for route in [
            "pages/prediction.py",
            "pages/explainability.py",
            "pages/model_comparison.py",
            "pages/advanced_analytics.py",
            "pages/scenario_simulator.py",
            "pages/batch_prediction.py",
            "pages/reports.py",
        ]:
            app.switch_page(route).run()
            self.assertEqual(len(app.exception), 0, f"{route} raised an exception.")

    def test_default_synthetic_profile_runs_prediction(self) -> None:
        root = Path(__file__).resolve().parents[1]
        if not (root / "models/calibrated_selected_model.joblib").is_file():
            self.skipTest("Serialized model artifact is not present.")
        app = AppTest.from_file(str(root / "app/streamlit_app.py"), default_timeout=60).run()
        app.switch_page("pages/prediction.py").run()
        app.form_submit_button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any(item.label == "Predicted probability" for item in app.metric))

    def test_one_row_synthetic_csv_validates_predicts_and_offers_download(self) -> None:
        root = Path(__file__).resolve().parents[1]
        if not (root / "models/calibrated_selected_model.joblib").is_file():
            self.skipTest("Serialized model artifact is not present.")
        app = AppTest.from_file(str(root / "app/streamlit_app.py"), default_timeout=60).run()
        app.switch_page("pages/batch_prediction.py").run()
        content = (
            b"Age,Gender,Previous_HF_Admissions,Previous_Hospital_Admissions\n"
            b"68,Male,0,1\n"
        )
        app.file_uploader[0].set_value(("synthetic.csv", content, "text/csv")).run()
        self.assertTrue(any("Schema valid" in item.value for item in app.success))
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("Generated 1 research-only predictions" in item.value for item in app.success))
        self.assertTrue(any(item.label == "Download results CSV" for item in app.get("download_button")))

    def test_what_if_simulator_compares_two_synthetic_profiles(self) -> None:
        root = Path(__file__).resolve().parents[1]
        if not (root / "models/calibrated_selected_model.joblib").is_file():
            self.skipTest("Serialized model artifact is not present.")
        app = AppTest.from_file(str(root / "app/streamlit_app.py"), default_timeout=60).run()
        app.switch_page("pages/scenario_simulator.py").run()
        app.form_submit_button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any(item.label == "Probability difference" for item in app.metric))

    def test_alternate_verified_model_can_be_selected(self) -> None:
        root = Path(__file__).resolve().parents[1]
        if not (root / "models/selected_model.joblib").is_file():
            self.skipTest("Base model artifact is not present.")
        app = AppTest.from_file(str(root / "app/streamlit_app.py"), default_timeout=60)
        app.session_state["selected_model"] = "base"
        app.run()
        self.assertEqual(len(app.exception), 0)
        app.switch_page("pages/prediction.py").run()
        app.form_submit_button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any(item.value == "16.6%" for item in app.metric))


if __name__ == "__main__":
    unittest.main()
