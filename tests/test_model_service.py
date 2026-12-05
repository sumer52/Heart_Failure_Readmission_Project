from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.services import model_service


class ModelServiceTests(unittest.TestCase):
    def test_missing_model_artifact_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(model_service, "ROOT", Path(directory)):
                metadata, error = model_service._verify_model("calibrated")
                available = model_service.available_models()
        self.assertIsNone(metadata)
        self.assertEqual(error, "Model file or metadata is missing.")
        self.assertEqual(available, [])


if __name__ == "__main__":
    unittest.main()