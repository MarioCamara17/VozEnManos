import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from vozenmanos.recognition import (
    GesturePredictor,
    ModelLoadError,
    ProbabilitySmoother,
    SmoothedPredictor,
    pretty_label,
)


class PredictorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "modelo.joblib"

    def tearDown(self):
        self.temp.cleanup()

    def _write_model(self, n_features: int = 63, classes=("A", "NEUTRO")) -> None:
        rng = np.random.default_rng(0)
        x = rng.normal(size=(8, n_features))
        y = np.array([classes[index % len(classes)] for index in range(8)])
        model = RandomForestClassifier(n_estimators=5, random_state=0).fit(x, y)
        joblib.dump(model, self.path)
        self.path.with_suffix(".json").write_text(
            json.dumps(
                {
                    "modelo": "RandomForest",
                    "exactitud_media": 0.9,
                    "evaluacion": "leave_one_group_out_by_person_session",
                    "n_features": n_features,
                    "clases": list(classes),
                }
            ),
            encoding="utf-8",
        )

    def test_load_and_predict_with_raw_coordinates(self):
        self._write_model(63)
        predictor = GesturePredictor(self.path)
        label, score, probs = predictor.predict(np.zeros(63, dtype=np.float32))
        self.assertIn(label, predictor.classes)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)
        self.assertEqual(len(probs), 2)
        self.assertIn("LOSO", predictor.short_summary)
        self.assertIn("esquema v1", predictor.feature_label)

    def test_model_with_engineered_features_expands_raw_input(self):
        self._write_model(98, ("A", "D", "NEUTRO"))
        predictor = GesturePredictor(self.path)
        self.assertTrue(predictor.expands_features)
        self.assertEqual(predictor.n_features, 98)
        label, score, probs = predictor.predict(np.zeros(63, dtype=np.float32))
        self.assertIn(label, predictor.classes)
        self.assertEqual(len(probs), 3)
        label, score, _ = predictor.predict(np.zeros(98, dtype=np.float32))
        self.assertIn(label, predictor.classes)
        self.assertIn("esquema v2", predictor.feature_label)

    def test_wrong_feature_count(self):
        self._write_model(98)
        predictor = GesturePredictor(self.path)
        with self.assertRaises(ValueError):
            predictor.predict(np.zeros(10, dtype=np.float32))

    def test_missing_model(self):
        with self.assertRaises(ModelLoadError):
            GesturePredictor(Path(self.temp.name) / "no_existe.joblib")

    def test_pretty_label(self):
        self.assertEqual(pretty_label("A"), "A")
        self.assertEqual(pretty_label("Ñ"), "Ñ")
        self.assertEqual(pretty_label("PUNO_CERRADO"), "PUNO CERRADO")
        self.assertEqual(pretty_label(None), "-")

    def test_probability_smoother(self):
        smoother = ProbabilitySmoother(["A", "B"], window=2)
        first = smoother.update(np.array([1.0, 0.0]))
        np.testing.assert_allclose(first, [1.0, 0.0])
        second = smoother.update(np.array([0.0, 1.0]))
        np.testing.assert_allclose(second, [0.5, 0.5])
        with self.assertRaises(ValueError):
            smoother.update(np.array([1.0]))

    def test_smoothed_predictor(self):
        self._write_model(63)
        predictor = GesturePredictor(self.path)
        smoothed = SmoothedPredictor(predictor, window=3)
        label, score, probs = smoothed.predict(np.zeros(63, dtype=np.float32))
        self.assertIn(label, predictor.classes)
        self.assertEqual(len(probs), 2)
        self.assertGreaterEqual(score, 0.0)


if __name__ == "__main__":
    unittest.main()
