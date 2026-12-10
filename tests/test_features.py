import unittest
from types import SimpleNamespace

import numpy as np

from vozenmanos.features import (
    BASE_FEATURE_COUNT,
    FEATURE_NAMES,
    MODEL_FEATURE_COUNT,
    expand_features,
    expand_features_matrix,
)
from vozenmanos.vision import features


def _base_hand() -> np.ndarray:
    rng = np.random.default_rng(42)
    points = rng.uniform(-0.25, 0.25, size=(21, 3)).astype(np.float32)
    points[0] = 0.0
    # Asegurar que los puntos de la palma usados para escalar no colapsen.
    for index, point in enumerate([(0.05, 0.1, 0.0), (0.0, 0.2, 0.0),
                                   (-0.05, 0.1, 0.0), (0.0, -0.1, 0.0)], start=5):
        points[index] = point
    return points


def _result(points: np.ndarray):
    landmarks = [
        SimpleNamespace(x=float(x), y=float(y), z=float(z))
        for x, y, z in points
    ]
    return SimpleNamespace(hand_landmarks=[landmarks])


class FeatureTests(unittest.TestCase):
    def test_raw_features_keep_63_values(self):
        vector = features(_result(_base_hand()))
        self.assertIsNotNone(vector)
        self.assertEqual(vector.shape, (BASE_FEATURE_COUNT,))
        self.assertTrue(np.isfinite(vector).all())

    def test_translation_and_scale_invariance(self):
        base = _base_hand()
        original = features(_result(base))
        transformed = features(_result(base * 1.7 + np.array([0.2, -0.1, 0.05], dtype=np.float32)))
        np.testing.assert_allclose(original, transformed, atol=1e-5)

    def test_no_hand(self):
        self.assertIsNone(features(SimpleNamespace(hand_landmarks=[])))

    def test_degenerate_hand(self):
        points = np.zeros((21, 3), dtype=np.float32)
        self.assertIsNone(features(_result(points)))

    def test_expanded_schema_has_98_features(self):
        raw = features(_result(_base_hand()))
        expanded = expand_features(raw)
        self.assertEqual(MODEL_FEATURE_COUNT, 98)
        self.assertEqual(len(FEATURE_NAMES), 35)
        self.assertEqual(expanded.shape, (MODEL_FEATURE_COUNT,))
        self.assertTrue(np.isfinite(expanded).all())
        np.testing.assert_allclose(expanded[:BASE_FEATURE_COUNT], raw)

    def test_expanded_features_are_translation_and_scale_invariant(self):
        base = _base_hand()
        original = expand_features(features(_result(base)))
        transformed = expand_features(
            features(_result(base * 1.7 + np.array([0.2, -0.1, 0.05], dtype=np.float32)))
        )
        np.testing.assert_allclose(original, transformed, atol=1e-5)

    def test_expand_rejects_wrong_size_and_non_finite_values(self):
        with self.assertRaises(ValueError):
            expand_features(np.zeros(10, dtype=np.float32))
        with self.assertRaises(ValueError):
            expand_features(np.full(63, np.nan, dtype=np.float32))

    def test_expand_matrix_preserves_rows(self):
        first = features(_result(_base_hand()))
        second = features(_result(_base_hand() * 0.8))
        matrix = expand_features_matrix(np.vstack([first, second]))
        self.assertEqual(matrix.shape, (2, MODEL_FEATURE_COUNT))
        np.testing.assert_allclose(matrix[0], expand_features(first))


if __name__ == "__main__":
    unittest.main()
