import unittest

from vozenmanos.recognition import StabilityFilter


class StabilityFilterTests(unittest.TestCase):
    def test_defaults_are_responsive_for_spelling(self):
        filtro = StabilityFilter()
        self.assertEqual(filtro.threshold, 0.45)
        self.assertEqual(filtro.duration, 0.40)

    def test_requires_duration(self):
        filtro = StabilityFilter(threshold=0.8, duration=0.5, grace=0.2)
        state = filtro.update("HOLA", 0.9, True, 0.0)
        self.assertFalse(state.stable)
        state = filtro.update("HOLA", 0.9, True, 0.51)
        self.assertTrue(state.stable)
        self.assertEqual(state.candidate, "HOLA")

    def test_low_score_is_not_accepted(self):
        filtro = StabilityFilter(threshold=0.8, duration=0.5, grace=0.2)
        state = filtro.update("HOLA", 0.5, True, 0.0)
        self.assertIsNone(state.accepted)
        self.assertIsNone(state.candidate)
        self.assertFalse(state.stable)

    def test_changing_label_restarts_timer(self):
        filtro = StabilityFilter(threshold=0.8, duration=0.5, grace=0.2)
        filtro.update("HOLA", 0.9, True, 0.0)
        state = filtro.update("ADIOS", 0.9, True, 0.4)
        self.assertEqual(state.candidate, "ADIOS")
        self.assertFalse(state.stable)
        state = filtro.update("ADIOS", 0.9, True, 0.91)
        self.assertTrue(state.stable)

    def test_brief_detection_loss_is_tolerated(self):
        filtro = StabilityFilter(threshold=0.8, duration=0.5, grace=0.3)
        filtro.update("HOLA", 0.9, True, 0.0)
        state = filtro.update(None, 0.0, False, 0.2)
        self.assertEqual(state.candidate, "HOLA")
        state = filtro.update(None, 0.0, False, 0.31)
        self.assertIsNone(state.candidate)
        self.assertFalse(state.stable)

    def test_reset(self):
        filtro = StabilityFilter(threshold=0.8, duration=0.5, grace=0.2)
        filtro.update("HOLA", 0.9, True, 0.0)
        filtro.reset()
        self.assertIsNone(filtro.state.candidate)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            StabilityFilter(threshold=0)
        with self.assertRaises(ValueError):
            StabilityFilter(duration=0)
        with self.assertRaises(ValueError):
            StabilityFilter(grace=-1)


if __name__ == "__main__":
    unittest.main()
