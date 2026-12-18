import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "sv_ai_v2"))
from shared_model import (  # noqa: E402
    _samples_to_arrays, _validate_arrays, mix_value_target)


class TestMixValueTarget(unittest.TestCase):
    def test_alpha_quarter(self):
        self.assertAlmostEqual(mix_value_target(1.0, -1.0), 0.5)
        self.assertAlmostEqual(mix_value_target(-1.0, 1.0), -0.5)
        self.assertAlmostEqual(mix_value_target(1.0, 0.2), 0.8)

    def test_sign_preserved(self):
        for outcome in (1.0, -1.0):
            for root in (-1.0, -0.3, 0.0, 0.7, 1.0):
                mixed = mix_value_target(outcome, root)
                self.assertEqual(mixed > 0, outcome > 0)

    def test_missing_or_bad_root(self):
        self.assertEqual(mix_value_target(1.0, None), 1.0)
        self.assertEqual(mix_value_target(-1.0, float("nan")), -1.0)
        self.assertEqual(mix_value_target(1.0, "x"), 1.0)
        self.assertEqual(mix_value_target(1.0, True), 1.0)

    def test_root_clipped_alpha_capped(self):
        self.assertAlmostEqual(mix_value_target(1.0, 5.0), 1.0)
        self.assertAlmostEqual(
            mix_value_target(1.0, -1.0, alpha=0.9), 0.0)

    def test_mixed_target_passes_buffer_validation(self):
        state = (np.zeros(47), np.zeros((9, 24)),
                 np.zeros((5, 24)), np.zeros((5, 24)))
        pi = np.zeros(246); pi[158] = 1.0
        samples = [(state, pi, mix_value_target(1.0, -0.4), 158),
                   (state, pi, mix_value_target(-1.0, 0.9), 158)]
        arrays = _samples_to_arrays(samples)
        self.assertTrue(_validate_arrays(arrays))
        self.assertAlmostEqual(float(arrays["target"][0]), 0.65,
                               places=5)


if __name__ == "__main__":
    unittest.main()
