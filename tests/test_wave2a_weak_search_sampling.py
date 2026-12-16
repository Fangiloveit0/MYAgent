import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "sv_ai_v2"))
from shared_model import search_distill_rates  # noqa: E402


class TestWeakSearchRates(unittest.TestCase):
    def test_weak_tripled_budget_neutral(self):
        weak, strong = search_distill_rates(0.02, 0.2)
        self.assertAlmostEqual(weak, 0.06)
        self.assertAlmostEqual(strong, 0.01)
        self.assertAlmostEqual(0.2 * weak + 0.8 * strong, 0.02)

    def test_budget_neutral_across_shares(self):
        for w in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
            weak, strong = search_distill_rates(0.02, w)
            avg = w * weak + (1 - w) * strong
            self.assertLessEqual(avg, 0.02 * 1.03, w)
            self.assertGreaterEqual(weak, strong, w)
            self.assertGreaterEqual(strong, 0.005 - 1e-9, w)

    def test_weak_share_cap(self):
        weak, strong = search_distill_rates(0.02, 0.5)
        self.assertAlmostEqual(weak, 0.034)
        self.assertAlmostEqual(0.5 * weak + 0.5 * strong, 0.02)

    def test_edges(self):
        self.assertEqual(search_distill_rates(0.0, 0.2), (0.0, 0.0))
        self.assertEqual(search_distill_rates(None, 0.2), (0.0, 0.0))
        self.assertEqual(search_distill_rates(0.02, 1.0), (0.02, 0.0))
        weak, strong = search_distill_rates(0.02, 0.0)
        self.assertAlmostEqual(strong, 0.02)
        weak, strong = search_distill_rates(0.02, float("nan"))
        self.assertTrue(math.isfinite(weak + strong))


if __name__ == "__main__":
    unittest.main()
