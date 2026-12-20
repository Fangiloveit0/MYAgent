# -*- coding: utf-8 -*-
"""進化局面搜尋抽樣旋鈕：預設不變、B 首選 x6、log 印劑量與門擋。"""
import os
import sys
import unittest

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

import parallel_arms
import shared_model


class EvoSearchCoverageTest(unittest.TestCase):
    def test_default_mult_is_one(self):
        self.assertEqual(shared_model.SEARCH_EVO_MULT, 1.0)

    def test_knob_first_option_is_evo_x6(self):
        key, _label, env = parallel_arms.KNOB_OPTIONS[4]
        self.assertEqual(key, "search_evo_x6")
        self.assertEqual(env, {"SV_SEARCH_EVO_MULT": "6.0"})

    def test_monitor_prints_evo_dose_and_gate_blocked(self):
        text = shared_model.format_search_distill_monitor({
            "search_evo_mult": 6.0,
            "search_distill_evo_applied": 3,
            "search_distill_evo_queries": 4,
            "search_distill_evo_gate_blocked": 30,
            "search_distill_evo_eligible": 100,
        })
        self.assertIn("evo_mult=6.0", text)
        self.assertIn("進化3/4(門擋30/100)", text)

    def test_meaningful_excludes_evolve(self):
        mask = [0.0] * 246
        mask[117] = 1.0
        mask[122] = 1.0
        self.assertEqual(
            shared_model.meaningful_actions(mask), [])


if __name__ == "__main__":
    unittest.main()
