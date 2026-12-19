# -*- coding: utf-8 -*-
"""Step352 探索溫度旋鈕＋弱套切片 token 正規化。"""
import os
import sys
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "sv_ai_v2"))

import parallel_arms as pa  # noqa: E402
import shared_model as sm  # noqa: E402


class ExploreTemperatureTest(unittest.TestCase):
    def test_default_half_and_knob_first(self):
        self.assertEqual(sm.EXPLORE_TEMPERATURE, 0.5)
        key, label, env = pa.KNOB_OPTIONS[2]
        self.assertEqual(key, "explore_temp_15")
        self.assertIn("1.5", label)
        self.assertEqual(env, {"SV_EXPLORE_TEMPERATURE": "1.5"})
        key1, _label1, env1 = pa.KNOB_OPTIONS[3]
        self.assertEqual(key1, "explore_temp_1")
        self.assertEqual(env1, {"SV_EXPLORE_TEMPERATURE": "1.0"})

    def test_fpu_root0_demoted_labelled_ineffective(self):
        keys = [k for k, _l, _e in pa.KNOB_OPTIONS]
        self.assertGreater(keys.index("fpu_root0"), 0)
        self.assertIn(
            "已判無效", pa.knob_by_key("fpu_root0")["label"])

    def test_monitor_prints_temperature(self):
        out = sm.format_search_distill_monitor(
            {"explore_temperature": 1.0})
        self.assertIn("temp=1.0", out)

    def test_weak_slice_matches_display_name(self):
        rows = [
            {"g": 0, "outcome": "win", "model_first": True,
             "model_deck": 0},
            {"g": 1, "outcome": "lose", "model_first": False,
             "model_deck": 0},
            {"g": 2, "outcome": "win", "model_first": True,
             "model_deck": 1},
            {"g": 3, "outcome": "win", "model_first": False,
             "model_deck": 2},
        ]
        stats = pa.head_to_head_stats(
            rows,
            deck_names=["Amulet Havencraft",
                        "Spellboost Runecraft",
                        "Tempo Forestcraft"],
            weak_tokens=["amulet_havencraft",
                               "spellboost_runecraft"])
        self.assertEqual(stats["weak"]["games"], 3)
        text = pa.format_head_to_head(stats, games=4, seed=1)
        self.assertIn("弱套切片（B 用弱套，3 局）", text)
        self.assertNotIn("token 未命中", text)


if __name__ == "__main__":
    unittest.main()
