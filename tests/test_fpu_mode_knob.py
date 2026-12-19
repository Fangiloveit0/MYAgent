# -*- coding: utf-8 -*-
"""FPU 形狀旋鈕 SV_FPU_MODE=flat|root0|sqrt（預設 flat）。"""
import math
import os
import sys
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "sv_ai_v2"))

import alphazero_search as az  # noqa: E402
import parallel_arms as pa  # noqa: E402
import shared_model as sm  # noqa: E402


class FpuModeKnobTest(unittest.TestCase):
    def setUp(self):
        self._old = os.environ.pop("SV_FPU_MODE", None)

    def tearDown(self):
        os.environ.pop("SV_FPU_MODE", None)
        if self._old is not None:
            os.environ["SV_FPU_MODE"] = self._old

    def test_default_flat_and_bad_value_fallback(self):
        self.assertEqual(az.fpu_mode(), "flat")
        os.environ["SV_FPU_MODE"] = "bogus"
        self.assertEqual(az.fpu_mode(), "flat")
        os.environ["SV_FPU_MODE"] = " ROOT0 "
        self.assertEqual(az.fpu_mode(), "root0")

    def test_reduction_shapes(self):
        self.assertEqual(az.fpu_reduction("flat", True), 0.2)
        self.assertEqual(az.fpu_reduction("flat", False), 0.2)
        self.assertEqual(az.fpu_reduction("root0", True), 0.0)
        self.assertEqual(az.fpu_reduction("root0", False), 0.2)
        self.assertAlmostEqual(
            az.fpu_reduction("sqrt", True, 0.25), 0.1)
        self.assertAlmostEqual(
            az.fpu_reduction("sqrt", False, 1.0), 0.2)
        self.assertEqual(az.fpu_reduction("sqrt", True, -1), 0.0)
        self.assertEqual(
            az.fpu_reduction("sqrt", True, float("nan")), 0.0)
        self.assertAlmostEqual(
            az.fpu_reduction("sqrt", True, 4.0), 0.2)

    def test_knob_options_first_is_explore_temp(self):
        # Step353：root0 已判無效排後，首選探索溫度 1.5。
        key, _label, env = pa.KNOB_OPTIONS[0]
        self.assertEqual(key, "explore_temp_15")
        self.assertEqual(
            env, {"SV_EXPLORE_TEMPERATURE": "1.5"})
        self.assertEqual(
            pa.knob_by_key("fpu_root0")["env"],
            {"SV_FPU_MODE": "root0"})
        self.assertEqual(
            pa.knob_by_key("fpu_sqrt")["env"],
            {"SV_FPU_MODE": "sqrt"})

    def test_monitor_prints_fpu_mode(self):
        out = sm.format_search_distill_monitor(
            {"search_distill_fpu_mode": "root0"})
        self.assertIn("fpu=root0", out)

    def test_dropdown_width_not_truncating(self):
        src = open(os.path.join(
            _ROOT, "sv_ai_v2", "control_panel.py"),
            encoding="utf-8").read()
        self.assertIn("self.arm_knob_combo, 30", src)
        self.assertIn("480))", src)


if __name__ == "__main__":
    unittest.main()
