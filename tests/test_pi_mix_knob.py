# -*- coding: utf-8 -*-
"""標籤品質第一刀：搜尋 pi mix 旋鈕 SV_SEARCH_PI_MIX。

Step347 併主線後預設 1.0（兩臂一致）；B 臂回退旋鈕設 0.75，
標籤＝pi'（刪雙重 prior 錨定）。壞值回退預設、夾 [0,1]。
"""
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "sv_ai_v2"))


def _mix_in_subprocess(env_value):
    """import 時讀 env，須子程序量測（比照 dropout 測試）。"""
    env = {k: v for k, v in os.environ.items()
           if k != "SV_SEARCH_PI_MIX"}
    if env_value is not None:
        env["SV_SEARCH_PI_MIX"] = env_value
    out = subprocess.run(
        [sys.executable, "-c",
         "import shared_model as sm; print(sm.SEARCH_DISTILL_MIX)"],
        env=env, cwd=os.path.join(_ROOT, "sv_ai_v2"),
        capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        raise AssertionError(out.stderr)
    return float(out.stdout.strip())


class TestPiMixKnob(unittest.TestCase):
    def test_default_mix_is_one(self):
        # Step347：判讀 +4.5/-1.5pp 灰區，Nai 拍板併主線。
        self.assertEqual(_mix_in_subprocess(None), 1.0)

    def test_env_mix_one(self):
        self.assertEqual(_mix_in_subprocess("1.0"), 1.0)

    def test_bad_env_falls_back(self):
        for bad in ("abc", "nan", "inf", "-inf", ""):
            self.assertEqual(_mix_in_subprocess(bad), 1.0, bad)

    def test_env_clamped(self):
        self.assertEqual(_mix_in_subprocess("2.5"), 1.0)
        self.assertEqual(_mix_in_subprocess("-1"), 0.0)

    def test_blend_mix_one_equals_search_pi(self):
        from alphazero_search import blend_search_pi
        model_pi = np.array([0.7, 0.2, 0.1], dtype=np.float32)
        search_pi = np.array([0.1, 0.3, 0.6], dtype=np.float32)
        mask = np.ones(3, dtype=np.float32)
        out = blend_search_pi(model_pi, search_pi, mask, mix=1.0)
        np.testing.assert_allclose(out, search_pi, atol=1e-6)

    def test_blend_mix_075_unchanged(self):
        from alphazero_search import blend_search_pi
        model_pi = np.array([0.7, 0.2, 0.1], dtype=np.float32)
        search_pi = np.array([0.1, 0.3, 0.6], dtype=np.float32)
        mask = np.ones(3, dtype=np.float32)
        out = blend_search_pi(model_pi, search_pi, mask, mix=0.75)
        expected = 0.25 * model_pi + 0.75 * search_pi
        np.testing.assert_allclose(out, expected, atol=1e-6)

    def test_knob_option_env_mapping(self):
        from parallel_arms import KNOB_OPTIONS, knob_by_key
        knob = knob_by_key("search_pi_mix_075")
        self.assertIsNotNone(knob)
        self.assertEqual(knob["env"], {"SV_SEARCH_PI_MIX": "0.75"})
        # Step347 pi mix 併主線後覆蓋率 ×2 升下拉首選；
        # pi mix 回退對照排第二，職業身分回退對照排第三。
        self.assertEqual(KNOB_OPTIONS[0][0],
                         "search_coverage_x2")
        self.assertEqual(KNOB_OPTIONS[1][0],
                         "search_pi_mix_075")
        self.assertEqual(KNOB_OPTIONS[2][0],
                         "class_identity_off")

    def test_manifest_and_command_env(self):
        import json
        from parallel_arms import (build_arm_b_command, create_arm_b,
                                   load_manifest)
        with tempfile.TemporaryDirectory() as tmp:
            data = os.path.join(tmp, "data")
            os.makedirs(os.path.join(data, "model_backups"))
            with open(os.path.join(data, "model_backups",
                                   "020_test.pt"), "wb") as f:
                f.write(b"weights")
            with open(os.path.join(
                    data, "sandbox_selected_model.json"),
                    "w", encoding="utf-8") as f:
                json.dump({"weights_path":
                           "data/model_backups/020_test.pt"}, f)
            with open(os.path.join(
                    data, "sandbox_train_state.json"),
                    "w", encoding="utf-8") as f:
                json.dump({"total_steps": 60304}, f)
            result = create_arm_b(base_dir=tmp,
                                  knob_key="search_pi_mix_075")
            self.assertTrue(result["ok"], result)
            manifest = load_manifest(tmp)
            self.assertEqual(manifest["env"],
                             {"SV_SEARCH_PI_MIX": "0.75"})
            _cmd, env = build_arm_b_command(base_dir=tmp)
            self.assertEqual(env["SV_SEARCH_PI_MIX"], "0.75")

    def test_monitor_shows_mix(self):
        from shared_model import format_search_distill_monitor
        text = format_search_distill_monitor({
            "search_distill_applied": 10,
            "search_distill_queries": 12,
            "search_distill_changed": 3,
            "search_distill_weak_applied": 4,
            "search_distill_weak_queries": 5,
            "search_distill_strong_applied": 6,
            "search_distill_strong_queries": 7,
            "search_distill_ms": 100.0,
            "search_distill_weak_share_est": 0.3,
            "search_distill_weak_rate": 0.06,
            "search_distill_strong_rate": 0.01,
            "search_distill_mix": 1.0,
            "search_distill_by_slug": {},
            "search_distill_failed": 0,
            "search_distill_empty_pi": 0,
        })
        self.assertIn("mix=1.0", text)


if __name__ == "__main__":
    unittest.main()
