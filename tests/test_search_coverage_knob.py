# -*- coding: utf-8 -*-
"""搜尋覆蓋率旋鈕 SV_SEARCH_DISTILL_MULT。

A 臂未設 env 維持倍率 1.0、基礎率 0.02（行為不變）；
B 臂旋鈕設 2.0，基礎率 0.04，弱/強率同步翻倍、
弱:強比例不變（公式對 base 齊次）。壞值回退 1.0、
夾 [0.25,4]。MAX 維持 256。
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "sv_ai_v2"))


def _rates_in_subprocess(env_value):
    """import 時讀 env，須子程序量測（比照 pi mix 測試）。"""
    env = {k: v for k, v in os.environ.items()
           if k != "SV_SEARCH_DISTILL_MULT"}
    if env_value is not None:
        env["SV_SEARCH_DISTILL_MULT"] = env_value
    out = subprocess.run(
        [sys.executable, "-c",
         "import shared_model as sm; "
         "print(sm.SEARCH_DISTILL_MULT, sm.SEARCH_DISTILL_RATE, "
         "sm.SEARCH_DISTILL_MAX)"],
        env=env, cwd=os.path.join(_ROOT, "sv_ai_v2"),
        capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        raise AssertionError(out.stderr)
    mult, rate, cap = out.stdout.strip().split()
    return float(mult), float(rate), int(cap)


class TestCoverageKnob(unittest.TestCase):
    def test_default_unchanged(self):
        self.assertEqual(_rates_in_subprocess(None),
                         (1.0, 0.02, 256))

    def test_env_mult_two(self):
        self.assertEqual(_rates_in_subprocess("2.0"),
                         (2.0, 0.04, 256))

    def test_bad_env_falls_back(self):
        for bad in ("abc", "nan", "inf", "-inf", ""):
            self.assertEqual(
                _rates_in_subprocess(bad), (1.0, 0.02, 256), bad)

    def test_env_clamped(self):
        self.assertEqual(_rates_in_subprocess("99"),
                         (4.0, 0.08, 256))
        self.assertEqual(_rates_in_subprocess("-1"),
                         (0.25, 0.005, 256))

    def test_rates_double_ratio_preserved(self):
        from shared_model import search_distill_rates
        for w in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
            weak1, strong1 = search_distill_rates(0.02, w)
            weak2, strong2 = search_distill_rates(0.04, w)
            self.assertAlmostEqual(weak2, 2 * weak1, msg=w)
            self.assertAlmostEqual(strong2, 2 * strong1, msg=w)
            if strong1 > 0:
                self.assertAlmostEqual(
                    weak2 / strong2, weak1 / strong1, msg=w)

    def test_weak_strong_floor_values(self):
        from shared_model import search_distill_rates
        # 弱佔比 0.2：弱 6%→12%、強 1%→2%、期望總率翻倍
        self.assertEqual(
            tuple(round(x, 6)
                  for x in search_distill_rates(0.04, 0.2)),
            (0.12, 0.02))
        # 強下限 = 基礎率 25%：0.5%→1%（弱佔比高時觸發）
        _weak, strong = search_distill_rates(0.04, 0.9)
        self.assertGreaterEqual(strong, 0.01 - 1e-9)

    def test_knob_option_env_mapping(self):
        from parallel_arms import KNOB_OPTIONS, knob_by_key
        knob = knob_by_key("search_coverage_x2")
        self.assertIsNotNone(knob)
        self.assertEqual(knob["env"],
                         {"SV_SEARCH_DISTILL_MULT": "2.0"})
        # 排 pi mix 之後、職業身分回退對照之前
        # Step347：覆蓋率 ×2 升首選，pi mix 回退排第二。
        self.assertEqual(KNOB_OPTIONS[4][0],
                         "search_evo_x6")
        self.assertEqual(KNOB_OPTIONS[11][0],
                         "search_coverage_x2")

    def test_manifest_and_command_env(self):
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
                json.dump({"total_steps": 61840}, f)
            result = create_arm_b(
                base_dir=tmp, knob_key="search_coverage_x2")
            self.assertTrue(result["ok"], result)
            manifest = load_manifest(tmp)
            self.assertEqual(manifest["env"],
                             {"SV_SEARCH_DISTILL_MULT": "2.0"})
            _cmd, env = build_arm_b_command(base_dir=tmp)
            self.assertEqual(env["SV_SEARCH_DISTILL_MULT"], "2.0")

    def test_monitor_shows_mult_and_rate(self):
        from shared_model import format_search_distill_monitor
        text = format_search_distill_monitor({
            "search_distill_applied": 120,
            "search_distill_queries": 120,
            "search_distill_changed": 20,
            "search_distill_weak_applied": 60,
            "search_distill_weak_queries": 60,
            "search_distill_strong_applied": 60,
            "search_distill_strong_queries": 60,
            "search_distill_ms": 40000.0,
            "search_distill_weak_share_est": 0.3,
            "search_distill_weak_rate": 0.12,
            "search_distill_strong_rate": 0.02,
            "search_distill_mix": 1.0,
            "search_distill_mult": 2.0,
            "search_distill_rate": 0.04,
            "search_distill_by_slug": {},
            "search_distill_failed": 0,
            "search_distill_empty_pi": 0,
        })
        self.assertIn("mult=2.0,fpu=flat,temp=None,eps=None,evo_mult=None,evo_order=None(事件None,重標None,少傷None),order_relabel=None(buff事件None,重標None,增攻None;setup事件None,重標None,護符None,紋章None,增幅None),card_id=None(unknown率None,殘差norm中位None),sh=0(m=None,重疊None,top1=None,合法None,distinctNone,maxNNone,argmaxVisNone,piH=None),葉批=0(calls/q=None,states/q=None,max批/q=None),進化None/None(門擋None/None),基率=0.04", text)
        self.assertIn("弱率=0.12", text)


if __name__ == "__main__":
    unittest.main()
