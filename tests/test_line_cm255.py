"""線CM255：趨勢/摘要 NaN 污染稽核。

修：_sparkline NaN/Inf/字串崩潰、load_training_curve
winrate NaN 污染與 vs_old 非 dict 崩潰、format_training_curve
印 nan%/loss NaN 誤判持平、overnight 摘要印 nan 小時/CR/
inf%、ladder elapsed nan 小時、anti_overfit 平均/gap
nan 與超大整數 Overflow。
"""
import json
import math
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))

import anti_overfit as ao  # noqa: E402
import control_panel as cp  # noqa: E402
import ladder_sandbox as ls  # noqa: E402
import overnight_training as ov  # noqa: E402

NAN = float("nan")
INF = float("inf")


class TestSparklineAndCurve(unittest.TestCase):
    def test_sparkline_skips_bad_points(self):
        self.assertEqual(cp._sparkline([0.4, NAN, 0.6]),
                         cp._sparkline([0.4, 0.6]))
        self.assertEqual(cp._sparkline([0.4, INF, "x", True]), "")
        self.assertEqual(cp._sparkline(None), "")

    def test_load_curve_sanitizes_nan_winrate(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "data"))
            with open(os.path.join(
                    d, "data", "train_eval.jsonl"), "w",
                    encoding="utf-8") as f:
                f.write('{"vs_old": {"winrate": NaN, "games": 10},'
                        ' "vs_random": {"winrate": Infinity},'
                        ' "loss": NaN}\n')
                f.write('{"vs_old": "bad", "loss": 1.5}\n')
                f.write('{"vs_old": {"winrate": 0.6},'
                        ' "loss": 1.0}\n')
            curve = cp.load_training_curve(d, recent=NAN)
        points = curve["eval_points"]
        self.assertIsNone(points[0]["vs_old"])
        self.assertIsNone(points[0]["vs_random"])
        self.assertIsNone(points[0]["loss"])
        self.assertIsNone(points[1]["vs_old"])
        self.assertEqual(points[2]["vs_old"], 0.6)
        # NaN 點不計入釘住檢測（僅 1 有效點）
        self.assertFalse(curve["flat_winrate"]["flat"])
        self.assertEqual(curve["flat_winrate"]["points"], 1)
        text = cp.format_training_curve(curve)
        self.assertNotIn("nan", text.lower())
        self.assertIn("60.0%", text)

    def test_format_curve_direct_bad_values(self):
        text = cp.format_training_curve({
            "eval_points": [
                {"vs_old": NAN, "vs_random": INF, "loss": NAN},
                {"vs_old": 0.6, "vs_random": "x", "loss": 2.0},
                {"vs_old": 0.7, "loss": 1.0},
                "bad-row",
            ],
            "eval_total": 4,
            "flat_winrate": {"flat": True, "value": NAN,
                             "points": 2},
            "match_recent": {"games": NAN, "wins": 1,
                             "losses": 1, "winrate": NAN},
        })
        self.assertNotIn("nan", text.lower())
        self.assertNotIn("inf", text.lower())
        self.assertIn("60.0% → 70.0%", text)
        # loss 只計有限 2 筆：2.0 -> 1.0 下降，非 NaN 持平
        self.assertIn("下降", text)
        self.assertIn("尚無已判定對局紀錄", text)

    def test_format_curve_valid_unchanged(self):
        text = cp.format_training_curve({
            "eval_points": [{"vs_old": 0.5, "loss": 2.0},
                            {"vs_old": 0.6, "loss": 1.0}],
            "eval_total": 2,
            "match_recent": {"games": 2, "wins": 1,
                             "losses": 1, "winrate": 0.5},
        })
        self.assertIn("50.0% → 60.0%", text)
        self.assertIn("最近 2 局對局勝率：50.0%", text)


class TestOtherSummaries(unittest.TestCase):
    def test_overnight_nan(self):
        text = ov.format_overnight_summary({
            "elapsed_hours": NAN,
            "state": {"last_cr": NAN,
                      "best_variant_winrate": INF},
            "round_history": [{"round": 1, "cr": NAN},
                              "bad", {"round": 2, "cr": 1600}],
        })
        self.assertNotIn("nan", text.lower())
        self.assertNotIn("inf", text.lower())
        self.assertIn("耗時 —", text)
        self.assertIn("CR 1600", text)
        self.assertNotIn("天梯 CR", text)
        # 字串耗時原崩潰
        self.assertIn("耗時 —", ov.format_overnight_summary(
            {"elapsed_hours": "x"}))
        # 正常值格式不變
        ok = ov.format_overnight_summary({
            "elapsed_hours": 1.5,
            "state": {"last_cr": 1600.4, "last_tier": "A",
                      "best_variant_winrate": 0.6}})
        self.assertIn("耗時 1.50 小時", ok)
        self.assertIn("天梯 CR：1600（A）", ok)
        self.assertIn("60.0%", ok)

    def test_sandbox_elapsed_nan(self):
        for bad in (NAN, INF, True, 10 ** 400):
            text = ls.format_sandbox_summary(
                {"elapsed_hours": bad, "state": {}})
            self.assertIn("耗時 —", text)
            self.assertNotIn("nan 小時", text)
        ok = ls.format_sandbox_summary(
            {"elapsed_hours": 2.5, "state": {}})
        self.assertIn("耗時 2.50 小時", ok)
        self.assertEqual(ls._safe_float(10 ** 400, 1.5), 1.5)
        self.assertEqual(ls._safe_int(10 ** 400, 7), 7)

    def test_anti_overfit_nan(self):
        text = ao.format_validation_detail({
            "games": 1, "wins": 1, "losses": 0, "draws": 0,
            "first_wins": 1, "first_games": 1,
            "second_wins": 0, "second_games": 0,
            "avg_turn": NAN, "avg_hp_diff": INF})
        self.assertNotIn("nan", text.lower())
        self.assertNotIn("inf", text.lower())
        ok = ao.format_validation_detail({
            "games": 1, "wins": 1, "losses": 0, "draws": 0,
            "first_wins": 1, "first_games": 1,
            "second_wins": 0, "second_games": 0,
            "avg_turn": 9.04, "avg_hp_diff": -2.0})
        self.assertIn("平均終局回合9.0", ok)
        self.assertIn("平均血量差-2.0", ok)
        for gap in (NAN, "x", True):
            text = ao.format_anti_overfit_summary({
                "validation": {"validations": 1,
                               "best_winrate": 0.5,
                               "last_winrate": 0.5},
                "indicators": {"generalization_gap": gap}})
            self.assertNotIn("泛化差距", text)
        # 超大整數平均原 OverflowError
        summary = ao.summarize_validation(
            [{"result": 1, "turn": 10 ** 400, "hp_diff": NAN}])
        self.assertIsNone(summary["avg_turn"])
        self.assertIsNone(summary["avg_hp_diff"])
        json.dumps(summary, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
