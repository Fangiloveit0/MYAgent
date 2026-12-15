"""線CV255：eval_summary 損壞值稽核守衛。

原缺口（實測重現）：winrate NaN/inf/bool/字串/超範圍直接
進摘要污染 best/worst/delta；games 字串/NaN/inf 使
regression_decision_mirror int() 崩潰；vs_old 非 dict 使
eval_points .get 崩潰；loss 巨整數 float 溢位崩潰；
regression="false" 誤計退步；final_turn NaN/inf/巨整數
污染 match 平均或崩潰。修後損壞欄位一律 None/unknown，
不編造；正常紀錄行為不變。
"""
import math
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))

import replay_query as rq  # noqa: E402


def rec(winrate=0.5, games=30, **kw):
    r = {"episodes": 100,
         "vs_old": {"games": games, "winrate": winrate},
         "vs_random": {"games": 30, "winrate": 0.9},
         "regression": False}
    r.update(kw)
    return r


class TestCorruptWinrate(unittest.TestCase):
    def test_bad_winrates_excluded_not_poisoning(self):
        for bad in (float("nan"), float("inf"), float("-inf"),
                    True, "0.5", 1.5, -0.2, 10 ** 400, None, [0.5]):
            s = rq.eval_summary([rec(bad), rec(0.6)])
            self.assertEqual(s["first_vs_old"], 0.6, bad)
            self.assertEqual(s["best_vs_old"], 0.6, bad)
            self.assertIsNone(s["delta_vs_old"], bad)
            self.assertEqual(s["flat_winrate"]["points"], 1, bad)

    def test_boundary_winrates_kept(self):
        s = rq.eval_summary([rec(0.0), rec(1.0)])
        self.assertEqual((s["first_vs_old"], s["latest_vs_old"],
                          s["delta_vs_old"]), (0.0, 1.0, 1.0))


class TestCorruptGamesDecision(unittest.TestCase):
    def test_bad_games_unknown_not_crash(self):
        for bad in ("abc", "30", float("nan"), float("inf"),
                    True, 30.9, -5, None, [30]):
            self.assertEqual(
                rq.regression_decision_mirror(
                    {"games": bad, "winrate": 0.4}),
                "unknown", bad)
            s = rq.eval_summary([rec(0.4, games=bad)])
            self.assertEqual(s["points"], 1, bad)

    def test_inconsistent_counts_unknown(self):
        # 120 局 0 勝卻 winrate 0.9：竄改紀錄不可判 pass
        self.assertEqual(rq.regression_decision_mirror(
            {"games": 120, "wins": 0, "losses": 120,
             "draws": 0, "winrate": 0.9}), "unknown")
        self.assertEqual(rq.regression_decision_mirror(
            {"games": 30, "wins": 15, "losses": 10,
             "draws": 0, "winrate": 0.5}), "unknown")

    def test_normal_decisions_unchanged(self):
        self.assertEqual(rq.regression_decision_mirror(
            {"games": 30, "wins": 12, "losses": 18,
             "draws": 0, "winrate": 0.4}), "extend")
        self.assertEqual(rq.regression_decision_mirror(
            {"games": 120, "wins": 72, "losses": 48,
             "draws": 0, "winrate": 0.6}), "pass")
        self.assertEqual(rq.regression_decision_mirror(
            {"games": 120.0, "winrate": 0.4}), "regression")


class TestCorruptRecords(unittest.TestCase):
    def test_non_dict_vs_and_container(self):
        s = rq.eval_summary([{"vs_old": "bad",
                              "vs_random": [1]}, rec(0.6)])
        self.assertEqual(s["latest_vs_old"], 0.6)
        for bad in (123, "abc", {"vs_old": {}}, None):
            self.assertEqual(rq.eval_summary(bad)["points"], 0, bad)
            self.assertEqual(
                rq.match_winrate_summary(bad)["total"], 0, bad)

    def test_loss_and_regression_and_episodes(self):
        p = rq.eval_points([rec(loss=10 ** 400,
                                regression="false",
                                episodes=float("nan"))])[0]
        self.assertIsNone(p["loss"])
        self.assertFalse(p["regression"])
        self.assertIsNone(p["episodes"])
        p = rq.eval_points([rec(loss="1.5", regression=True,
                                episodes=200)])[0]
        self.assertIsNone(p["loss"])  # 字串 loss 不採信
        self.assertTrue(p["regression"])
        self.assertEqual(p["episodes"], 200)
        s = rq.eval_summary([rec(loss=2.5), rec(loss=1.5)])
        self.assertEqual(s["loss_delta"], -1.0)

    def test_match_final_turn(self):
        s = rq.match_winrate_summary([
            {"result": "win", "final_turn": float("nan")},
            {"result": "lose", "final_turn": float("inf")},
            {"result": "win", "final_turn": True},
            {"result": "win", "final_turn": 10 ** 400},
            {"result": "win", "final_turn": -3},
            {"result": "lose", "final_turn": 10},
        ])
        self.assertEqual(s["avg_final_turn"], 10.0)
        self.assertTrue(math.isfinite(s["avg_final_turn"]))


if __name__ == "__main__":
    unittest.main()
