# -*- coding: utf-8 -*-
"""線F28 獎勵五輪：護符捏造佔格、屬性崩潰、無效視角 shaping、
極端差溢位、統計矛盾/溢位、avg_turn 天文數字。"""
import math
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import reward_system as r  # noqa


class TestF28(unittest.TestCase):
    def test_amulet_unknown_hp_occupancy(self):
        # 合法 dict 護符血量未知仍以佔格 1 計（線F23 定版）
        self.assertEqual(r.board_value_of([[], []], [[{}], []], 0), 1.0)
        self.assertEqual(
            r.board_value_of([[], []], [[{"card": {"hp": 3}}], []], 0), 3.0)

    def test_follower_property_raising_no_crash(self):
        class Bad:
            @property
            def hp(self):
                raise RuntimeError("boom")

        good = types.SimpleNamespace(atk=2, hp=3)
        self.assertEqual(
            r.board_value_of([[Bad(), good], []], [[], []], 0), 5.0)

    def test_invalid_player_no_shaping_fabrication(self):
        # 原 player=2 仍加 explicit shaping，target 被抬高
        self.assertEqual(r.value_target(0, 2, 0.25, 10), r.DRAW_REWARD)
        self.assertEqual(
            r.value_target(0, "0", 0.25, 10, pass_penalty=0.02),
            r.DRAW_REWARD)
        bd = r.reward_breakdown(0, 2, [20, 0], [0, 0], 10, shaping=0.25)
        self.assertEqual(bd["shaping"], 0.0)
        self.assertEqual(bd["raw"], r.DRAW_REWARD)
        # 合法視角和局 shaping 照常
        self.assertGreater(r.value_target(None, 0, 0.25, 0), r.DRAW_REWARD)

    def test_extreme_finite_diff_saturates_not_zero(self):
        # 原 1e308-(-1e308) 溢位 inf 使 shaping 歸 0 反轉語意
        self.assertAlmostEqual(r.hp_shaping([1e308, -1e308], 0), 0.15)
        self.assertAlmostEqual(r.hp_shaping([-1e308, 1e308], 0), -0.15)
        self.assertAlmostEqual(r.board_shaping([1e308, -1e308], 0), 0.10)
        # 非有限分量仍不捏造（線F23）
        self.assertEqual(r.hp_shaping([float("inf"), 0], 0), 0.0)

    def test_stats_counts_and_sums_consistent(self):
        s = {"games": 1,
             "main": {"games": 1, "wins": 1, "losses": 1, "draws": 1},
             "opponent": {"games": 1, "wins": 1, "losses": 1, "draws": 1}}
        summ = r.reward_stats_summary(s)
        for side in ("main", "opponent"):
            total = (summ[side]["wins"] + summ[side]["losses"]
                     + summ[side]["draws"])
            self.assertLessEqual(total, summ[side]["games"])
        self.assertNotIn("1勝1敗1和", r.format_reward_summary(s))
        # 直接傳入摘要 wins 超過局數不得原樣印
        direct = {"games": 1, "zero_sum_check": 0,
                  "main": {"avg_raw": 0, "avg_outcome": 0,
                           "avg_hp_shaping": 0, "avg_board_shaping": 0,
                           "avg_efficiency": 0, "wins": 999,
                           "losses": 0, "draws": 0},
                  "opponent": {"avg_raw": 0, "avg_outcome": 0,
                               "avg_hp_shaping": 0, "avg_board_shaping": 0,
                               "avg_efficiency": 0, "wins": 0,
                               "losses": 0, "draws": 0}}
        text = r.format_reward_summary(direct)
        self.assertIn("1勝", text)
        self.assertNotIn("999勝", text)
        # 直接摘要天文平均/avg_turn/零和原原樣印
        direct["main"]["avg_raw"] = 1e308
        self.assertEqual(r.format_reward_summary(direct), "")
        direct["main"]["avg_raw"] = 0
        direct["avg_turn"] = 1e308
        direct["zero_sum_check"] = 1e308
        text = r.format_reward_summary(direct)
        self.assertNotIn("平均終局回合", text)
        self.assertNotIn("零和檢查", text)
        # 損壞 breakdown 天文數字原使總和 inf、平均歸 0
        s = r.empty_reward_stats()
        s["games"] = 1
        s["main"]["games"] = 1
        s["main"]["raw_sum"] = 1e308
        s["opponent"]["games"] = 1
        r.update_reward_stats(s, {"reward": {
            "0": {"outcome": 1, "raw": 1e308},
            "1": {"outcome": -1, "raw": -1}}})
        self.assertTrue(math.isfinite(s["main"]["raw_sum"]))
        avg = r.reward_stats_summary(s)["main"]["avg_raw"]
        self.assertTrue(math.isfinite(avg))
        self.assertLessEqual(abs(avg), 2.0)

    def test_avg_turn_astronomical_rejected(self):
        s = r.empty_reward_stats()
        r.update_reward_stats(s, {"reward": r.episode_rewards(
            0, [20, 0], [0, 0], 10), "turn": 1e308})
        self.assertIsNone(r.reward_stats_summary(s)["avg_turn"])
        summ = r.reward_stats_summary({
            "games": 1, "avg_turn": 1e308,
            "main": {"games": 1}, "opponent": {"games": 1}})
        self.assertIsNone(summ["avg_turn"])
        # 合法終局回合照常
        s = r.empty_reward_stats()
        r.update_reward_stats(s, {"reward": r.episode_rewards(
            0, [20, 0], [0, 0], 10), "turn": 12})
        self.assertEqual(r.reward_stats_summary(s)["avg_turn"], 12.0)


if __name__ == "__main__":
    unittest.main()
