# -*- coding: utf-8 -*-
"""線F25 獎勵四輪：字串/bool 捏造、board 崩潰、統計視角翻轉。"""
import math
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import reward_system as r  # noqa

NAN = float("nan")
INF = float("inf")


class TestF25(unittest.TestCase):
    def test_string_bool_elements_no_shaping(self):
        # 原 hp=["20",0] 滿額 0.15、[True,0] 給 0.0075
        self.assertEqual(r.hp_shaping(["20", 0], 0), 0.0)
        self.assertEqual(r.hp_shaping([True, 0], 0), 0.0)
        self.assertEqual(r.board_shaping([0, "20"], 0), 0.0)
        self.assertAlmostEqual(r.hp_shaping([20, 0], 0), 0.15)

    def test_string_bool_target_inputs_no_fabrication(self):
        base = r.value_target(None, 0, 0, 20)
        # 原 shaping="0.2"/True 抬高 target、pass="0.02"/True 扣分
        self.assertEqual(r.value_target(None, 0, "0.2", 20), base)
        self.assertEqual(r.value_target(None, 0, True, 20), base)
        self.assertEqual(
            r.value_target(None, 0, 0, 20, pass_penalty="0.02"), base)
        self.assertEqual(
            r.value_target(None, 0, 0, 20, pass_penalty=True), base)
        self.assertEqual(
            r.reward_breakdown(None, 0, [10, 10], [0, 0], 20,
                               shaping="0.2")["shaping"], 0.0)
        self.assertEqual(r.potential_shaping("0", "0.2"), 0.0)
        self.assertEqual(r.turn_efficiency(0, 0, "1"), 0.0)
        self.assertEqual(r.turn_efficiency(0, 0, True), 0.0)
        self.assertGreater(r.turn_efficiency(0, 0, 1), 0.0)

    def test_shaping_scale_corrupt_steps(self):
        # 原 "50000" 解析、inf 直接全衰減 0.1
        self.assertEqual(r.shaping_scale("50000"), 1.0)
        self.assertEqual(r.shaping_scale(INF), 1.0)
        self.assertEqual(r.shaping_scale(True), 1.0)
        self.assertEqual(r.shaping_scale(0), 1.0)
        self.assertAlmostEqual(r.shaping_scale(50000), 0.1)
        self.assertAlmostEqual(r.shaping_scale(25000), 0.55)

    def test_board_value_non_iterable_and_huge(self):
        # 原 board/護符為 int 迭代崩潰；dict 迭代鍵捏造佔格
        self.assertEqual(r.board_value_of([5, []], [[], []], 0), 0.0)
        self.assertEqual(r.board_value_of([[], []], [5, []], 0), 0.0)
        self.assertEqual(
            r.board_value_of([[], []], [{"a": 1, "b": 2}, []], 0), 0.0)
        self.assertEqual(r.board_value_of("ab", [[], []], 0), 0.0)
        huge = types.SimpleNamespace(atk=1e308, hp=1e308)
        value = r.board_value_of([[huge, huge], []], [[], []], 0)
        self.assertTrue(math.isfinite(value))
        self.assertEqual(value, 4000.0)
        # 場面 shaping 不再因 inf 差歸 0
        self.assertAlmostEqual(
            r.board_shaping([value, 0], 0), 0.10)

    def test_main_is_first_corrupt_no_perspective_flip(self):
        reward = {"0": {"outcome": 1}, "1": {"outcome": -1}}
        for bad in (None, "false", 0, 1):
            s = r.empty_reward_stats()
            r.update_reward_stats(
                s, {"reward": reward, "main_is_first": bad})
            self.assertEqual(s["games"], 0, bad)
        s = r.empty_reward_stats()
        r.update_reward_stats(s, {"reward": reward,
                                  "main_is_first": False})
        self.assertEqual(s["main"]["losses"], 1)
        # turn 字串/bool 原解析進平均終局回合
        s = r.empty_reward_stats()
        r.update_reward_stats(s, {"reward": r.episode_rewards(
            0, [20, 0], [0, 0], 10), "turn": "12"})
        self.assertIsNone(r.reward_stats_summary(s)["avg_turn"])

    def test_stats_summary_sanitized(self):
        summ = r.reward_stats_summary({
            "games": "3", "avg_turn": NAN,
            "main": {"games": True, "wins": "2"},
            "opponent": {"games": 1, "wins": 5}})
        self.assertEqual(summ["games"], 0)
        summ = r.reward_stats_summary({
            "games": 1, "avg_turn": INF,
            "main": {"games": 1, "wins": 5},
            "opponent": {"games": 1}})
        self.assertIsNone(summ["avg_turn"])
        self.assertEqual(summ["main"]["wins"], 1)
        text = r.format_reward_summary({
            "games": 5.9, "zero_sum_check": 0,
            "main": {"avg_raw": 0, "avg_outcome": 0,
                     "avg_hp_shaping": 0, "avg_board_shaping": 0,
                     "avg_efficiency": 0, "wins": "x",
                     "losses": 0, "draws": 0},
            "opponent": {"avg_raw": 0, "avg_outcome": 0,
                         "avg_hp_shaping": 0, "avg_board_shaping": 0,
                         "avg_efficiency": 0, "wins": 0,
                         "losses": 0, "draws": 0}})
        self.assertIn("5 局", text)
        self.assertIn("0勝", text)
        self.assertNotIn("x勝", text)

    def test_hint_draw_not_claimed_exact_opposite(self):
        # 和局雙方各扣 -0.3，非恰為相反數，提示不得誤述
        self.assertNotIn("恰為反方相反數", r.REWARD_MECHANISM_HINT)
        self.assertIn("雙方各扣", r.REWARD_MECHANISM_HINT)


if __name__ == "__main__":
    unittest.main()
