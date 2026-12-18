# -*- coding: utf-8 -*-
"""線F31 獎勵六輪：超大整數溢位、max_turns 被忽略、
損壞容器/dict 拋錯、turn 累計器矛盾、摘要局數矛盾。"""
import math
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import reward_system as r  # noqa

BIG = 10 ** 400


class _BadDict(dict):
    def get(self, *args):
        raise RuntimeError("boom")


class TestF31(unittest.TestCase):
    def test_huge_int_no_overflow_saturates(self):
        # 原 float(10**400) OverflowError 全路徑崩潰
        self.assertAlmostEqual(r.hp_shaping([BIG, 0], 0), 0.15)
        self.assertAlmostEqual(r.hp_shaping([-BIG, 0], 0), -0.15)
        self.assertAlmostEqual(r.board_shaping([BIG, -BIG], 0), 0.10)
        self.assertAlmostEqual(r.shaping_scale(BIG), 0.1)
        self.assertEqual(r.turn_efficiency(0, 0, BIG), 0.0)
        self.assertEqual(r.turn_efficiency(-1, 0, BIG), -0.05)
        self.assertTrue(math.isfinite(
            r.training_value_target(0, 0)))
        self.assertTrue(math.isfinite(
            r.reward_breakdown(0, 0, [BIG, 0], [BIG, 0], 10,
                               shaping=BIG)["target"]))
        good = types.SimpleNamespace(atk=BIG, hp=1)
        self.assertEqual(
            r.board_value_of([[good], []], [[], []], 0), 1001.0)
        summ = r.reward_stats_summary({
            "games": BIG,
            "main": {"games": BIG, "wins": BIG, "raw_sum": BIG},
            "opponent": {"games": BIG, "losses": BIG,
                         "raw_sum": -BIG}})
        self.assertTrue(math.isfinite(summ["main"]["avg_raw"]))
        direct = {"games": 1, "zero_sum_check": BIG,
                  "main": {"avg_raw": BIG, "avg_outcome": 0,
                           "avg_hp_shaping": 0, "avg_board_shaping": 0,
                           "avg_efficiency": 0},
                  "opponent": {"avg_raw": 0, "avg_outcome": 0,
                               "avg_hp_shaping": 0,
                               "avg_board_shaping": 0,
                               "avg_efficiency": 0}}
        self.assertEqual(r.format_reward_summary(direct), "")

    def test_max_turns_honored(self):
        # 原 max_turns 完全被忽略，傳 10/100 結果相同
        self.assertAlmostEqual(
            r.turn_efficiency(0, 0, 5, max_turns=10), 0.05)
        self.assertAlmostEqual(
            r.turn_efficiency(-1, 0, 5, max_turns=10), -0.025)
        self.assertAlmostEqual(
            r.turn_efficiency(-1, 0, 5, max_turns=100), -0.0025)
        # 預設與損壞值維持既有行為
        self.assertAlmostEqual(r.turn_efficiency(0, 0, 5), 0.075)
        for bad in (0, -5, "x", None, True, float("inf")):
            self.assertAlmostEqual(
                r.turn_efficiency(0, 0, 5, max_turns=bad), 0.075)
            self.assertAlmostEqual(
                r.turn_efficiency(-1, 0, 20, max_turns=bad), -0.05*20/60)  # 線KI255

    def test_raising_containers_no_crash(self):
        class BadSeq:
            def __getitem__(self, i):
                raise RuntimeError("boom")

        class BadList(list):
            def __iter__(self):
                raise RuntimeError("boom")

        self.assertEqual(r.hp_shaping(BadSeq(), 0), 0.0)
        self.assertEqual(r.board_value_of(BadSeq(), [[], []], 0), 0.0)
        self.assertEqual(
            r.board_value_of([BadList(), []], [[], []], 0), 0.0)
        # 護符 dict/card get 拋錯：以佔格 1 計不崩潰
        self.assertEqual(
            r.board_value_of([[], []], [[_BadDict()], []], 0), 1.0)
        self.assertEqual(r.board_value_of(
            [[], []], [[{"card": _BadDict()}], []], 0), 1.0)
        # 統計：損壞 breakdown/reward/result/stats 不崩潰
        s = r.empty_reward_stats()
        r.update_reward_stats(s, {"reward": {
            "0": _BadDict({"outcome": 1}),
            "1": {"outcome": -1, "raw": -1}}})
        self.assertEqual(s["games"], 1)
        self.assertEqual(s["opponent"]["losses"], 1)
        self.assertIsInstance(
            r.update_reward_stats(
                r.empty_reward_stats(), {"reward": _BadDict()}), dict)
        self.assertIsInstance(
            r.update_reward_stats(
                r.empty_reward_stats(), _BadDict({"reward": {}})), dict)
        self.assertEqual(
            r.reward_stats_summary(_BadDict({"games": 1})), {"games": 0})
        self.assertEqual(r.format_reward_summary(_BadDict({"games": 1})), "")

    def test_turn_accumulator_sanitized(self):
        # 原損壞累計器使 avg_turn 天文/負值/被稀釋
        for preset in ({"_turn_sum": 1e308, "_turn_games": 1},
                       {"_turn_sum": -50, "_turn_games": 1},
                       {"_turn_sum": 50, "_turn_games": 0},
                       {"_turn_sum": 1000, "_turn_games": 2},
                       {"_turn_sum": 20, "_turn_games": 100}):
            s = r.empty_reward_stats()
            s.update(preset)
            r.update_reward_stats(s, {
                "turn": 10,
                "reward": r.episode_rewards(0, [10, 0], [0, 0], 10)})
            self.assertEqual(s["avg_turn"], 10.0, preset)
        # 合法累計照常平均
        s = r.empty_reward_stats()
        for turn in (8, 12):
            r.update_reward_stats(s, {
                "turn": turn,
                "reward": r.episode_rewards(0, [10, 0], [0, 0], turn)})
        self.assertEqual(s["avg_turn"], 10.0)

    def test_summary_games_consistent(self):
        # 原頂層 10 局、雙方各 1 局，摘要/顯示捏造局數
        s = {"games": 10, "avg_turn": 10,
             "main": {"games": 1, "wins": 1, "raw_sum": 1,
                      "outcome_sum": 1},
             "opponent": {"games": 1, "losses": 1, "raw_sum": -1,
                          "outcome_sum": -1}}
        summ = r.reward_stats_summary(s)
        self.assertEqual(summ["games"], 1)
        text = r.format_reward_summary(s)
        self.assertIn("1 局", text)
        self.assertNotIn("10 局", text)
        # 雙方局數不一致視損壞不捏造
        s["opponent"]["games"] = 2
        self.assertEqual(r.reward_stats_summary(s), {"games": 0})
        self.assertEqual(r.format_reward_summary(s), "")
        # 全和局零和檢查為負屬正常，顯示不得誤稱應約 0
        s = r.empty_reward_stats()
        r.update_reward_stats(s, {
            "turn": 40,
            "reward": r.episode_rewards(-1, [10, 10], [0, 0], 40)})
        text = r.format_reward_summary(s)
        self.assertIn("和局為負", text)
        self.assertNotIn("（應約 0）", text)


if __name__ == "__main__":
    unittest.main()
