# -*- coding: utf-8 -*-
"""線F23 獎勵三輪：玩家/winner 型別、字串序列捏造、統計損壞、board_value 一致。"""
import os, sys, types, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import reward_system as r  # noqa
import shared_model as sm  # noqa

NAN = float("nan"); INF = float("inf")


class TestF23(unittest.TestCase):
    def test_invalid_player_no_fabricated_loss(self):
        # 原 player=2/-1/True 給敗局 -1 或對手視角 shaping
        for p in (2, -1, True, "0", None):
            self.assertEqual(r.outcome_reward(0, p), r.DRAW_REWARD)
            self.assertEqual(r.hp_shaping([20, 0], p), 0.0)
            self.assertEqual(r.board_shaping([20, 0], p), 0.0)
            self.assertEqual(r.turn_efficiency(0, p, 0), 0.0)
        # winner bool 原誤判 player1 勝
        self.assertEqual(r.outcome_reward(True, 1), r.DRAW_REWARD)
        self.assertEqual(r.outcome_reward(False, 0), r.DRAW_REWARD)
        # 正常路徑不變
        self.assertEqual(r.outcome_reward(0, 0), 1.0)
        self.assertEqual(r.outcome_reward(0, 1), -1.0)
        self.assertAlmostEqual(r.hp_shaping([20, 0], 0), 0.15)

    def test_string_and_nonfinite_sequences_no_shaping(self):
        # 原 "20" 被當 [2,0] 捏造 shaping；inf 血量給滿額
        self.assertEqual(r.hp_shaping("20", 0), 0.0)
        self.assertEqual(r.board_shaping("20", 0), 0.0)
        self.assertEqual(r.hp_shaping([INF, 0], 0), 0.0)
        self.assertEqual(r.board_shaping([0, INF], 0), 0.0)
        self.assertEqual(r.hp_shaping([NAN, 0], 0), 0.0)

    def test_update_stats_non_dict_result_no_crash(self):
        for bad in ("x", 123, [1]):
            s = r.empty_reward_stats()
            r.update_reward_stats(s, bad)
            self.assertEqual(s["games"], 0)

    def test_corrupt_breakdown_outcome_not_counted_win(self):
        s = r.empty_reward_stats()
        r.update_reward_stats(s, {"reward": {
            "0": {"outcome": INF, "raw": INF},
            "1": {"outcome": -INF, "raw": NAN}}})
        summ = r.reward_stats_summary(s)
        self.assertEqual(summ["main"]["wins"], 0)
        self.assertEqual(summ["main"]["draws"], 1)
        self.assertEqual(summ["opponent"]["losses"], 0)
        self.assertEqual(summ["opponent"]["draws"], 1)

    def test_format_corrupt_summary_no_crash_no_nan(self):
        s = r.empty_reward_stats()
        r.update_reward_stats(s, {"reward": r.episode_rewards(
            0, [20, 0], [0, 0], 10), "turn": 10})
        summ = r.reward_stats_summary(s)
        summ["avg_turn"] = "x"
        self.assertIsInstance(r.format_reward_summary(summ), str)
        summ["avg_turn"] = NAN
        self.assertNotIn("nan", r.format_reward_summary(summ))
        summ["main"]["avg_raw"] = "x"
        self.assertEqual(r.format_reward_summary(summ), "")
        # games 損壞：摘要不捏造局數
        self.assertEqual(r.reward_stats_summary(
            {"games": "x", "main": {}, "opponent": {}}), {"games": 0})
        self.assertEqual(r.format_reward_summary(
            {"games": "x", "main": {}, "opponent": {}}), "")

    def test_board_value_corrupt_entries(self):
        env = types.SimpleNamespace(
            boards=[[types.SimpleNamespace(atk=3, hp=3),
                     types.SimpleNamespace(atk=INF, hp=3),
                     types.SimpleNamespace(atk="3", hp=3),
                     types.SimpleNamespace(atk=3, hp="3"),
                     None], []],
            amulet_entities=[[{"card": {"hp": INF}},
                              {"card": {"hp": 2}}, "x",
                              {"card": "x"}, None], []])
        # 從者 6+(inf攻夾0+3)+(字串攻不計+3) + 護符 1+2+1+1+1 = 18
        self.assertEqual(sm._board_value(env, 0), 18.0)
        self.assertEqual(sm._board_value(env, -1), 0.0)
        self.assertEqual(sm._board_value(env, True), 0.0)
        short = types.SimpleNamespace(boards=[[]],
                                      amulet_entities=[[]])
        self.assertEqual(sm._board_value(short, 1), 0.0)
        # reward_system 純函式與 shared 一致（module_4 亦委派此函式）
        self.assertEqual(
            r.board_value_of(env.boards, env.amulet_entities, 0), 18.0)


if __name__ == "__main__":
    unittest.main()
