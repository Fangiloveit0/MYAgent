# -*- coding: utf-8 -*-
"""線B21 獎勵二輪：統計損壞防護、avg_turn 分母、gamma 夾限、場面價值。"""
import os, sys, types, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import reward_system as r  # noqa


class TestB21(unittest.TestCase):
    def test_avg_turn_only_counted_games(self):
        s = r.empty_reward_stats()
        r.update_reward_stats(s, {"reward": r.episode_rewards(
            0, [20, 0], [0, 0], 10)})  # 無 turn
        r.update_reward_stats(s, {"reward": r.episode_rewards(
            0, [20, 0], [0, 0], 10), "turn": 10})
        self.assertEqual(r.reward_stats_summary(s)["avg_turn"], 10.0)

    def test_corrupt_stats_no_crash(self):
        for bad in ({"games": "x", "main": {}, "opponent": {}},
                    {"games": 1, "main": "x", "opponent": {}},
                    {"games": 1, "main": {"games": "x"},
                     "opponent": {"games": 1}}):
            r.update_reward_stats(bad, {"reward": r.episode_rewards(
                0, [20, 0], [0, 0], 10), "turn": 5})
            self.assertIsInstance(r.reward_stats_summary(bad), dict)
            self.assertIsInstance(r.format_reward_summary(bad), str)

    def test_potential_gamma_clamped(self):
        self.assertAlmostEqual(
            r.potential_shaping(0, 0.2, gamma=5), 0.2)
        self.assertAlmostEqual(
            r.potential_shaping(0, 0.2, gamma=-1), 0.0)

    def test_board_value_amulet_and_dead(self):
        # shared_model 不需 torch 的 _board_value
        import shared_model as sm
        env = types.SimpleNamespace(
            boards=[[types.SimpleNamespace(atk=3, hp=3),
                     types.SimpleNamespace(atk=5, hp=0),
                     types.SimpleNamespace(atk=-2, hp=4)], []],
            amulet_entities=[[{"card": {"hp": 2}},
                              {"card": {}}], []])
        # 3+3 + 0+4 + 護符2 + 護符1 = 13
        self.assertEqual(sm._board_value(env, 0), 13.0)
        self.assertEqual(sm._board_value(env, 1), 0.0)


if __name__ == "__main__":
    unittest.main()
