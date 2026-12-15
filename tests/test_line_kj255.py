# -*- coding: utf-8 -*-
"""線KJ255：和局懲罰 -1 等同敗局（Nai 2026-12-15 定版）。

回合上限 60 維持；和局 target 含拖延扣分 clamp [-1,1]；
統計以 result 欄位區分和局/敗局（同值 -1 不誤計）。
"""
import os, sys, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
import reward_system as rs


class TestKJ255(unittest.TestCase):
    def test_draw_equals_loss(self):
        self.assertEqual(rs.DRAW_REWARD, -1.0)
        self.assertEqual(rs.DRAW_REWARD, rs.LOSS_REWARD)
        self.assertEqual(rs.MAX_TURNS, 60)
        for p in (0, 1):
            self.assertEqual(rs.outcome_reward(-1, p), -1.0)
        self.assertIn("和-1", rs.REWARD_MECHANISM_HINT)

    def test_draw_target_clamped_with_efficiency(self):
        # 回合60拖延扣 -0.05，raw -1.05 clamp -1
        self.assertEqual(rs.value_target(-1, 0, 0.0, 60), -1.0)
        # 正 shaping 也救不回敗局最好
        self.assertLess(rs.value_target(-1, 0, 0.25, 60),
                        rs.value_target(1, 0, 0.25, 60))
        for turn in (1, 20, 40, 60):
            t = rs.value_target(-1, 0, 0.25, turn)
            self.assertGreaterEqual(t, -1.0)
            self.assertLessEqual(t, 1.0)

    def test_stats_draw_not_loss(self):
        stats = rs.empty_reward_stats()
        rs.update_reward_stats(stats, {
            "reward": rs.episode_rewards(-1, [10, 10], [0, 0], 60),
            "main_is_first": True, "turn": 60})
        rs.update_reward_stats(stats, {
            "reward": rs.episode_rewards(1, [0, 10], [0, 0], 10),
            "main_is_first": True, "turn": 10})
        self.assertEqual(stats["main"]["draws"], 1)
        self.assertEqual(stats["main"]["losses"], 1)
        self.assertEqual(stats["opponent"]["draws"], 1)
        self.assertEqual(stats["opponent"]["wins"], 1)


if __name__ == "__main__":
    unittest.main()
