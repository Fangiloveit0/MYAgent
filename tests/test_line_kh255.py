# -*- coding: utf-8 -*-
"""線KH255：和局懲罰 -0.8 定版（Nai 2026-12-15）。

沙盒（shared_model）、一般訓練（module_4_brain）、
針對性訓練（parallel_training）與 MCTS 終局值
（module_4_brain outcome_reward）皆走 reward_system
單一來源，三路 value_target 一致為 -0.8 基準。
"""
import os, sys, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
import reward_system as rs


def _src(name):
    with open(os.path.join(ROOT, "sv_ai_v2", name),
              encoding="utf-8") as f:
        return f.read()


class TestKH255(unittest.TestCase):
    def test_draw_reward_locked(self):
        self.assertEqual(rs.DRAW_REWARD, -0.8)
        self.assertEqual(rs.outcome_reward(-1, 0), -0.8)
        self.assertEqual(rs.outcome_reward(-1, 1), -0.8)
        self.assertEqual(rs.outcome_reward(None, 0), -0.8)
        # 敗局仍 -1，和局接近敗局但仍略高於敗局本體
        self.assertEqual(rs.outcome_reward(1, 0), -1.0)
        self.assertGreater(rs.DRAW_REWARD, rs.LOSS_REWARD)
        self.assertIn("和-0.8", rs.REWARD_MECHANISM_HINT)

    def test_value_target_draw_near_loss(self):
        # 無 shaping、回合 60（線KI255 上限）：-0.8 - 0.05 = -0.85
        self.assertAlmostEqual(rs.value_target(-1, 0, 0.0, 60), -0.85)
        self.assertAlmostEqual(rs.value_target(-1, 1, 0.0, 60), -0.85)
        # 和局最好仍高於敗局最好、和局最差低於敗局最好
        self.assertGreater(rs.value_target(-1, 0, 0.15, 1),
                           rs.value_target(1, 0, 0.15, 40))
        self.assertLess(rs.value_target(-1, 0, -0.15, 40),
                        rs.value_target(1, 0, 0.15, 40))

    def test_stats_classify_draw_not_loss(self):
        stats = rs.empty_reward_stats()
        rs.update_reward_stats(stats, {
            "reward": rs.episode_rewards(-1, [10, 10], [0, 0], 40),
            "main_is_first": True, "turn": 40})
        self.assertEqual(stats["main"]["draws"], 1)
        self.assertEqual(stats["main"]["losses"], 0)

    def test_all_training_paths_share_reward_system(self):
        # 沙盒 / 一般 / 針對性三路皆呼叫同一 value_target，
        # MCTS 終局值走 outcome_reward，無硬編碼 -0.3 殘留
        self.assertIn("value_target(env.winner", _src("shared_model.py"))
        self.assertIn("value_target(env.winner", _src("module_4_brain.py"))
        self.assertIn("value_target(env.winner",
                      _src("parallel_training.py"))
        self.assertIn("outcome_reward(sim.winner",
                      _src("module_4_brain.py"))
        for name in ("reward_system.py", "shared_model.py",
                     "module_4_brain.py", "parallel_training.py"):
            self.assertNotIn("-0.3", _src(name), name)


if __name__ == "__main__":
    unittest.main()
