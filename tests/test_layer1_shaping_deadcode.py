"""第一層 Batch B：shaping 死代碼移除回歸測試。

python tests/test_layer1_shaping_deadcode.py
驗證：訓練 target 維持 outcome-only、診斷
reward_breakdown/episode_rewards 不變、死函式已刪、
三路 traj 不再存 shaping/phi 死欄位。
"""
import ast
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
import reward_system as rs  # noqa: E402


def _src(name):
    with open(os.path.join(ROOT, "sv_ai_v2", name),
              encoding="utf-8") as f:
        return f.read()


class BatchBTest(unittest.TestCase):
    def test_training_target_outcome_only(self):
        self.assertEqual(rs.TRAINING_TARGET_MODE, "outcome_only")
        self.assertEqual(rs.training_value_target(0, 0), 1.0)
        self.assertEqual(rs.training_value_target(0, 1), -1.0)
        self.assertEqual(rs.training_value_target(1, 1), 1.0)
        self.assertEqual(rs.training_value_target(-1, 0), -1.0)
        self.assertEqual(rs.training_value_target(-1, 1), -1.0)
        self.assertEqual(rs.training_value_target(None, 0), -1.0)

    def test_dead_functions_removed(self):
        self.assertFalse(hasattr(rs, "value_target"))
        self.assertFalse(hasattr(rs, "potential_shaping"))
        brain = _src("module_4_brain.py")
        self.assertNotIn("def shaped_return", brain)

    def test_diagnostic_breakdown_kept(self):
        both = rs.episode_rewards(0, (15, 0), (8, 0), 9)
        self.assertAlmostEqual(
            both["0"]["raw"] + both["1"]["raw"], 0.0)
        one = rs.reward_breakdown(0, 0, (15, 0), (8, 0), 9)
        for key in ("outcome", "hp_shaping", "board_shaping",
                    "efficiency", "shaping", "raw", "target"):
            self.assertIn(key, one)
        stats = rs.empty_reward_stats()
        rs.update_reward_stats(stats, {
            "main_is_first": True, "turn": 10,
            "reward": both})
        self.assertEqual(
            rs.reward_stats_summary(stats)["games"], 1)

    def test_no_per_step_dead_calc_in_brain_parallel(self):
        for name in ("module_4_brain.py", "parallel_training.py"):
            src = _src(name)
            self.assertNotIn("strategic_potential", src, name)
            self.assertNotIn("strategic_bonus", src, name)
            self.assertNotIn("fusion_adjust_for_action", src, name)
            self.assertNotIn("aggression_snapshot", src, name)
            # traj 只存 (state, pi, player)
            self.assertIn(
                "traj.append((_state_tuple, pi, _actor))", src, name)
            self.assertIn("state_tuple, pi, player = _entry",
                          src, name)

    def test_shared_traj_four_tuple(self):
        src = _src("shared_model.py")
        self.assertNotIn("_state_shaping", src)
        self.assertNotIn("PASS_PENALTY", src)
        self.assertIn(
            "state_tuple, pi, actor, int(action)", src)
        self.assertIn("state_tuple, pi, player, _act = _t", src)
        # 非法動作改記結束回合仍在
        self.assertIn("_last[:3] + (", src)
        # 診斷 metrics 保留（opp_lethal/opp_bonus）
        self.assertIn("opp_lethal_prob_avg", src)
        self.assertIn("opp_model_bonus_avg", src)

    def test_sources_parse(self):
        for name in ("reward_system.py", "shared_model.py",
                     "parallel_training.py", "module_4_brain.py"):
            ast.parse(_src(name), filename=name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
