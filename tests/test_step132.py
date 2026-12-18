"""Step132：和局/拖時間懲罰。python tests/test_step132.py"""
import os, sys, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
import reward_system as rs
import ladder_cr as lc
SIM = open(os.path.join(ROOT, "sv_ai_v2", "module_2_simulator.py"),
           encoding="utf-8").read()

class T(unittest.TestCase):
    def test_turn_limit_and_adjudication(self):
        self.assertIn("TURN_LIMIT = 60", SIM)  # 線KI255
        self.assertIn("超限依血量裁定", SIM)
        self.assertIn("self.hp[0] > self.hp[1]", SIM)

    def test_draw_penalty_both(self):
        self.assertEqual(rs.outcome_reward(-1, 0), -1.0)
        self.assertEqual(rs.outcome_reward(-1, 1), -1.0)
        # Step326 訓練 target outcome-only：和局等同敗局 -1
        self.assertEqual(rs.training_value_target(-1, 0), -1.0)
        self.assertEqual(rs.training_value_target(1, 0), -1.0)
        self.assertLess(rs.training_value_target(-1, 0),
                        rs.training_value_target(0, 0))
        # 統計仍計和局不計敗
        stats = rs.empty_reward_stats()
        rs.update_reward_stats(stats, {
            "reward": rs.episode_rewards(-1, [10, 10], [0, 0], 40),
            "main_is_first": True, "turn": 40})
        self.assertEqual(stats["main"]["draws"], 1)
        self.assertEqual(stats["main"]["losses"], 0)

    def test_efficiency_stronger_earlier(self):
        early = rs.turn_efficiency(0, 0, 5)
        late = rs.turn_efficiency(0, 0, 15)
        self.assertGreater(early, late)
        self.assertGreater(late, 0)
        self.assertAlmostEqual(rs.turn_efficiency(0, 0, 0), 0.10)
        # 快敗多扣、拖敗少扣（不鼓勵早投，勝負差仍主導）
        self.assertLess(rs.turn_efficiency(1, 0, 5),
                        rs.turn_efficiency(1, 0, 15))
        # 和局拖越久扣越多
        self.assertLess(rs.turn_efficiency(-1, 0, 40),
                        rs.turn_efficiency(-1, 0, 10))

    def test_cr_draw_both_deduct(self):
        a, b, da = lc.update_cr(1500, 1500, 0.5)
        self.assertLess(a, 1500); self.assertLess(b, 1500)
        self.assertAlmostEqual(1500 - a, 5.0, delta=1.5)
        # 勝負仍正常
        a2, b2, _ = lc.update_cr(1500, 1500, 1.0)
        self.assertGreater(a2, 1500); self.assertLess(b2, 1500)

if __name__ == "__main__":
    unittest.main(verbosity=2)
