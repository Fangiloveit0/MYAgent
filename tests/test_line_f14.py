# -*- coding: utf-8 -*-
"""線F14 獎勵shaping有限值防護。"""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
import reward_system as r  # noqa
NAN=float("nan"); INF=float("inf")

class TestF14(unittest.TestCase):
    def test_pass_penalty_inf_not_flip_win(self):
        self.assertGreater(r.value_target(0,0,0,10,INF),0.9)
        self.assertGreater(r.value_target(0,0,0,10,"x"),0.9)
    def test_scale_nan_neg(self):
        self.assertEqual(r.hp_shaping([20,0],0,NAN),0.15)
        self.assertEqual(r.hp_shaping([20,0],0,-1),0.0)
        self.assertEqual(r.board_shaping([20,0],0,INF),0.10)
    def test_potential_finite(self):
        self.assertTrue(abs(r.potential_shaping(NAN,INF))<=0.25)
    def test_turn_negative_and_stats_nan(self):
        self.assertLessEqual(r.turn_efficiency(0,0,-5),0.10)
        s=r.empty_reward_stats()
        r.update_reward_stats(s,{"reward":r.episode_rewards(0,[20,0],[0,0],10),"turn":NAN})
        self.assertIsNone(r.reward_stats_summary(s)["avg_turn"])
    def test_ordering_preserved(self):
        self.assertGreater(r.value_target(0,0,-0.25,20,0.02),
                           r.value_target(None,0,0.25,0))
        # KJ255 和局 -1 等同敗局：最好不高于敗局最好
        self.assertLessEqual(r.value_target(None,0,0.25,0),
                             r.value_target(1,0,0.25,20))

if __name__=="__main__":
    unittest.main()
