import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np
import shared_model as sm

def mask(*acts):
    m=np.zeros(246); m[158]=1
    for a in acts: m[a]=1
    return m
class Env:
    turn=2; cur_pp=[2,2]; max_pp=[2,2]
    def __init__(self, hand): self.hands=[[],hand]
    def _effective_cost(self,c): return c["cost"]
class T(unittest.TestCase):
    def test_enables(self):
        e=Env([{"type":"follower","cost":3}])
        self.assertTrue(sm.extra_pp_enables_play(e,1,mask(157)))
        self.assertTrue(sm.idle_pass_state(e,1,mask(157)))
        self.assertTrue(sm.teacher_query_state(e,1,mask(157)))
        # end masked by idle guard
        logits=np.zeros(246); logits[158]=10
        self.assertEqual(sm.choose_model_action(logits,mask(157),idle_pass=True),157)
    def test_not_forced(self):
        # +PP available but no card exactly cur+1: timing preserved
        e=Env([{"type":"follower","cost":5},{"type":"spell","cost":3}])
        self.assertFalse(sm.extra_pp_enables_play(e,1,mask(157)))
        self.assertFalse(sm.idle_pass_state(e,1,mask(157)))
    def test_first_and_used(self):
        e=Env([{"type":"follower","cost":3}])
        self.assertFalse(sm.extra_pp_enables_play(e,0,mask(157)))
        self.assertFalse(sm.extra_pp_enables_play(e,1,mask()))
if __name__=="__main__": unittest.main()
