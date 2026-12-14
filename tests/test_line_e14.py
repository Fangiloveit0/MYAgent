# -*- coding: utf-8 -*-
import os,sys,unittest
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
import curriculum as cu
from shared_model import explore_rate
class TestE14(unittest.TestCase):
    def test_bad_steps_p1(self):
        for v in (float("nan"),float("inf"),-5,"x",None):
            self.assertEqual(cu.sandbox_curriculum_phase(v)["phase"],"P1")
            self.assertEqual(explore_rate(v),0.15)
    def test_phases(self):
        self.assertEqual(cu.sandbox_curriculum_phase(2000)["explore"],0.15)
        self.assertEqual(cu.sandbox_curriculum_phase(2001)["phase"],"P2")
        self.assertEqual(cu.sandbox_curriculum_phase(10000)["phase"],"P3")
if __name__=="__main__": unittest.main()
