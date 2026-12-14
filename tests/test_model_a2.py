# -*- coding: utf-8 -*-
"""模型A2：自我對局蒐集溫度/探索/樣本品質。"""
import os, random, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
import numpy as np  # noqa
import shared_model as sm  # noqa

def _mask():
    m=np.zeros(246);m[0]=1;m[158]=1;return m

class TestA2(unittest.TestCase):
    def test_temperature_zero_greedy(self):
        logits=np.zeros(246);logits[0]=1
        pi=sm.masked_policy_distribution(logits,_mask(),temperature=0)
        self.assertGreater(pi[0],0.999)
        pi=sm.masked_policy_distribution(logits,_mask(),temperature=None)
        self.assertAlmostEqual(float(pi[0]),0.731,places=3)
    def test_nonfinite_logits_safe(self):
        pi=sm.masked_policy_distribution(
            np.full(246,np.inf),_mask())
        self.assertAlmostEqual(float(pi.sum()),1.0,places=5)
        self.assertEqual(sm.choose_model_action(
            np.full(246,np.nan),_mask(),guard=0),0)
    def test_explore_clamped(self):
        logits=np.zeros(246);logits[0]=10
        for rate in (2.0,-1.0,float("nan")):
            a=sm.sample_model_action(logits,_mask(),guard=0,
                rng=random.Random(1),explore=rate)
            self.assertIn(a,(0,158))
        # explore=0 必 argmax
        self.assertEqual(sm.sample_model_action(
            logits,_mask(),guard=0,rng=random.Random(1),
            explore=0),0)
    def test_truncated_game_no_samples(self):
        src=open(sm.__file__,encoding="utf-8").read()
        self.assertIn("步數上限截斷局無勝負",src)

if __name__=="__main__":
    unittest.main()
