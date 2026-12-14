# -*- coding: utf-8 -*-
"""線F18 評估二輪。"""
import os, random, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
import numpy as np  # noqa
import train_eval as te  # noqa

class _Env:
    def __init__(self, legal): self._legal=legal
    def get_legal_mask(self):
        m=[0]*246
        for a in self._legal: m[a]=1
        return m
    def encode_structured_state(self, db): return None

def _ev(states): return ([np.zeros(246)], [0.0])

class TestF18(unittest.TestCase):
    def test_greedy_no_legal_end_turn(self):
        self.assertEqual(
            te.make_greedy_policy(_ev, None)(_Env([]), 0), 158)
    def test_sampled_nan_temperature_greedy(self):
        pol=te.make_sampled_policy(_ev, None,
            temperature=float("nan"), rng=random.Random(1))
        self.assertIn(pol(_Env([0,158]), 0), (0,158))
    def test_oc_nonfinite_defaults(self):
        r=te.regression_test_operating_characteristics(
            float("nan"), 30, float("nan"), 120, float("inf"))
        self.assertEqual(r["true_winrate"], 0.5)
        self.assertAlmostEqual(r["expected_games"], 56.3, places=1)
    def test_format_none_winrate(self):
        s=te.format_eval_summary(
            {"games":10,"wins":5,"losses":5,"draws":0,
             "winrate":None}, None, False)
        self.assertIn("未評估", s)
    def test_evaluate_bad_games(self):
        r=te.evaluate_policies([[]], lambda e,p:158,
                               lambda e,p:158, games=float("nan"))
        self.assertEqual(r["games"], 0)
        self.assertIsNone(r["winrate"])

if __name__=="__main__":
    unittest.main()
