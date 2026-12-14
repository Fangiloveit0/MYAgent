# -*- coding: utf-8 -*-
"""線A19 compile進化句式。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic")
class _BM:
    def __init__(self,**k):
        for kk,v in k.items(): setattr(self,kk,v)
_p.BaseModel=_BM; _p.Field=lambda default=None,**k: default
sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa

def acts(t):
    r=C(t)
    return r,[(a["action_type"],a.get("target"))
              for b in r["branches"] for a in b["actions"]]

class TestA19(unittest.TestCase):
    def test_random_evolve(self):
        _,a=acts("入場曲 使隨機1個自己的從者進化。")
        self.assertIn(("evolve_follower","random_my_follower"),a)
        _,a=acts("入場曲 使隨機1個敵方從者超進化。")
        self.assertIn(("super_evolve_follower","random_opp_follower"),a)
    def test_all_evolve(self):
        _,a=acts("入場曲 使全體從者進化。")
        self.assertIn(("evolve_follower","all_followers"),a)
        _,a=acts("入場曲 使敵方全體從者進化。")
        self.assertIn(("evolve_follower","all_opp_followers"),a)
    def test_cannot_evolve_not_needs_llm(self):
        r=C("不能進化。")
        self.assertTrue(r["cannot_evolve"])
        self.assertFalse(r["needs_llm"])

if __name__=="__main__":
    unittest.main()
