# -*- coding: utf-8 -*-
"""線A15 compile召喚句式：將…召喚到/召喚到敵方場上。"""
import os,sys,types,unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n,types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa

def acts(t):
    return [a for b in C(t)["branches"] for a in b["actions"]
            if a["action_type"]=="summon_follower"]

class TestA15(unittest.TestCase):
    def test_jiang_summon_to_field(self):
        a=acts("入場曲 將1個2/2的妖精召喚到戰場上。")
        self.assertEqual(len(a),1)
        self.assertEqual((a[0]["value"],a[0]["token_name"]),(2,"妖精"))
    def test_jiang_summon_to_opp(self):
        a=acts("入場曲 將2個1/3並具有【守護】的騎士召喚到敵方場上。")
        self.assertEqual(a[0].get("side"),"opp")
        self.assertEqual(a[0]["keyword"],"ward")
        self.assertEqual(a[0]["hp_value"],3)
    def test_summon_suffix_opp(self):
        a=acts("入場曲 召喚1個5/5的巨像到敵方場上。")
        self.assertEqual(a[0]["token_name"],"巨像")
        self.assertEqual(a[0].get("side"),"opp")

if __name__=="__main__":
    unittest.main()
