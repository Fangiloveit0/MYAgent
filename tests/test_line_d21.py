# -*- coding: utf-8 -*-
"""線D21 compile死靈術句式。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa

def _b(t):
    r=C(t); assert not r["needs_llm"], (t,r); return r["branches"]

class TestD21(unittest.TestCase):
    def test_gain_graveyard(self):
        for t,val,side in [("入場曲：墓地+2。",2,None),
                           ("回合結束時，墓地+2。",2,None),
                           ("入場曲：敵方墓地+2。",2,"opp"),
                           ("入場曲：使敵方墓地增加3張。",3,"opp"),
                           ("入場曲：獲得2個影子。",2,None),
                           ("入場曲：影子+1。",1,None)]:
            a=_b(t)[0]["actions"]
            self.assertEqual([(x["action_type"],x["value"],
                               x.get("side")) for x in a],
                             [("gain_graveyard",val,side)],t)
        a=_b("入場曲：使墓地增加2張，抽1張卡片。")[0]["actions"]
        self.assertEqual({x["action_type"] for x in a},
                         {"gain_graveyard","draw"})
    def test_necromancy_variants(self):
        for t in ("入場曲：消耗4張墓地卡片，抽1張卡片。",
                  "入場曲：消耗4個影子，抽1張卡片。",
                  "入場曲：死靈術4：抽1張卡片。"):
            b=_b(t)[0]
            self.assertEqual((b["condition_type"],
                              b["condition_threshold"]),
                             ("necromancy",4),t)
    def test_shadow_threshold_and_no_follower(self):
        b=_b("入場曲：影子數量為4以上時，抽1張卡片。")[0]
        self.assertEqual((b["condition_type"],b["condition_metric"],
                          b["condition_threshold"]),
                         ("threshold","my_graveyard",4))
        b=_b("入場曲：墓地沒有從者時，抽1張卡片。")[0]
        self.assertEqual((b["condition_metric"],b["condition_op"]),
                         ("my_graveyard","=="))

if __name__=="__main__":
    unittest.main()
