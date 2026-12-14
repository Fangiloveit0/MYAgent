# -*- coding: utf-8 -*-
"""線C18 compile 土之印句式。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
import compile_effects_llm as C  # noqa
from module_2_simulator import SVHeadlessEnv  # noqa

def _b(t):
    r=C.compile_with_local_heuristic(t)
    return r, r["branches"][0]

class TestC18(unittest.TestCase):
    def test_side_both_negative_repeat(self):
        _,b=_b("入場曲：敵方獲得1個土之印。")
        self.assertEqual(b["actions"][0].get("side"),"opp")
        _,b=_b("入場曲：雙方各獲得1個土之印。")
        self.assertEqual([a.get("side") for a in b["actions"]],
                         [None,"opp"])
        _,b=_b("入場曲：土之印-1。")
        self.assertEqual(b["actions"][0]["value"],-1)
        _,b=_b("入場曲：使敵方失去2個土之印。")
        self.assertEqual((b["actions"][0]["value"],
                          b["actions"][0].get("side")),(-2,"opp"))
        _,b=_b("入場曲：土之印+1，土之印+1。")
        self.assertEqual(len(b["actions"]),2)
        _,b=_b("入場曲：將1個土之印加入敵方戰場上。")
        self.assertEqual(b["actions"][0].get("side"),"opp")

    def test_conditions(self):
        cases=[
            ("入場曲：若土之印為3個以下，抽1張卡片。",
             (3,"earth_sigils","<=")),
            ("入場曲：若沒有土之印，抽1張卡片。",
             (0,"earth_sigils","==")),
            ("入場曲：若敵方場上有土之印，抽1張卡片。",
             (1,"opp_earth_sigils",">=")),
            ("入場曲：若自己的土之印數量為2個以上，抽1張卡片。",
             (2,"earth_sigils",">=")),
        ]
        for t,exp in cases:
            r,b=_b(t)
            self.assertFalse(r["needs_llm"],t)
            self.assertEqual((b["condition_threshold"],
                              b["condition_metric"],
                              b["condition_op"]),exp,t)

    def test_hand_earth_rite_trigger(self):
        r,b=_b("手牌中：自己發動土之秘術時，此卡費用-1。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(b["trigger"],"hand_earth_rite")

    def test_opp_metric_sim(self):
        env=SVHeadlessEnv([],[],seed=18)
        env.earth_sigils=[2,5]
        self.assertEqual(env._metric("opp_earth_sigils",0),5)
        self.assertTrue(env._metric_known("opp_earth_sigils"))

if __name__=="__main__":
    unittest.main()
