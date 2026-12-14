# -*- coding: utf-8 -*-
"""線G18 compile爆能句式。"""
import os,sys,types,unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n,types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa

def sig(r):
    return [(b["trigger"],b["condition_type"],
             b["condition_threshold"],
             [(a["action_type"],a["value"]) for a in b["actions"]])
            for b in r["branches"]]

class TestG18(unittest.TestCase):
    def test_enhance_watcher(self):
        for t in ("自己以爆能強化使用卡片時，抽1張卡片",
                  "當自己以爆能強化打出卡片時，抽1張卡片"):
            r=C(t)
            self.assertEqual(sig(r),[("enhance_played","none",0,
                                      [("draw",1)])],t)
            self.assertFalse(r["needs_llm"],t)
        r=C("敵方以爆能強化使用卡片時，抽1張卡片")
        self.assertEqual(sig(r)[0][0],"unsupported")
    def test_no_colon_segment_not_pollute_base(self):
        for t in ("入場曲 抽1張卡片。爆能強化_5抽2張卡片",
                  "入場曲 抽1張卡片，爆能強化_5時抽2張卡片",
                  "入場曲 抽1張卡片，爆能強化_5：抽2張卡片"):
            self.assertEqual(sig(C(t)),
                [("fanfare","none",0,[("draw",1)]),
                 ("fanfare","enhance",5,[("draw",2)])],t)
    def test_enhance_when_clause(self):
        r=C("爆能強化_5時，抽1張卡片")
        self.assertEqual(sig(r),[("fanfare","enhance",5,
                                  [("draw",1)])])
        self.assertFalse(r["needs_llm"])
    def test_standard_unchanged(self):
        self.assertEqual(sig(C("【爆能強化_5】抽1張卡片")),
                         [("fanfare","enhance",5,[("draw",1)])])
        self.assertEqual(sig(C(
            "爆能強化_5：抽1張卡片。爆能強化_7：抽2張卡片")),
            [("fanfare","enhance",5,[("draw",1)]),
             ("fanfare","enhance",7,[("draw",2)])])
        # 無數字仍安全抑制不臆測
        r=C("爆能強化：抽1張卡片")
        self.assertEqual(sig(r)[0][1],"unsupported")
        self.assertTrue(r["needs_llm"])

if __name__=="__main__":
    unittest.main()
