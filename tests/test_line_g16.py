# -*- coding: utf-8 -*-
"""線G16 compile關鍵字句式。"""
import os,sys,types,unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n,types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa

def acts(r):
    return [(a["action_type"],a.get("keyword"),a.get("target"))
            for b in r["branches"] for a in b["actions"]]

class TestG16(unittest.TestCase):
    def test_double_triple(self):
        self.assertEqual(C("【雙重攻擊】")["keywords"],["double_attack"])
        self.assertFalse(C("【雙重攻擊】")["needs_llm"])
        self.assertEqual(acts(C("入場曲 獲得【雙重攻擊】")),
                         [("gain_keyword","double_attack","self")])
        self.assertEqual(acts(C("入場曲 給予1個從者【三重攻擊】")),
                         [("gain_keyword","triple_attack",
                           "chosen_any_follower")])
    def test_light_rune_not_untargetable(self):
        r=C("【光紋】")
        self.assertTrue(r["light_rune"]);self.assertFalse(r["untargetable"])
        self.assertEqual(acts(C("入場曲 給予1個自己的從者【光紋】")),
                         [("gain_keyword","light_rune",
                           "chosen_my_follower")])
    def test_other_all_excludes_self(self):
        for t in ("入場曲 其他全體從者獲得【疾馳】",
                  "入場曲 所有其他從者獲得【疾馳】"):
            self.assertEqual(acts(C(t)),[("gain_keyword","storm",
                                          "all_other_followers")],t)
        # 給予其他從者不得誤觸給予其(attacker)
        r=C("入場曲 給予其他從者【疾馳】")
        self.assertNotIn(("gain_keyword","storm","attacker"),acts(r))
        self.assertTrue(r["needs_llm"])
        self.assertEqual(acts(C("入場曲 給予其【疾馳】")),
                         [("gain_keyword","storm","attacker")])
    def test_hand_keyword(self):
        self.assertEqual(acts(C("入場曲 手牌中的所有從者獲得【疾馳】")),
                         [("gain_keyword_hand","storm",None)])
        r=C("入場曲 給予手牌中的1個從者【疾馳】")
        self.assertEqual(acts(r),[]);self.assertTrue(r["needs_llm"])
    def test_remove_my(self):
        self.assertEqual(acts(C("入場曲 1個自己的從者失去【守護】")),
                         [("remove_keyword","ward","chosen_my_follower")])

if __name__=="__main__":
    unittest.main()
