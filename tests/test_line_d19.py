# -*- coding: utf-8 -*-
"""線D19 compile傷害句式二輪。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from compile_effects_llm import _extract_actions  # noqa

def dmg(text):
    acts, _ = _extract_actions(text)
    return [(a["action_type"], a.get("value"), a.get("target"),
             a.get("target_count")) for a in acts]

class TestD19(unittest.TestCase):
    def test_my_all_not_both(self):
        self.assertEqual(dmg("給予我方全體從者2點傷害"),
                         [("dmg_follower",2,"all_my_followers",None)])
        self.assertEqual(dmg("給予全體從者2點傷害"),
                         [("dmg_follower",2,"all_followers",None)])
    def test_my_other(self):
        for t in ("給予自己的其他全體從者2點傷害",
                  "給予自己的其他從者2點傷害",
                  "給予其他自己的從者2點傷害"):
            self.assertEqual(dmg(t),[("dmg_follower",2,
                                      "all_other_my_followers",None)])
        self.assertEqual(dmg("給予其他全體從者2點傷害"),
                         [("dmg_follower",2,"all_other_followers",None)])
    def test_chosen_word_order(self):
        self.assertEqual(dmg("給予自己的1個從者3點傷害"),
                         [("dmg_follower",3,"chosen_my_follower",None)])
        self.assertEqual(dmg("給予敵方的1個從者2點傷害"),
                         [("dmg_follower",2,"chosen_opp_follower",None)])
        self.assertEqual(dmg("給予1個我方從者2點傷害"),
                         [("dmg_follower",2,"chosen_my_follower",None)])
    def test_multi_chosen_my_any(self):
        self.assertEqual(dmg("給予2個自己的從者各2點傷害"),
                         [("dmg_follower",2,"chosen_my_follower",2)])
        self.assertEqual(dmg("給予2個從者各2點傷害"),
                         [("dmg_follower",2,"chosen_any_follower",2)])
    def test_distribute_to_leader(self):
        self.assertEqual(
            dmg("分配5點傷害給敵方全體從者與敵方主戰者"),
            [("distribute_damage",5,
              "all_opp_followers_and_leader",None)])
    def test_self_variants(self):
        for t in ("給予這張卡2點傷害","對此從者造成2點傷害",
                  "使此從者受到2點傷害","給予自身2點傷害"):
            self.assertEqual(dmg(t),
                             [("dmg_follower",2,"self",None)])
        self.assertEqual(
            sorted(dmg("給予自身與敵方全體從者2點傷害")),
            sorted([("dmg_all_opp",2,"all_opp_followers",None),
                    ("dmg_follower",2,"self",None)]))

if __name__=="__main__":
    unittest.main()
