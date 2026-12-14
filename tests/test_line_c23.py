# -*- coding: utf-8 -*-
"""線C23 compile傷害句式三輪。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from compile_effects_llm import _extract_actions  # noqa

def dmg(text):
    acts, _ = _extract_actions(text)
    return sorted((a["action_type"], a.get("value"), a.get("target"),
                   a.get("target_count"), a.get("value_source"),
                   a.get("filter_keyword")) for a in acts)

class TestC23(unittest.TestCase):
    def test_all_word_order(self):
        for t, tgt in (("給予我方從者全體2點傷害","all_my_followers"),
                       ("給予自己的從者全體2點傷害","all_my_followers"),
                       ("給予全部自己的從者2點傷害","all_my_followers"),
                       ("給予全部從者2點傷害","all_followers")):
            self.assertEqual(dmg(t),[("dmg_follower",2,tgt,None,None,None)],t)
        self.assertEqual(dmg("給予全部敵方從者2點傷害"),
                         [("dmg_all_opp",2,"all_opp_followers",None,None,None)])
    def test_parallel_all(self):
        self.assertEqual(
            dmg("給予敵方全體從者2點傷害，給予自己的全體從者3點傷害"),
            [("dmg_all_opp",2,"all_opp_followers",None,None,None),
             ("dmg_follower",3,"all_my_followers",None,None,None)])
        self.assertEqual(dmg("給予自己的其他全體從者2點傷害"),
                         [("dmg_follower",2,"all_other_my_followers",None,None,None)])
        self.assertEqual(dmg("給予其他全體從者2點傷害"),
                         [("dmg_follower",2,"all_other_followers",None,None,None)])
    def test_multi_chosen_variants(self):
        for t, tgt in (("給予2個我方從者各2點傷害","chosen_my_follower"),
                       ("給予自己的2個從者各2點傷害","chosen_my_follower"),
                       ("給予敵方的2個從者各2點傷害","chosen_opp_follower")):
            self.assertEqual(dmg(t),[("dmg_follower",2,tgt,2,None,None)],t)
        self.assertEqual(
            dmg("給予2個自己的從者各2點傷害，給予2個敵方從者各3點傷害"),
            [("dmg_follower",2,"chosen_my_follower",2,None,None),
             ("dmg_follower",3,"chosen_opp_follower",2,None,None)])
    def test_random_multi_not_chosen(self):
        for t, tgt in (("隨機給予2個敵方從者各2點傷害","random_opp_follower"),
                       ("隨機給予2個自己的從者各2點傷害","random_my_follower"),
                       ("隨機給予2個從者各2點傷害","random_follower")):
            self.assertEqual(dmg(t),[("dmg_follower",2,tgt,2,None,None)],t)
    def test_keyword_filter_chosen(self):
        self.assertEqual(dmg("給予1個具有【守護】的敵方從者2點傷害"),
                         [("dmg_follower",2,"chosen_opp_follower",None,None,"ward")])
        self.assertEqual(dmg("給予1個敵方守護從者2點傷害"),
                         [("dmg_follower",2,"chosen_opp_follower",None,None,"ward")])
        self.assertEqual(dmg("給予1個具有【疾馳】的自己的從者2點傷害"),
                         [("dmg_follower",2,"chosen_my_follower",None,None,"storm")])
    def test_both_leaders_word_order(self):
        for t in ("給予自己與敵方主戰者2點傷害","給予敵方與自己主戰者2點傷害"):
            self.assertEqual(dmg(t),[("dmg_face",2,"both_leaders",None,None,None)],t)
    def test_variable_damage_targets(self):
        cases = (
            ("給予自己的全體從者等同於自己手牌數量的傷害",
             ("dmg_follower",1,"all_my_followers",None,"my_hand_count",None)),
            ("給予自己的主戰者等同於自己手牌數量的傷害",
             ("dmg_face",1,"my_leader",None,"my_hand_count",None)),
            ("給予1個自己的從者等同於自己手牌數量的傷害",
             ("dmg_follower",1,"chosen_my_follower",None,"my_hand_count",None)),
            ("給予全體從者等同於自己手牌數量的傷害",
             ("dmg_follower",1,"all_followers",None,"my_hand_count",None)),
            ("給予雙方主戰者等同於自己手牌數量的傷害",
             ("dmg_face",1,"both_leaders",None,"my_hand_count",None)),
            ("給予自己的全體從者X點傷害。X為自己手牌數量",
             ("dmg_follower",1,"all_my_followers",None,"my_hand_count",None)),
            ("給予自己的主戰者X點傷害。X為自己手牌數量",
             ("dmg_face",1,"my_leader",None,"my_hand_count",None)),
            ("給予全體從者X點傷害。X為自己手牌數量",
             ("dmg_follower",1,"all_followers",None,"my_hand_count",None)))
        for t, exp in cases:
            self.assertEqual(dmg(t),[exp],t)

if __name__=="__main__":
    unittest.main()
