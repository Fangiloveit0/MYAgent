# -*- coding: utf-8 -*-
"""線C16：compile 治療句式二輪。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from compile_effects_llm import _extract_actions  # noqa

def _heals(seg):
    acts,needs=_extract_actions(seg)
    return [(a.get("target"),a["value"],a.get("value_source"),
             a.get("target_count")) for a in acts
            if a["action_type"]=="heal"],needs

class TestC16(unittest.TestCase):
    def test_full_heal_variants(self):
        self.assertEqual(_heals("回復1個自己的從者至上限")[0],
                         [("chosen_my_follower",99,None,None)])
        self.assertEqual(_heals("回復自己的全體從者至上限")[0],
                         [("all_my_followers",99,None,None)])
        self.assertEqual(_heals("此從者回復至上限")[0],
                         [("self",99,None,None)])
        self.assertEqual(_heals("回復敵方主戰者至上限")[0],
                         [("opp_leader",1,"opp_hp_missing",None)])
        self.assertEqual(len(_heals("回復雙方主戰者至上限")[0]),2)
    def test_compound_and_multi(self):
        self.assertEqual(len(_heals(
            "回復所有自己的從者與自己的主戰者2點生命")[0]),2)
        self.assertEqual(_heals("回復2個自己的從者各2點生命")[0],
                         [("chosen_my_follower",2,None,2)])
        self.assertEqual(_heals("指定1個自己的從者，回復其3點生命")[0],
                         [("chosen_my_follower",3,None,None)])
        self.assertEqual(_heals("回復我方全體從者2點生命")[0],
                         [("all_my_followers",2,None,None)])
    def test_variable_not_block_constant(self):
        got,_=_heals("回復自己的主戰者等同於自己場上從者數量的生命，"
                     "回復自己的全體從者1點生命")
        self.assertEqual(len(got),2)
        got,_=_heals("回復自己的主戰者2點生命，回復自己的主戰者3點生命")
        self.assertEqual([g[1] for g in got],[2,3])
    def test_ambiguous_not_guessed(self):
        got,needs=_heals("自己的從者回復2點生命")
        self.assertEqual(got,[]);self.assertTrue(needs)
        got,needs=_heals("回復自己的主戰者X點生命")
        self.assertEqual(got,[]);self.assertTrue(needs)

if __name__=="__main__":
    unittest.main()
