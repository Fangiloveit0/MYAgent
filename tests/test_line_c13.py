# -*- coding: utf-8 -*-
"""線C13 compile 傷害句式：分配/自傷/self_atk/費用過濾。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from compile_effects_llm import _extract_actions  # noqa

def dmg(text):
    acts, needs = _extract_actions(text)
    return [(a["action_type"], a.get("value"), a.get("target"),
             a.get("value_source")) for a in acts
            if "dmg" in a["action_type"]
            or a["action_type"] == "distribute_damage"], needs

class TestC13(unittest.TestCase):
    def test_distribute_not_all_each(self):
        self.assertEqual(
            dmg("對敵方全體從者分配5點傷害")[0],
            [("distribute_damage",5,"all_opp_followers",None)])
        self.assertEqual(
            dmg("對敵全部從者分配總計3點傷害")[0],
            [("distribute_damage",3,"all_opp_followers",None)])
        self.assertEqual(
            dmg("對敵方全部從者與敵方主戰者分配總計4點傷害")[0],
            [("distribute_damage",4,
              "all_opp_followers_and_leader",None)])
    def test_distribute_self_atk_once(self):
        self.assertEqual(
            dmg("對敵方全體從者分配等同於自身攻擊力的傷害")[0],
            [("distribute_damage",1,"all_opp_followers","self_atk")])
    def test_self_damage(self):
        self.assertEqual(dmg("給予自身2點傷害")[0],
                         [("dmg_follower",2,"self",None)])
    def test_equal_self_atk(self):
        self.assertEqual(
            dmg("給予敵方主戰者等同於此從者攻擊力的傷害")[0],
            [("dmg_face",1,"opp_leader","self_atk")])
    def test_cost_filter_chosen(self):
        acts,_=_extract_actions("給予費用3以下的敵方從者4點傷害")
        self.assertEqual(acts[0]["target"],"chosen_opp_follower")
        self.assertEqual(acts[0].get("filter_cost_max"),3)
    def test_plain_all_unchanged(self):
        self.assertEqual(dmg("給予敵方全體從者2點傷害")[0],
                         [("dmg_all_opp",2,"all_opp_followers",None)])

if __name__=="__main__":
    unittest.main()
