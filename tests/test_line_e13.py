# -*- coding: utf-8 -*-
"""線E13：奧義/解放/連携計數稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa

class TestE13(unittest.TestCase):
    def test_skybound_none_higher_threshold_no_crash(self):
        env=SVHeadlessEnv([],[],seed=13); env.turn=15
        card={"name":"x","effects_v2":{"branches":[
            {"trigger":"fanfare","condition_type":"skybound",
             "condition_threshold":10,"actions":[]},
            {"trigger":"fanfare","condition_type":"skybound",
             "condition_threshold":None,"actions":[]}]}}
        self.assertTrue(env._condition_met(
            card["effects_v2"]["branches"][0],0,card))

    def test_skybound_card_none_no_crash(self):
        env=SVHeadlessEnv([],[],seed=13); env.turn=15
        self.assertFalse(env._condition_met(
            {"condition_type":"skybound",
             "condition_threshold":10},0,None))

    def test_liberation_suppresses_skybound(self):
        env=SVHeadlessEnv([],[],seed=13); env.turn=15
        card={"name":"x","effects_v2":{"branches":[
            {"trigger":"fanfare","condition_type":"skybound",
             "condition_threshold":10,"actions":[]},
            {"trigger":"fanfare","condition_type":"skybound",
             "condition_threshold":15,"actions":[]}]}}
        self.assertFalse(env._condition_met(
            card["effects_v2"]["branches"][0],0,card))
        self.assertTrue(env._condition_met(
            card["effects_v2"]["branches"][1],0,card))

    def test_gain_rally_side_opp(self):
        env=SVHeadlessEnv([],[],seed=13)
        c={"name":"y","type":"spell","cost":1,"effects_v2":{
            "branches":[{"trigger":"fanfare",
                         "condition_type":"none","actions":[
                             {"action_type":"gain_rally",
                              "value":3,"side":"opp"}]}]}}
        env.execute_compiled_branches(c,trigger="fanfare",owner=0)
        self.assertEqual(env.rally_count,[0,3])
        self.assertEqual(env.rally_this_turn,[0,0])

if __name__=="__main__":
    unittest.main()
