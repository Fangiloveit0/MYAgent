# -*- coding: utf-8 -*-
"""線D14：證據/信仰/土之印 side 與信仰抵扣。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa

def _card(name,branches,ctype="spell",**x):
    c={"id":name,"name":name,"type":ctype,"cost":1,"atk":0,
       "hp":0,"keywords":[],"target":"none",
       "effects_v2":{"target_mode":"none","keywords":[],
                     "branches":branches}}
    c.update(x); return c

def _br(acts,**x):
    b={"trigger":"fanfare","condition_type":"none",
       "condition_threshold":0,"actions":acts}
    b.update(x); return b

class TestD14(unittest.TestCase):
    def _env_evidence(self):
        env=SVHeadlessEnv([],[],seed=14)
        env.hands=[[],[]]; env.boards=[[],[]]
        for side in (0,1):
            env._enter_amulet_entity(side,_card(
                "神域的物證",[],"amulet",tribes=[21]))
        return env
    def test_gain_evidence_opp(self):
        env=self._env_evidence()
        env.execute_compiled_branches(_card("x",[_br([{
            "action_type":"gain_evidence","value":2,
            "side":"opp"}])]),trigger="fanfare",owner=0)
        self.assertEqual(env.evidence_count,[1,3])
    def test_add_earth_sigil_opp(self):
        env=SVHeadlessEnv([],[],seed=14)
        env.execute_compiled_branches(_card("x",[_br([{
            "action_type":"add_earth_sigil","value":2,
            "side":"opp"}])]),trigger="fanfare",owner=0)
        self.assertEqual(env.earth_sigils,[0,2])
    def test_faith_credit_not_for_opp(self):
        env=SVHeadlessEnv([],[],seed=14)
        env.faith_count=[10,10]; env.hands=[[],[]]
        env.decks=[[_card("d",[])],[]]
        env.execute_compiled_branches(_card("x",[_br([
            {"action_type":"gain_faith","value":-5,
             "side":"opp"},
            {"action_type":"draw","value":1}],
            condition_type="faith",condition_threshold=5)]),
            trigger="fanfare",owner=0)
        self.assertEqual(env.faith_count,[5,5])
        self.assertEqual(len(env.hands[0]),1)
    def test_faith_credit_own_still(self):
        env=SVHeadlessEnv([],[],seed=14)
        env.faith_count=[10,0]
        env.execute_compiled_branches(_card("x",[_br([
            {"action_type":"gain_faith","value":-5}],
            condition_type="faith",condition_threshold=5)]),
            trigger="fanfare",owner=0)
        self.assertEqual(env.faith_count,[5,0])

if __name__=="__main__":
    unittest.main()
