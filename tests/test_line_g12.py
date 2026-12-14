# -*- coding: utf-8 -*-
"""線G12 費用/PP/減費稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa

def env():
    e=SVHeadlessEnv([],[],seed=12);e.cur_pp=[5,5];e.max_pp=[5,5];return e
def run(e,acts):
    card={"name":"x","type":"spell","cost":1,"effects_v2":{"branches":[
        {"trigger":"fanfare","condition_type":"none","actions":acts}]}}
    e.execute_compiled_branches(card,trigger="fanfare",owner=0)

class TestG12(unittest.TestCase):
    def test_ramp_clamp_and_side(self):
        e=env();run(e,[{"action_type":"ramp","value":-9}])
        self.assertEqual(e.max_pp[0],0)
        e=env();run(e,[{"action_type":"ramp","value":1,"side":"opp"}])
        self.assertEqual(e.max_pp,[5,6])
    def test_restore_side_and_negative_lock(self):
        e=env();e.cur_pp=[0,0]
        run(e,[{"action_type":"restore_pp","value":2,"side":"opp"}])
        self.assertEqual(e.cur_pp,[0,2])
        e=env();run(e,[{"action_type":"reduce_opp_pp","value":-2}])
        self.assertEqual(e.pp_lock_next,[0,0])
    def test_negative_act_cost_no_pp_gain(self):
        e=env();card={"name":"a","type":"amulet","cost":1,
            "effects_v2":{"branches":[{"trigger":"act","act_cost":-3,
            "condition_type":"none","actions":[
                {"action_type":"draw","value":0}]}]}}
        self.assertEqual(e._engage_info(card)[0],0)
        e._try_act(card,owner=0,manual=True)
        self.assertEqual(e.cur_pp[0],5)
    def test_effective_cost_bad_fields(self):
        e=env()
        self.assertEqual(e._effective_cost({"cost":None}),0)
        self.assertEqual(e._effective_cost(
            {"cost":3,"cost_reduction":None}),3)
        self.assertEqual(e._effective_cost(
            {"cost":3,"cost_reduction":"x"}),3)
    def test_cost_reduce_hand_side_opp(self):
        e=env();e.hands=[[{"name":"a","cost":5}],
                         [{"name":"b","cost":5}]]
        run(e,[{"action_type":"cost_reduce_hand","value":2,
                "side":"opp"}])
        self.assertNotIn("cost_reduction",e.hands[0][0])
        self.assertEqual(e.hands[1][0]["cost_reduction"],2)

if __name__=="__main__":
    unittest.main()
