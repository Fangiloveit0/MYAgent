# -*- coding: utf-8 -*-
"""線H12 策動choose費用合法性。"""
import os,sys,types,unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n,types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa
class TestH12(unittest.TestCase):
    def test_choose_engage_min_cost_legal(self):
        e=SVHeadlessEnv([],[],seed=12);e.active=0;e.cur_pp=[1,10]
        card={"name":"策","type":"amulet","cost":1,"effects_v2":{"branches":[
         {"trigger":"act","act_cost":1,"choose_group":1,"condition_type":"none","actions":[{"action_type":"draw","value":1}]},
         {"trigger":"act","act_cost":3,"choose_group":1,"condition_type":"none","actions":[{"action_type":"draw","value":2}]}]}}
        e._enter_amulet_entity(0,card)
        e.decks[0]=[{"name":"x","type":"spell","cost":1}]*5
        self.assertEqual(e.get_legal_mask()[160],1.0)
        e.step(160);self.assertEqual(e.cur_pp[0],0)
    def test_fusion_basic_counts(self):
        e=SVHeadlessEnv([],[],seed=12);e.active=0;e.cur_pp=[10,10]
        fc={"name":"融","type":"follower","cost":5,"atk":5,"hp":5,
            "effects_v2":{"fusion_target":"卡片","branches":[]}}
        m={"name":"材","type":"follower","cost":2,"atk":2,"hp":2}
        e.hands[0]=[fc,m]
        self.assertEqual(e.get_legal_mask()[165+1],1.0)
        e.step(165+1)
        self.assertEqual(fc["fused_count"],1)
        self.assertEqual(e.fusion_count[0],1)
        self.assertEqual(e.graveyard[0],0)
if __name__=="__main__":unittest.main()
