# -*- coding: utf-8 -*-
"""線B7：證據/策動完整流程稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

def _env():
    e=SVHeadlessEnv([],[],seed=7)
    e.hands=[[],[]];e.decks=[[{"name":"x","type":"spell","cost":1}]*10,
                             [{"name":"y","type":"spell","cost":1}]*10]
    e.boards=[[],[]];e.active=0;e.turn=5
    e.cur_pp=[10,10];e.max_pp=[10,10];e.hp=[20,20]
    return e

def _evidence_card():
    return {"name":"神域的物證","type":"amulet","cost":1,
            "tribes":[21],"effects_v2":{"branches":[{
                "trigger":"act","act_cost":1,"actions":[
                    {"action_type":"draw","value":1},
                    {"action_type":"gain_evidence","value":-1}]}]}}

class TestB7(unittest.TestCase):
    def test_follower_act_no_amulet_act_watcher(self):
        e=_env();e.hp[0]=10
        watcher=Follower({"name":"w","type":"follower","cost":1,
            "atk":1,"hp":1,"keywords":[],"effects_v2":{"branches":[
            {"trigger":"amulet_act","actions":[
                {"action_type":"heal","value":5}]}]}})
        actor=Follower({"name":"a","type":"follower","cost":1,
            "atk":1,"hp":1,"keywords":[],"effects_v2":{"branches":[
            {"trigger":"act","act_cost":1,"actions":[
                {"action_type":"draw","value":1}]}]}})
        e.boards[0]=[actor,watcher]
        self.assertTrue(e.step(160))
        self.assertEqual(e.hp[0],10)
        self.assertEqual(e.amulet_acted_this_turn[0],0)

    def test_evidence_merge_and_spend_to_zero_destroys(self):
        e=_env()
        ent=e._enter_amulet_entity(0,_evidence_card())
        ent["evidence"]=2;e._sync_evidence_count(0,force=True)
        self.assertTrue(e.step(160))
        self.assertEqual(e.evidence_count[0],1)
        ent2=e._enter_amulet_entity(0,_evidence_card())
        self.assertEqual(ent2["evidence"],2)  # 舊1+新1合併
        self.assertEqual(len(e.amulet_entities[0]),1)
        e.execute_compiled_branches(
            {"name":"x","effects_v2":{"branches":[{
                "trigger":"fanfare","actions":[{
                    "action_type":"gain_evidence","value":-2}]}]}},
            trigger="fanfare",owner=0)
        self.assertEqual(e.evidence_count[0],0)
        self.assertEqual(e.amulet_entities[0],[])

    def test_hand_act_not_engageable(self):
        e=_env()
        card=_evidence_card();e.hands[0]=[card]
        self.assertEqual(list(e.get_legal_mask()[160:165]),
                         [0.0]*5)

    def test_evidence_countdown_expiry_syncs(self):
        e=_env()
        ent=e._enter_amulet_entity(0,_evidence_card(),countdown=1)
        ent["evidence"]=3;e._sync_evidence_count(0,force=True)
        e.active=1
        self.assertTrue(e.step(158))
        self.assertEqual(e.evidence_count[0],0)
        self.assertEqual(e.amulet_entities[0],[])

if __name__=="__main__":
    unittest.main()
