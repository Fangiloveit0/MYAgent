# -*- coding: utf-8 -*-
"""線C7：融合完整流程稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

def _env(hand,pp=10):
    e=SVHeadlessEnv([],[],seed=7)
    e.hands=[hand,[]];e.decks=[[],[]];e.boards=[[],[]]
    e.active=0;e.turn=7;e.cur_pp=[pp,10];e.max_pp=[10,10]
    e.hp=[20,20];return e

def _fuser(branches=()):
    return {"name":"融合卡","type":"follower","cost":5,"atk":4,
            "hp":4,"keywords":[],"effects_v2":{
                "branches":list(branches),"keywords":[],
                "fusion_target":"卡片"}}

def _mat(name="素材",cost=2,typ="follower"):
    return {"name":name,"type":typ,"cost":cost,"atk":2,"hp":2,
            "keywords":[]}

class TestC7(unittest.TestCase):
    def test_fuse_action_not_consume_self_and_records(self):
        card=_fuser([{"trigger":"hand_fusion","actions":[
            {"action_type":"fuse","value":1}]}])
        e=_env([card,_mat("素材A",3)])
        self.assertTrue(e._do_fusion(0,0,1))
        # 素材A被主融合消耗；fuse 動作無其他素材，不融自身
        self.assertEqual([c["name"] for c in e.hands[0]],["融合卡"])
        self.assertEqual(e.hands[0][0]["fused_count"],1)

    def test_fuse_action_records_fused_count(self):
        card={"name":"x","type":"follower","cost":5,"atk":4,"hp":4,
              "keywords":[],"effects_v2":{"branches":[
                  {"trigger":"fanfare","actions":[
                      {"action_type":"fuse","value":2}]}]}}
        e=_env([_mat("A",3),_mat("B",4)])
        e.execute_compiled_branches(card,trigger="fanfare",owner=0)
        self.assertEqual(e.hands[0],[])
        self.assertEqual(card["fused_count"],2)
        self.assertEqual(card["fused_cost_sum"],7)
        self.assertEqual(e.fusion_count[0],2)
        self.assertEqual(e.graveyard[0],0)

    def test_amulet_material_watcher_and_no_shadow(self):
        w=Follower({"name":"資產家","type":"follower","cost":3,
            "atk":3,"hp":3,"keywords":[],"effects_v2":{"branches":[
                {"trigger":"amulet_fusion","actions":[
                    {"action_type":"heal","value":3}]}]}})
        e=_env([_fuser(),_mat("護符",typ="amulet")])
        e.boards[0]=[w];e.hp=[10,20]
        e._do_fusion(0,0,1)
        self.assertEqual(e.hp[0],13)
        self.assertEqual(e.graveyard[0],0)
        self.assertEqual(e.destroyed_cards[0],[])

    def test_clone_fused_state_independent(self):
        e=_env([_fuser(),_mat()])
        e._do_fusion(0,0,1)
        c=e.clone();c.hands[0][0]["fused_count"]=99
        self.assertEqual(e.hands[0][0]["fused_count"],1)

if __name__=="__main__":
    unittest.main()
