# -*- coding: utf-8 -*-
"""線C5：回手/洗回/放逐區域移動稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

def _env():
    env=SVHeadlessEnv([],[],seed=5)
    env.hands=[[],[]];env.boards=[[],[]];env.decks=[[],[]]
    env.active=0;env.cur_pp=[10,10];env.max_pp=[10,10]
    env.hp=[20,20];env.turn=8
    return env

def _act(env,atype,target):
    card={"name":"x","type":"spell","cost":1,"effects_v2":{"target_mode":"opp_card","branches":[
        {"trigger":"fanfare","actions":[{"action_type":atype,
        "target":target,"value":1}]}]}}
    env.execute_compiled_branches(card,trigger="fanfare",owner=0,chosen_opp=0)

class TestC5(unittest.TestCase):
    def test_bounce_amulet_to_hand(self):
        env=_env()
        amu={"name":"護符","type":"amulet","cost":2,
             "effects_v2":{"branches":[]}}
        env._enter_amulet_entity(1,dict(amu))
        _act(env,"bounce_follower","chosen_opp_card")
        self.assertEqual(env.amulet_entities[1],[])
        self.assertEqual([c["name"] for c in env.hands[1]],["護符"])

    def test_banish_follower_own_banished_branch(self):
        env=_env();env.hp=[20,10]
        f=Follower({"name":"消失回血","type":"follower","cost":2,
            "atk":2,"hp":2,"keywords":[],"effects_v2":{"branches":[
            {"trigger":"banished","actions":[
            {"action_type":"heal","value":3}]}]}})
        env.boards[1]=[f]
        _act(env,"banish_follower","chosen_opp_follower")
        self.assertEqual(env.boards[1],[])
        self.assertEqual(env.hp[1],13)
        self.assertEqual(env.graveyard[1],0)

    def test_bounce_resets_buff_and_no_graveyard(self):
        env=_env()
        f=Follower({"name":"a","type":"follower","cost":3,"atk":2,
            "hp":2,"keywords":[],"effects_v2":{"branches":[]}})
        f.atk=9;f.hp=1;env.boards[1]=[f]
        _act(env,"bounce_follower","chosen_opp_follower")
        self.assertEqual(env.hands[1][0]["atk"],2)
        self.assertEqual(env.graveyard[1],0)

if __name__=="__main__":
    unittest.main()
