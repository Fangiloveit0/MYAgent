# -*- coding: utf-8 -*-
"""線B13：入場監視幽靈觸發稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

def _env():
    e=SVHeadlessEnv([],[],seed=13)
    e.hands=[[],[]];e.boards=[[],[]];e.decks=[[],[]]
    e.hp=[10,20];e.active=0;e.cur_pp=[10,10];e.max_pp=[10,10];e.turn=5
    return e

def _f(name,br):
    return Follower({"name":name,"type":"follower","cost":2,
        "atk":2,"hp":2,"keywords":[],
        "effects_v2":{"branches":br}},summon_sick=False)

class TestB13(unittest.TestCase):
    def test_bounced_watcher_no_ghost(self):
        e=_env()
        w1=_f("w1",[{"trigger":"ally_follower_entered","actions":[
            {"action_type":"bounce_follower",
             "target":"all_my_followers"}]}])
        w2=_f("w2",[{"trigger":"ally_follower_entered","actions":[
            {"action_type":"heal","value":5}]}])
        new=_f("new",[]);e.boards[0]=[w1,w2,new]
        e._fire_entered_triggers(0,new)
        self.assertEqual(e.hp[0],10)
        self.assertEqual(e.boards[0],[])

    def test_destroyed_amulet_watcher_no_ghost(self):
        e=_env()
        a={"name":"A","type":"amulet","cost":1,"effects_v2":{"branches":[
            {"trigger":"ally_follower_entered","actions":[
            {"action_type":"destroy_amulet","value":1,
             "target":"chosen_my_amulet"}]}]}}
        b={"name":"B","type":"amulet","cost":1,"effects_v2":{"branches":[
            {"trigger":"ally_follower_entered","actions":[
            {"action_type":"heal","value":5}]}]}}
        e._enter_amulet_entity(0,dict(a));e._enter_amulet_entity(0,dict(b))
        new=_f("new",[]);e.boards[0]=[new]
        e._fire_entered_triggers(0,new)
        self.assertEqual(e.hp[0],10)
        self.assertEqual([x["card"]["name"]
                          for x in e.amulet_entities[0]],["A"])

    def test_normal_watcher_still_fires(self):
        e=_env()
        w=_f("w",[{"trigger":"ally_follower_entered","actions":[
            {"action_type":"heal","value":3}]}])
        ow=_f("ow",[{"trigger":"opp_follower_entered","actions":[
            {"action_type":"heal","value":2}]}])
        new=_f("new",[]);e.boards[0]=[w,new];e.boards[1]=[ow]
        e._fire_entered_triggers(0,new)
        self.assertEqual(e.hp,[13,20])

if __name__=="__main__":
    unittest.main()
