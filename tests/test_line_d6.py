# -*- coding: utf-8 -*-
"""線D6：謝幕曲順序/連鎖稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

def _env():
    e=SVHeadlessEnv([],[],seed=6)
    e.hands=[[],[]];e.boards=[[],[]];e.decks=[[],[]]
    e.hp=[20,20];e.active=0;e.cur_pp=[10,10];e.max_pp=[10,10];e.turn=5
    return e

def _f(name,atk=2,hp=2,lw=None,extra=None):
    br=[]
    if lw: br.append({"trigger":"last_words","actions":lw})
    if extra: br+=extra
    return Follower({"name":name,"type":"follower","cost":2,
        "atk":atk,"hp":hp,"keywords":[],
        "effects_v2":{"branches":br}},summon_sick=False)

class TestD6(unittest.TestCase):
    def test_amulet_watcher_ghost(self):
        e=_env();e.hp=[10,20]
        a={"name":"A","type":"amulet","cost":1,"effects_v2":{"branches":[
            {"trigger":"ally_card_vanished","actions":[
            {"action_type":"destroy_amulet","value":1,
             "target":"chosen_my_amulet"}]}]}}
        b={"name":"B","type":"amulet","cost":1,"effects_v2":{"branches":[
            {"trigger":"ally_card_vanished","actions":[
            {"action_type":"heal","value":5}]}]}}
        e._enter_amulet_entity(0,dict(a));e._enter_amulet_entity(0,dict(b))
        e._fire_board_triggers(0,"ally_card_vanished")
        self.assertEqual(e.hp[0],10)  # B 已被破壞不幽靈觸發
        self.assertEqual([x["card"]["name"]
                          for x in e.amulet_entities[0]],["A"])

    def test_bounced_watcher_ghost(self):
        e=_env();e.hp=[10,20]
        w1=_f("w1",extra=[{"trigger":"ally_follower_destroyed",
            "actions":[{"action_type":"bounce_follower",
                        "target":"all_my_followers"}]}])
        w2=_f("w2",extra=[{"trigger":"ally_follower_destroyed",
            "actions":[{"action_type":"heal","value":5}]}])
        a=_f("a");e.boards[0]=[w1,w2,a];a.hp=0
        e._cleanup_dead_followers(0)
        # w1 回手 w2（或自身）後，離場者不幽靈回血
        self.assertEqual(e.hp[0],10)

    def test_lw_chain_and_silence(self):
        e=_env();e.hp=[20,10]
        a=_f("a",lw=[{"action_type":"dmg_all_opp","value":5}])
        b=_f("b",lw=[{"action_type":"heal","value":3}])
        e.boards[1]=[a];e.boards[0]=[b];a.hp=0
        e._cleanup_dead_followers(1)
        self.assertEqual((e.boards,e.hp[1]),([[],[]],10))
        e=_env();a=_f("a",lw=[{"action_type":"dmg_face","value":3}])
        a.silence();e.boards[1]=[a];a.hp=0
        e._cleanup_dead_followers(1)
        self.assertEqual(e.hp,[20,20])

    def test_simultaneous_order_entry(self):
        e=_env();e.hp=[10,10]
        a=_f("a",lw=[{"action_type":"heal","value":1}])
        b=_f("b",lw=[{"action_type":"dmg_face","value":1}])
        e.boards[0]=[a,b];a.hp=0;b.hp=0
        e._cleanup_dead_followers(0)
        self.assertEqual(e.hp,[11,9])
        self.assertEqual(e.graveyard,[2,0])

if __name__=="__main__":
    unittest.main()
