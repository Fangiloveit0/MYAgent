# -*- coding: utf-8 -*-
"""線C6：指定/隨機目標選擇稽核。"""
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
    e.active=0;e.cur_pp=[10,10];e.max_pp=[10,10];e.hp=[20,20];e.turn=8
    return e

def _f(name,kw=()):
    return Follower({"name":name,"type":"follower","cost":2,"atk":2,
        "hp":5,"keywords":list(kw),
        "effects_v2":{"branches":[],"keywords":list(kw)}})

def _act(e,target,count=1):
    card={"name":"x","type":"spell","cost":1,"effects_v2":{"branches":[
        {"trigger":"fanfare","actions":[{"action_type":"dmg_follower",
        "target":target,"value":1,"target_count":count}]}]}}
    e.execute_compiled_branches(card,trigger="fanfare",owner=0)

class TestC6(unittest.TestCase):
    def test_dead_not_targetable_legal(self):
        e=_env();d=_f("dead");d.hp=0;e.boards[1]=[d]
        e.hands[0]=[{"name":"s","type":"spell","cost":1,
            "target":"opp_follower","effects_v2":{
            "target_mode":"opp_follower","branches":[
            {"trigger":"fanfare","actions":[
            {"action_type":"dmg_follower",
             "target":"chosen_opp_follower","value":1}]}]}}]
        self.assertEqual(e.get_legal_mask()[2],0.0)

    def test_dead_not_random_target(self):
        e=_env();d=_f("dead");d.hp=0
        e.boards[1]=[d,_f("a"),_f("b")]
        _act(e,"random_opp_follower",2)
        self.assertEqual([f.hp for f in e.boards[1]],[4,4])

    def test_chosen_any_fills_own(self):
        e=_env();e.boards[0]=[_f("mine")];e.boards[1]=[_f("opp")]
        _act(e,"chosen_any_follower",2)
        self.assertEqual((e.boards[0][0].hp,e.boards[1][0].hp),(4,4))

    def test_light_ambush_rules(self):
        e=_env();e.boards[0]=[_f("mine",["light_rune","ambush"])]
        _act(e,"chosen_my_follower")
        self.assertEqual(e.boards[0][0].hp,4)  # 己方能力可指定
        e=_env();e.boards[1]=[_f("opp",["light_rune","ambush"])]
        _act(e,"chosen_opp_follower")
        self.assertEqual(e.boards[1][0].hp,5)  # 敵方指定封鎖
        _act(e,"random_opp_follower")
        self.assertEqual(e.boards[1][0].hp,4)  # 隨機不受影響

if __name__=="__main__":
    unittest.main()
