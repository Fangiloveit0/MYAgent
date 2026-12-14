# -*- coding: utf-8 -*-
"""線G11：回合開始/結束同時誘發快照順序稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

def _env():
    e=SVHeadlessEnv([],[],seed=11)
    e.hands=[[],[]];e.boards=[[],[]]
    e.decks=[[{"name":"d","type":"spell","cost":1}]*5,
             [{"name":"d","type":"spell","cost":1}]*5]
    e.active=0;e.cur_pp=[10,10];e.max_pp=[10,10]
    e.hp=[20,20];e.turn=5
    return e

def _f(branches):
    return Follower({"name":"w","type":"follower","cost":1,
        "atk":1,"hp":1,"keywords":[],
        "effects_v2":{"branches":branches}})

def _gain_emblem(trigger,side=None):
    act={"action_type":"gain_emblem","token_name":"紋章：測試",
         "emblem_branches":[{"trigger":trigger,"actions":[
             {"action_type":"dmg_face","value":3}]}]}
    if side: act["side"]=side
    return act

class TestG11(unittest.TestCase):
    def test_emblem_gained_at_end_not_fire_same_phase(self):
        e=_env();e.boards[0]=[_f([{"trigger":"end_of_turn",
            "actions":[_gain_emblem("end_of_turn")]}])]
        e.step(158)
        self.assertEqual((e.hp[1],len(e.emblems[0])),(20,1))

    def test_opp_emblem_gained_at_end_not_fire(self):
        e=_env();e.boards[0]=[_f([{"trigger":"end_of_turn",
            "actions":[_gain_emblem("opp_end_of_turn","opp")]}])]
        e.step(158)
        self.assertEqual((e.hp[0],len(e.emblems[1])),(20,1))

    def test_existing_emblem_still_fires_at_end(self):
        e=_env()
        e.execute_compiled_branches(
            {"name":"x","effects_v2":{"branches":[{
                "trigger":"fanfare",
                "actions":[_gain_emblem("end_of_turn")]}]}},
            trigger="fanfare",owner=0)
        e.step(158)
        self.assertEqual(e.hp[1],17)

    def test_deck_end_ghost_after_drawn(self):
        # 結算中被抽走的 deck_end 卡不幽靈觸發
        e=_env()
        ghost={"name":"g","type":"follower","cost":1,"atk":1,
               "hp":1,"effects_v2":{"branches":[{
                   "trigger":"deck_end_of_turn","actions":[
                       {"action_type":"dmg_face","value":5}]}]}}
        e.decks[0]=e.decks[0]+[ghost]  # pop() 自尾端抽
        e.boards[0]=[_f([{"trigger":"end_of_turn","actions":[
            {"action_type":"draw","value":1}]}])]
        e.step(158)
        self.assertEqual(e.hp[1],20)

if __name__=="__main__":
    unittest.main()
