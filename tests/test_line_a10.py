# -*- coding: utf-8 -*-
"""線A10：連擊 combo 全流程稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

def _env():
    e=SVHeadlessEnv([],[],seed=10)
    e.hands=[[],[]];e.boards=[[],[]]
    e.decks=[[{"name":"d","type":"spell","cost":1}]*5,
             [{"name":"d","type":"spell","cost":1}]*5]
    e.active=0;e.cur_pp=[10,10];e.max_pp=[10,10]
    e.hp=[20,20];e.turn=5
    return e

def _spell(branches=()):
    return {"name":"法術","type":"spell","cost":1,
            "effects_v2":{"branches":list(branches)}}

class TestA10(unittest.TestCase):
    def test_third_card_combo3_fanfare(self):
        e=_env();e.combo_count=[2,0]
        e.hands[0]=[_spell([{"trigger":"fanfare",
            "condition_type":"combo","condition_threshold":3,
            "actions":[{"action_type":"dmg_face","value":3}]}])]
        e.step(0)
        self.assertEqual((e.hp[1],e.combo_count[0]),(17,3))

    def test_all_types_count_combo(self):
        for typ in ("spell","amulet","follower"):
            e=_env();c=_spell();c["type"]=typ
            c.update(atk=1,hp=1);e.hands[0]=[c];e.step(0)
            self.assertEqual(e.combo_count[0],1,typ)

    def test_end_of_turn_combo_before_reset(self):
        e=_env();e.combo_count=[3,0]
        e.boards[0]=[Follower({"name":"w","type":"follower",
            "cost":1,"atk":1,"hp":1,"keywords":[],
            "effects_v2":{"branches":[{"trigger":"end_of_turn",
            "condition_type":"combo","condition_threshold":3,
            "actions":[{"action_type":"dmg_face","value":2}]}]}})]
        e.step(158)
        self.assertEqual((e.hp[1],e.combo_count,e.active),
                         (18,[0,0],1))

    def test_gain_combo_side_opp(self):
        e=_env()
        e.execute_compiled_branches(
            {"name":"x","effects_v2":{"branches":[{
                "trigger":"fanfare","actions":[{
                    "action_type":"gain_combo","value":2,
                    "side":"opp"}]}]}},
            trigger="fanfare",owner=0)
        self.assertEqual(e.combo_count,[0,2])

if __name__=="__main__":
    unittest.main()
