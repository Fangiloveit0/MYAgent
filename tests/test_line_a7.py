# -*- coding: utf-8 -*-
"""線A7：增幅/連擊/貪婪計數稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa

def _env():
    e=SVHeadlessEnv([],[],seed=7)
    e.hands=[[],[]];e.boards=[[],[]]
    e.decks=[[{"name":"d","type":"spell","cost":1}]*5,
             [{"name":"d","type":"spell","cost":1}]*5]
    e.active=0;e.cur_pp=[10,10];e.max_pp=[10,10]
    e.hp=[20,20];e.turn=5
    return e

_SB={"name":"增幅卡","type":"spell","cost":1,"effects_v2":{"branches":[
    {"trigger":"fanfare","condition_type":"spellboost",
     "condition_threshold":1,"actions":[]}]}}

class TestA7(unittest.TestCase):
    def test_emblem_spell_spellboosts(self):
        e=_env()
        e.hands[0]=[dict(_SB),{"name":"紋章法術","type":"spell",
            "cost":1,"is_emblem":True,"effects_v2":{"branches":[]}}]
        e.step(13)
        self.assertEqual(e.hands[0][0].get("spellboost_count"),1)
        self.assertEqual(e.combo_count[0],1)

    def test_spell_spellboosts_and_combo(self):
        e=_env()
        e.hands[0]=[dict(_SB),{"name":"法術","type":"spell",
            "cost":1,"effects_v2":{"branches":[]}}]
        e.step(13)
        self.assertEqual(e.hands[0][0].get("spellboost_count"),1)
        self.assertEqual(e.combo_count[0],1)

    def test_gain_combo_not_negative(self):
        e=_env()
        e.execute_compiled_branches(
            {"name":"x","effects_v2":{"branches":[{
                "trigger":"fanfare","actions":[{
                    "action_type":"gain_combo","value":-2}]}]}},
            trigger="fanfare",owner=0)
        self.assertEqual(e.combo_count[0],0)

    def test_avarice_opp_draw_reset(self):
        e=_env();e._draw_cards(1,2)
        self.assertEqual(e.drawn_this_turn[1],2)
        e.step(158)
        self.assertEqual(e.drawn_this_turn[1],1)  # 僅回合抽牌

if __name__=="__main__":
    unittest.main()
