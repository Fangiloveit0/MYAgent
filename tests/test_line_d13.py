# -*- coding: utf-8 -*-
"""線D13：棄牌/燒牌/牌庫操作 value<=0 不憑空生成/複製/抽牌。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa

def _env():
    e=SVHeadlessEnv([],[],seed=13)
    e.hands=[[],[]];e.decks=[[],[]];e.boards=[[],[]]
    e.active=0;e.cur_pp=[10,10];return e
def _src(act):
    return {"name":"來源","type":"spell","cost":1,
            "effects_v2":{"branches":[{"trigger":"fanfare",
            "actions":[act]}],"keywords":[],"target_mode":"none"}}
def _card(name):
    return {"name":name,"type":"follower","cost":1,
            "atk":1,"hp":1,"class_id":1}

class TestD13(unittest.TestCase):
    def test_add_to_deck_nonpositive(self):
        for val in (0,-2):
            e=_env();e.decks[0]=[_card("我牌")]
            e.execute_compiled_branches(_src({
                "action_type":"add_to_deck","value":val,
                "token_name":"生成"}),trigger="fanfare",owner=0)
            self.assertEqual(len(e.decks[0]),1)
    def test_copy_opp_nonpositive(self):
        for atype in ("copy_opp_deck_to_hand",
                      "copy_opp_hand_to_hand"):
            e=_env();e.decks[1]=[_card("敵牌")]
            e.hands[1]=[_card("敵手")]
            e._last_added_hand=[_card("舊登記")]
            e.execute_compiled_branches(_src({
                "action_type":atype,"value":0}),
                trigger="fanfare",owner=0)
            self.assertEqual(e.hands[0],[])
            self.assertEqual(e._last_added_hand,[])
    def test_draw_then_summon_nonpositive(self):
        e=_env();e.decks[0]=[_card("精靈")]
        e.execute_compiled_branches(_src({
            "action_type":"draw_then_summon_drawn","value":0}),
            trigger="fanfare",owner=0)
        self.assertEqual(len(e.decks[0]),1)
        self.assertEqual(e.boards[0],[])
    def test_positive_still_works(self):
        e=_env();e.decks[1]=[_card("敵牌")]
        e.execute_compiled_branches(_src({
            "action_type":"copy_opp_deck_to_hand","value":1}),
            trigger="fanfare",owner=0)
        self.assertEqual([c["name"] for c in e.hands[0]],["敵牌"])

if __name__=="__main__":
    unittest.main()
