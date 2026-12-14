# -*- coding: utf-8 -*-
"""線D10：召喚全流程/滿場稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

def _env():
    e=SVHeadlessEnv([],[],seed=10)
    e.hands=[[],[]];e.boards=[[],[]];e.decks=[[],[]]
    e.hp=[20,20];e.turn=5;e.cur_pp=[10,10];e.max_pp=[10,10]
    return e
def _act(e,a):
    e.execute_compiled_branches(
        {"name":"x","effects_v2":{"branches":[
            {"trigger":"fanfare","actions":[a]}]}},
        trigger="fanfare",owner=0)
def _f():
    return Follower({"name":"a","type":"follower","cost":2,
        "atk":2,"hp":2,"keywords":[],"effects_v2":{"branches":[]}},
        summon_sick=False)

class TestD10(unittest.TestCase):
    def test_draw_then_summon_all_registered(self):
        e=_env()
        e.decks[0]=[{"name":n,"type":"follower","cost":1,"atk":1,
                     "hp":1,"class_id":1,"effects_v2":{"branches":[]}}
                    for n in ("d2","d1")]
        _act(e,{"action_type":"draw_then_summon_drawn","value":2})
        self.assertEqual(len(e.boards[0]),2)
        self.assertEqual(len(e._last_summoned),2)
    def test_negative_bonus_no_zombie(self):
        e=_env()
        _act(e,{"action_type":"summon_follower","value":1,
                "secondary_value":1,"token_name":"t",
                "token_atk":1,"token_hp":1,"bonus_hp":-5})
        self.assertEqual(e.boards[0],[])
    def test_full_board_overflow_and_deck_pull_stays(self):
        e=_env();e.boards[0]=[_f() for _ in range(5)]
        _act(e,{"action_type":"summon_follower","value":1,
                "secondary_value":2,"token_name":"t",
                "token_atk":1,"token_hp":1})
        self.assertEqual(len(e.boards[0]),5)
        self.assertEqual(e.rally_count[0],0)
        e.decks[0]=[{"name":"d","type":"follower","cost":1,
                     "atk":1,"hp":1,"effects_v2":{"branches":[]}}]
        _act(e,{"action_type":"summon_from_deck","value":1})
        self.assertEqual(len(e.decks[0]),1)
    def test_opp_side_summon_counts_opp_rally(self):
        e=_env()
        _act(e,{"action_type":"summon_follower","value":1,
                "secondary_value":2,"side":"opp","token_name":"t",
                "token_atk":1,"token_hp":1})
        self.assertEqual(len(e.boards[1]),2)
        self.assertEqual(e.rally_count,[0,2])

if __name__=="__main__":
    unittest.main()
