# -*- coding: utf-8 -*-
"""線E10：add_to_hand 全流程稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa

def _env():
    e=SVHeadlessEnv([],[],seed=10)
    e.hands=[[],[]];e.boards=[[],[]];e.decks=[[],[]];e.hp=[20,20]
    return e
def _act(e,a,card=None):
    c=card or {"name":"x","effects_v2":{"branches":[]}}
    c={**c,"effects_v2":{"branches":[{"trigger":"fanfare","actions":[a]}]}}
    e.execute_compiled_branches(c,trigger="fanfare",owner=0)

class TestE10(unittest.TestCase):
    def test_value_zero_adds_nothing(self):
        e=_env();_act(e,{"action_type":"add_to_hand","value":0,"token_name":"妖精"})
        self.assertEqual(e.hands[0],[])
        self.assertEqual(e._last_added_hand,[])
    def test_full_hand_no_burn_no_draw_count(self):
        e=_env();e.hands[0]=[{"name":str(i)} for i in range(9)]
        _act(e,{"action_type":"add_to_hand","value":2,"token_name":"妖精"})
        self.assertEqual(len(e.hands[0]),9)
        self.assertEqual(e.burned_cards[0],[])
        self.assertEqual(e.drawn_this_turn[0],0)
        self.assertEqual(e._last_added_hand,[])
    def test_copy_keywords_independent(self):
        e=_env()
        src={"name":"x","type":"follower","cost":2,"atk":2,"hp":2,
             "keywords":["rush"],"effects_v2":{"branches":[],"keywords":["rush"]}}
        _act(e,{"action_type":"copy_to_hand","value":1},card=src)
        e.hands[0][0]["keywords"].append("ward")
        self.assertEqual(src["keywords"],["rush"])
    def test_graveyard_spell_no_shadow_cost(self):
        e=_env();e.graveyard=[0,0]
        e.graveyard_cards=[[{"name":"法術","type":"spell","cost":1}],[]]
        _act(e,{"action_type":"add_to_hand","value":1,"source":"graveyard"})
        self.assertEqual([c["name"] for c in e.hands[0]],["法術"])
        self.assertEqual(e.graveyard[0],0)

if __name__=="__main__":
    unittest.main()
