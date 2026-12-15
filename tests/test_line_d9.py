# -*- coding: utf-8 -*-
"""線D9：tutor 檢索稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa

def _env():
    e=SVHeadlessEnv([],[],seed=9)
    e.hands=[[],[]];e.boards=[[],[]];e.hp=[20,20]
    e.decks=[[{"name":f"c{i}","type":"spell","cost":1}
              for i in range(10)],[]]
    return e

def _act(e,a):
    e.execute_compiled_branches(
        {"name":"x","effects_v2":{"branches":[{
            "trigger":"fanfare","actions":[a]}]}},
        trigger="fanfare",owner=0)

class TestD9(unittest.TestCase):
    def test_value_zero_no_tutor(self):
        e=_env();_act(e,{"action_type":"tutor","value":0})
        self.assertEqual(e.hands[0],[])
        self.assertEqual(len(e.decks[0]),10)

    def test_tutor_shuffles_deck(self):
        e=_env()
        _act(e,{"action_type":"tutor","value":1,
                "filter_name":"c5"})
        self.assertEqual([c["name"] for c in e.hands[0]],["c5"])
        self.assertEqual(len(e.decks[0]),9)
        self.assertNotEqual(
            [c["name"] for c in e.decks[0]],
            [f"c{i}" for i in range(10) if i!=5])

    def test_filter_and_distinct_and_burn(self):
        e=_env()
        e.decks[0]=[{"name":"a","type":"follower","cost":1,
                     "atk":1,"hp":1},
                    {"name":"a","type":"follower","cost":1,
                     "atk":1,"hp":1},
                    {"name":"b","type":"spell","cost":1}]
        _act(e,{"action_type":"tutor","value":2,
                "filter_type":"follower","distinct_name":True})
        self.assertEqual(len(e.hands[0]),1)
        e=_env();e.hands[0]=[{"name":"h","type":"spell",
                              "cost":1}]*9
        _act(e,{"action_type":"tutor","value":1,
                "counts_as_draw":True})
        self.assertEqual(len(e.burned_cards[0]),1)
        self.assertEqual(e.drawn_this_turn[0],1)  # 線AB254 燒牌計抽

    def test_no_match_no_loss(self):
        e=_env()
        _act(e,{"action_type":"tutor","value":1,
                "filter_name":"不存在","counts_as_draw":True})
        self.assertEqual(e.hands[0],[])
        self.assertEqual(e.hp[0],20)

if __name__=="__main__":
    unittest.main()
