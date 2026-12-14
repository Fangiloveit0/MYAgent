# -*- coding: utf-8 -*-
"""線E9：捨棄全流程稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa

def _env():
    e=SVHeadlessEnv([],[],seed=9)
    e.hands=[[],[]];e.boards=[[],[]];e.decks=[[],[]];e.hp=[20,20]
    return e

def _act(e,a):
    e.execute_compiled_branches(
        {"name":"x","effects_v2":{"branches":[{
            "trigger":"fanfare","actions":[a]}]}},
        trigger="fanfare",owner=0)

class TestE9(unittest.TestCase):
    def test_discarded_chain_count_accumulates(self):
        e=_env()
        chain={"name":"chain","type":"spell","cost":9,
               "effects_v2":{"branches":[{
                   "trigger":"discarded","actions":[{
                       "action_type":"discard_hand","value":1}]}]}}
        e.hands[0]=[chain,{"name":"b","type":"spell","cost":2},
                    {"name":"c","type":"spell","cost":3}]
        _act(e,{"action_type":"discard_hand","value":1})
        self.assertEqual([c["name"] for c in e.hands[0]],["b"])
        self.assertEqual(e.last_discarded_count[0],2)
        self.assertEqual(e.graveyard[0],0)

    def test_both_players_discard(self):
        e=_env()
        e.hands=[[{"name":"a","type":"spell","cost":1}],
                 [{"name":"b","type":"spell","cost":1}]]
        _act(e,{"action_type":"discard_hand","value":1,
                "target":"both_players"})
        self.assertEqual(e.hands,[[],[]])
        self.assertEqual(e.last_discarded_count,[1,1])

    def test_filter_no_match_no_discard(self):
        e=_env();e.hands[0]=[{"name":"a","type":"spell","cost":1}]
        _act(e,{"action_type":"discard_hand","value":1,
                "filter_type":"follower"})
        self.assertEqual(len(e.hands[0]),1)
        self.assertEqual(e.last_discarded_count[0],0)

    def test_sequential_discard_resets_count(self):
        e=_env()
        e.hands[0]=[{"name":str(i),"type":"spell","cost":i}
                    for i in range(3)]
        e.execute_compiled_branches(
            {"name":"x","effects_v2":{"branches":[{
                "trigger":"fanfare","actions":[
                    {"action_type":"discard_hand","value":2},
                    {"action_type":"discard_hand","value":1}]}]}},
            trigger="fanfare",owner=0)
        self.assertEqual(e.last_discarded_count[0],1)

if __name__=="__main__":
    unittest.main()
