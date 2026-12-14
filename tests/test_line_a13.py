# -*- coding: utf-8 -*-
"""線A13：條件判定 metric 稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

def _env():
    e=SVHeadlessEnv([],[],seed=13)
    e.hands=[[],[]];e.boards=[[],[]];e.decks=[[],[]]
    return e

class TestA13(unittest.TestCase):
    def test_ge_cost_dead_not_counted(self):
        e=_env()
        f=Follower({"name":"x","cost":6,"atk":1,"hp":1,
                    "type":"follower"})
        f.hp=0; e.boards[0]=[f]; e.boards[1]=[f]
        self.assertEqual(
            e._metric("my_board_original_cost_ge6_count",0),0)
        self.assertEqual(
            e._metric("opp_board_original_cost_ge6_count",0),0)
        f.hp=1
        self.assertEqual(
            e._metric("my_board_original_cost_ge6_count",0),1)

    def test_other_cost_excludes_self_amulet(self):
        e=_env()
        card={"name":"A","cost":1,"type":"amulet"}
        other={"name":"B","cost":1,"type":"amulet"}
        e.amulet_entities[0]=[{"card":card},{"card":other}]
        self.assertEqual(e._metric(
            "my_other_board_original_cost_1_count",0,card),1)
        self.assertEqual(e._metric(
            "all_other_board_original_cost_1_count",0,card),1)
        # 非 other 仍含自身
        self.assertEqual(e._metric(
            "my_board_original_cost_1_count",0,card),2)

    def test_silenced_last_words_not_counted(self):
        e=_env()
        f=Follower({"name":"lw","cost":2,"atk":1,"hp":2,
                    "type":"follower","effects_v2":{"branches":[
                        {"trigger":"last_words","actions":[]}]}})
        e.boards[0]=[f]
        self.assertEqual(
            e._metric("my_last_words_board_count",0),1)
        f.silenced=True
        self.assertEqual(
            e._metric("my_last_words_board_count",0),0)

    def test_condition_card_none_no_crash(self):
        e=_env()
        for ct in ("spellboost","enhance","skybound"):
            self.assertFalse(e._condition_met(
                {"condition_type":ct,
                 "condition_threshold":1},0,None),ct)

if __name__=="__main__":
    unittest.main()
