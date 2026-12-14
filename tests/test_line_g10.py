# -*- coding: utf-8 -*-
"""線G10：metric 計數全表稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

def _env():
    env=SVHeadlessEnv([],[],seed=10)
    env.hands=[[],[]];env.boards=[[],[]];env.decks=[[],[]]
    env.hp=[20,20];env.turn=8
    return env

def _f(name="w",hp=2,cost=2,kw=(),branches=()):
    return Follower({"name":name,"type":"follower","cost":cost,
        "atk":2,"hp":hp,"keywords":list(kw),
        "effects_v2":{"branches":list(branches),
                      "keywords":list(kw)}})

class TestG10(unittest.TestCase):
    def test_dead_follower_not_counted(self):
        env=_env(); dead=_f(kw=["ward"]); dead.hp=0
        dead.evolved=True; dead.super_evolved=True
        alive=_f("a")
        env.boards=[[dead,alive],[dead]]
        self.assertEqual(env._metric("my_board_count",0),1)
        self.assertEqual(env._metric("opp_board_count",0),0)
        self.assertEqual(env._metric("all_board_count",0),1)
        self.assertEqual(env._metric("opp_ward",0),0)
        self.assertEqual(env._metric("my_evolved_board_count",0),0)
        self.assertEqual(
            env._metric("my_super_evolved_on_board",0),0)
        self.assertEqual(env._metric("board_count_diff",0),0)
        self.assertEqual(
            env._metric("my_other_board",0,self_follower=alive),0)

    def test_neutral_explicit_only(self):
        env=_env()
        env.hands=[[{"name":"n","type":"spell","cost":1,
                     "class_id":0},
                    {"name":"x","type":"spell","cost":1},
                    {"name":"y","type":"spell","cost":1,
                     "class_id":2}],[]]
        self.assertEqual(env._metric("my_hand_neutral_count",0),1)

    def test_cost_and_named_alive_only(self):
        env=_env(); dead=_f("探鼠",cost=1); dead.hp=0
        env.boards=[[dead,_f("探鼠",cost=1)],[]]
        self.assertEqual(env._metric(
            "my_board_original_cost_1_count",0),1)
        self.assertEqual(env._metric(
            "named_on_board_探鼠_count",0),1)

    def test_basic_metrics(self):
        env=_env(); env.rally_count=[7,3]; env.faith_count=[5,0]
        env.combo_count=[2,0]; env.graveyard=[4,1]
        self.assertEqual(env._metric("rally_count",0),7)
        self.assertEqual(env._metric("faith_count",0),5)
        self.assertEqual(env._metric("combo_plus_one",0),3)
        self.assertEqual(env._metric("my_graveyard",0),4)
        self.assertEqual(env._metric("unknown_metric_xyz",0),0)

if __name__=="__main__":
    unittest.main()
