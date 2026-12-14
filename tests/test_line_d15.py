# -*- coding: utf-8 -*-
"""線D15：死靈術/影子/墓地。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa

def _card(name, branches=None):
    return {"id":name,"name":name,"type":"follower","cost":2,
            "atk":2,"hp":2,"keywords":[],
            "effects_v2":{"branches":branches or []}}

def _env():
    env=SVHeadlessEnv([],[],seed=15)
    env.hands=[[],[]];env.boards=[[],[]]
    env.decks=[[_card(f"d{i}") for i in range(10)] for _ in range(2)]
    env.active=0;env.cur_pp=[10,10];env.max_pp=[10,10]
    return env

class TestD15(unittest.TestCase):
    def test_gain_graveyard_side_opp(self):
        env=_env();env.graveyard=[3,3]
        env.execute_compiled_branches(_card("x",[{
            "trigger":"fanfare","condition_type":"none","actions":[{
                "action_type":"gain_graveyard","value":-2,
                "side":"opp"}]}]),trigger="fanfare",owner=0)
        self.assertEqual(env.graveyard,[3,1])

    def test_necromancy_no_double_consume(self):
        env=_env();env.graveyard=[10,0]
        env.execute_compiled_branches(_card("x",[{
            "trigger":"fanfare","condition_type":"necromancy",
            "condition_threshold":4,"actions":[
                {"action_type":"gain_graveyard","value":-4},
                {"action_type":"draw","value":1}]}]),
            trigger="fanfare",owner=0)
        self.assertEqual(env.graveyard,[6,0])
        self.assertEqual(len(env.hands[0]),1)

    def test_necromancy_insufficient_other_branch_fires(self):
        env=_env();env.graveyard=[2,0];env.hp[0]=10
        env.execute_compiled_branches(_card("x",[
            {"trigger":"fanfare","condition_type":"necromancy",
             "condition_threshold":4,"actions":[
                 {"action_type":"draw","value":1}]},
            {"trigger":"fanfare","condition_type":"none","actions":[
                {"action_type":"heal","target":"my_leader",
                 "value":2}]}]),trigger="fanfare",owner=0)
        self.assertEqual((env.graveyard[0],env.hp[0],
                          len(env.hands[0])),(2,12,0))

if __name__=="__main__":
    unittest.main()
