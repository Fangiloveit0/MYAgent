# -*- coding: utf-8 -*-
"""線E8：死靈術 necromancy/影子計數消耗稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

def _env():
    env=SVHeadlessEnv([],[],seed=8)
    env.hands=[[],[]];env.boards=[[],[]];env.decks=[[],[]]
    env.active=0;env.cur_pp=[10,10];env.max_pp=[10,10]
    env.hp=[20,20];env.turn=8
    return env

def _necro(env,thresh):
    card={"name":"x","type":"spell","cost":1,"effects_v2":{"branches":[
        {"trigger":"fanfare","condition_type":"necromancy",
         "condition_threshold":thresh,"actions":[
         {"action_type":"heal","value":3}]}]}}
    env.execute_compiled_branches(card,trigger="fanfare",owner=0)

class TestE8(unittest.TestCase):
    def test_exact_consume(self):
        env=_env();env.hp=[10,20];env.graveyard=[4,9]
        _necro(env,4)
        self.assertEqual((env.graveyard,env.hp[0]),([0,9],13))

    def test_insufficient_no_fire_no_consume(self):
        env=_env();env.hp=[10,20];env.graveyard=[3,9]
        _necro(env,4)
        self.assertEqual((env.graveyard,env.hp[0]),([3,9],10))

    def test_gain_graveyard_negative_clamp(self):
        env=_env();env.graveyard=[2,0]
        card={"name":"x","effects_v2":{"branches":[{
            "trigger":"fanfare","actions":[{
            "action_type":"gain_graveyard","value":-5}]}]}}
        env.execute_compiled_branches(card,trigger="fanfare",owner=0)
        self.assertGreaterEqual(env.graveyard[0],0)

    def test_shadow_only_destroyed_follower(self):
        env=_env()
        f=Follower({"name":"a","type":"follower","cost":2,"atk":2,
                    "hp":2,"keywords":[],"effects_v2":{"branches":[]}})
        f.hp=0;env.boards[0]=[f];env._cleanup_dead_followers(0)
        self.assertEqual(env.graveyard[0],1)
        # 捨棄不計影子
        env.hands[0]=[{"name":"s","type":"spell","cost":1}]
        env._discard_card_at(0,0)
        self.assertEqual(env.graveyard[0],1)

if __name__=="__main__":
    unittest.main()
