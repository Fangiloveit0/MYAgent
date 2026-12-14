# -*- coding: utf-8 -*-
"""線D8：奧義/解放全流程稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa

def _env():
    env=SVHeadlessEnv([],[],seed=8)
    env.hands=[[],[]];env.boards=[[],[]];env.decks=[[],[]]
    env.turn=9;env.evolve_count=[0,0];env.active=0
    env.cur_pp=[10,10];env.max_pp=[10,10];env.hp=[20,20]
    return env

def _card(env):
    return env._stamp_skybound(
        {"name":"奧義卡","type":"follower","cost":1,"atk":2,
         "hp":2,"keywords":[],"effects_v2":{"branches":[
         {"trigger":"fanfare","condition_type":"skybound",
          "condition_threshold":10,"actions":[
          {"action_type":"draw","value":1}]},
         {"trigger":"evolve","condition_type":"skybound",
          "condition_threshold":15,"actions":[
          {"action_type":"heal","value":5}]}]}},0)

class TestD8(unittest.TestCase):
    def test_count_freezes_when_played(self):
        env=_env();card=_card(env);env.hands[0]=[card]
        env.decks[0]=[{"name":"x","type":"spell","cost":1}]
        self.assertEqual(env._metric("skybound_count",0,card),9)
        env.step(0)  # 打出，奧義9<10不抽
        self.assertEqual(len(env.hands[0]),0)
        env.turn=15;env.evolve_count[0]=5
        self.assertEqual(env._metric("skybound_count",0,card),9)

    def test_skybound_and_liberation_thresholds(self):
        env=_env();card=_card(env);env.hands[0]=[card]
        env.decks[0]=[{"name":"x","type":"spell","cost":1}]
        env.evolve_count[0]=1  # 在手進化+1 =>10
        env.step(0)
        self.assertEqual(len(env.hands[0]),1)  # 奧義抽1
        env=_env();card=_card(env);env.hands[0]=[card]
        env.turn=14;env.evolve_count[0]=1  # 15解放
        self.assertEqual(env._metric("skybound_count",0,card),15)
        self.assertTrue(env._condition_met(
            {"condition_type":"skybound",
             "condition_threshold":15},0,card))

    def test_bounce_restamps_and_clears_frozen(self):
        env=_env();card=_card(env);env.hands[0]=[card]
        env.step(0);env.turn=12;env.evolve_count[0]=3
        back=env._stamp_skybound(card,0)
        self.assertEqual(env._metric("skybound_count",0,back),12)
        env.evolve_count[0]=4
        self.assertEqual(env._metric("skybound_count",0,back),13)

if __name__=="__main__":
    unittest.main()
