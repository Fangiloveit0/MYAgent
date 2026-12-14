# -*- coding: utf-8 -*-
"""Step217 Nai：解放不與奧義同發、本回合連携只計入場。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa

class Test217(unittest.TestCase):
    def _env(self):
        env=SVHeadlessEnv([],[],seed=217)
        env.hands=[[],[]];env.boards=[[],[]];env.decks=[[],[]]
        env.hp=[20,20];env.turn=15;env.evolve_count=[0,0]
        return env
    def test_super_skybound_only(self):
        env=self._env()
        card={"name":"奧義卡","effects_v2":{"branches":[
            {"trigger":"fanfare","condition_type":"skybound",
             "condition_threshold":10,"actions":[
             {"action_type":"dmg_face","value":1}]},
            {"trigger":"fanfare","condition_type":"skybound",
             "condition_threshold":15,"actions":[
             {"action_type":"dmg_face","value":5}]}]}}
        card=env._stamp_skybound(card,0)
        env.execute_compiled_branches(card,trigger="fanfare",owner=0)
        self.assertEqual(env.hp[1],15)
    def test_gain_rally_not_this_turn(self):
        env=self._env()
        env.execute_compiled_branches(
            {"name":"x","effects_v2":{"branches":[{
                "trigger":"fanfare","actions":[{
                    "action_type":"gain_rally","value":3}]}]}},
            trigger="fanfare",owner=0)
        self.assertEqual(env.rally_count[0],3)
        self.assertEqual(env.rally_this_turn[0],0)

if __name__=="__main__":
    unittest.main()
