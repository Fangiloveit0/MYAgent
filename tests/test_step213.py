# -*- coding: utf-8 -*-
"""Step213 Nai：手牌消失不觸發消失監視者。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

class Test213(unittest.TestCase):
    def test_banish_hand_no_vanish_watcher(self):
        env=SVHeadlessEnv([],[],seed=213)
        env.hands=[[{"name":"a","type":"spell","cost":1}],[]]
        env.boards=[[],[]];env.decks=[[],[]];env.hp=[20,20]
        watcher=Follower({"name":"守墓人","type":"follower","cost":2,
            "atk":2,"hp":2,"keywords":[],"effects_v2":{"branches":[
            {"trigger":"ally_card_vanished","actions":[
            {"action_type":"heal","value":5}]}]}})
        env.boards[0]=[watcher]
        env.execute_compiled_branches(
            {"name":"兔","effects_v2":{"branches":[{
                "trigger":"fanfare","actions":[{
                    "action_type":"banish_hand","value":1}]}]}},
            trigger="fanfare",owner=0)
        self.assertEqual(env.hands[0],[])
        self.assertEqual(env.hp[0],20)

if __name__=="__main__":
    unittest.main()
