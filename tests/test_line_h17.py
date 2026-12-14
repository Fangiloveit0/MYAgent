# -*- coding: utf-8 -*-
"""線H17 策動二輪：不可執行分支不進合法mask。"""
import os,sys,types,unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n,types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv,Follower  # noqa

def _env():
    e=SVHeadlessEnv([],[],seed=17);e.active=0;e.cur_pp=[10,10]
    e.decks[0]=[{"name":"x","type":"spell","cost":1}]*9
    return e
def _follower(e,br,evolved=False):
    card={"name":"策從","type":"follower","cost":2,"atk":2,"hp":2,
          "effects_v2":{"branches":[br]}}
    f=Follower(card);f.evolved=evolved;e.boards[0]=[f];return f
_DRAW={"action_type":"draw","value":1}
class TestH17(unittest.TestCase):
    def test_evolved_only_unevolved_not_legal(self):
        e=_env();_follower(e,{"trigger":"act","act_cost":0,
            "evolved_only":True,"condition_type":"none",
            "actions":[dict(_DRAW)]})
        self.assertEqual(e.get_legal_mask()[160],0.0)
    def test_unevolved_only_evolved_not_legal(self):
        e=_env();_follower(e,{"trigger":"act","act_cost":0,
            "unevolved_only":True,"condition_type":"none",
            "actions":[dict(_DRAW)]},evolved=True)
        self.assertEqual(e.get_legal_mask()[160],0.0)
    def test_once_per_turn_used_not_legal(self):
        e=_env();_follower(e,{"trigger":"act","act_cost":0,
            "once_per_turn":True,"act_repeatable":True,
            "condition_type":"none","actions":[dict(_DRAW)]})
        self.assertEqual(e.get_legal_mask()[160],1.0)
        e.step(160);self.assertEqual(len(e.hands[0]),1)
        self.assertEqual(e.get_legal_mask()[160],0.0)
    def test_normal_engage_still_legal(self):
        e=_env();_follower(e,{"trigger":"act","act_cost":1,
            "condition_type":"none","actions":[dict(_DRAW)]})
        self.assertEqual(e.get_legal_mask()[160],1.0)
        e.step(160);self.assertEqual(len(e.hands[0]),1)
        self.assertEqual(e.cur_pp[0],9)
if __name__=="__main__":unittest.main()
