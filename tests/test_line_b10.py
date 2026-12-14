# -*- coding: utf-8 -*-
"""線B10：治癒/回復上限稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

def _env():
    e=SVHeadlessEnv([],[],seed=10)
    e.hands=[[],[]];e.boards=[[],[]];e.decks=[[],[]]
    e.hp=[20,20];e.max_hp_leader=[20,20];return e

def _act(e,atype,val,**kw):
    a={"action_type":atype,"value":val};a.update(kw)
    e.execute_compiled_branches(
        {"name":"x","effects_v2":{"branches":[{
            "trigger":"fanfare","actions":[a]}]}},
        trigger="fanfare",owner=0)

class TestB10(unittest.TestCase):
    def test_gain_max_hp_negative_clamped(self):
        e=_env();_act(e,"gain_max_hp",-25)
        self.assertEqual((e.hp[0],e.max_hp_leader[0]),(1,1))
    def test_gain_max_hp_side_opp(self):
        e=_env();_act(e,"gain_max_hp",5,side="opp")
        self.assertEqual(e.hp,[20,25])
        self.assertEqual(e.max_hp_leader,[20,25])
    def test_heal_cap_and_full_no_trigger(self):
        e=_env();e.hp=[19,20]
        w=Follower({"name":"w","type":"follower","cost":2,"atk":2,
            "hp":2,"keywords":[],"effects_v2":{"branches":[{
                "trigger":"leader_healed","actions":[{
                    "action_type":"dmg_face","value":1}]}]}})
        e.boards[0]=[w];_act(e,"heal",2,target="my_leader")
        self.assertEqual(e.hp,[20,19])
        _act(e,"heal",2,target="my_leader")
        self.assertEqual(e.hp,[20,19])
    def test_heal_follower_cap_no_revive(self):
        e=_env()
        f=Follower({"name":"a","type":"follower","cost":2,"atk":2,
            "hp":5,"keywords":[],"effects_v2":{"branches":[]}})
        f.hp=2;e.boards[0]=[f]
        _act(e,"heal",9,target="all_my_followers")
        self.assertEqual(f.hp,5)

if __name__=="__main__":
    unittest.main()
