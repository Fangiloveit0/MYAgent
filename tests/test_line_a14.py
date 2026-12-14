# -*- coding: utf-8 -*-
"""線A14：傷害分配/全體傷害稽核（吸血/必殺）。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

def _env():
    e=SVHeadlessEnv([],[],seed=14)
    e.hands=[[],[]];e.boards=[[],[]];e.active=0;e.hp=[10,20]
    return e

def _fol(name,atk,hp,kw=()):
    return Follower({"name":name,"type":"follower","cost":1,
        "atk":atk,"hp":hp,"keywords":list(kw),
        "effects_v2":{"branches":[]}})

def _run(e,act,src=None):
    card={"name":"src","type":"follower","cost":1,"atk":3,"hp":3,
          "effects_v2":{"branches":[{"trigger":"fanfare",
          "actions":[act]}]}}
    e.execute_compiled_branches(card,trigger="fanfare",owner=0,
                                self_follower=src)

class TestA14(unittest.TestCase):
    def test_distribute_drain_bane(self):
        e=_env();src=_fol("src",3,3,["drain","bane"])
        e.boards[0]=[src];e.boards[1]=[_fol("a",1,5)]
        _run(e,{"action_type":"distribute_damage",
                "target":"all_opp_followers","value":2},src)
        self.assertEqual(e.hp[0],13)  # 吸血看攻擊力
        self.assertEqual(e.boards[1],[])  # 必殺破壞

    def test_distribute_leader_drain(self):
        e=_env();src=_fol("src",3,3,["drain"]);e.boards[0]=[src]
        _run(e,{"action_type":"distribute_damage",
                "target":"all_opp_followers_and_leader",
                "value":4},src)
        self.assertEqual(e.hp,[13,16])

    def test_distribute_bane_barrier_survives(self):
        e=_env();src=_fol("src",3,3,["bane"]);e.boards[0]=[src]
        e.boards[1]=[_fol("a",1,5,["barrier"])]
        _run(e,{"action_type":"distribute_damage",
                "target":"all_opp_followers","value":2},src)
        self.assertEqual([(f.name,f.hp) for f in e.boards[1]],
                         [("a",5)])

    def test_aoe_bane_blocked_damage_survives(self):
        for kw in (["barrier"],["immune_damage"]):
            e=_env();src=_fol("src",3,3,["bane"])
            e.boards[0]=[src];e.boards[1]=[_fol("a",1,5,kw)]
            _run(e,{"action_type":"dmg_all_opp","value":2},src)
            self.assertEqual([(f.name,f.hp) for f in e.boards[1]],
                             [("a",5)],kw)

if __name__=="__main__":
    unittest.main()
