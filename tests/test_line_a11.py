# -*- coding: utf-8 -*-
"""線A11：隨機傷害/破壞目標池稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

def _env(seed=1):
    e=SVHeadlessEnv([],[],seed=seed)
    e.hands=[[],[]];e.boards=[[],[]]
    e.decks=[[{"name":"d","type":"spell","cost":1}]*5,
             [{"name":"d","type":"spell","cost":1}]*5]
    e.active=0;e.cur_pp=[10,10];e.max_pp=[10,10]
    e.hp=[20,20];e.turn=5
    return e

def _amulet(e,side,name):
    c={"name":name,"type":"amulet","cost":2,
       "effects_v2":{"branches":[]}}
    e.amulet_entities[side].append({"card":c})
    e.amulet_count[side]+=1

def _run(e,act):
    card={"name":"x","type":"spell","cost":1,"effects_v2":{
        "branches":[{"trigger":"fanfare","actions":[act]}]}}
    e.execute_compiled_branches(card,trigger="fanfare",owner=0)

class TestA11(unittest.TestCase):
    def test_random_destroy_amulet_actually_random(self):
        seen=set()
        for s in range(60):
            e=_env(s)
            for n in "ABC": _amulet(e,1,n)
            _run(e,{"action_type":"destroy_amulet",
                    "target":"random_opp_follower"})
            seen.add(tuple(x["card"]["name"]
                           for x in e.amulet_entities[1]))
        self.assertEqual(seen,{("B","C"),("A","C"),("A","B")})

    def test_destroy_amulet_target_count_zero(self):
        e=_env();_amulet(e,1,"A")
        _run(e,{"action_type":"destroy_amulet",
                "target":"random_opp_follower","target_count":0})
        self.assertEqual(len(e.amulet_entities[1]),1)

    def test_random_any_amulet_skips_earth_sigil_side(self):
        # 敵方僅土之印（免疫）、我方 1 護符：隨機任一必拆我方
        for s in range(20):
            e=_env(s)
            c={"name":"大地之魔片","type":"amulet","cost":1,
               "effects_v2":{"branches":[]}}
            e.amulet_entities[1].append({"card":c})
            e.amulet_count[1]+=1
            _amulet(e,0,"mine")
            _run(e,{"action_type":"destroy_amulet",
                    "target":"random_follower"})
            self.assertEqual(len(e.amulet_entities[0]),0)
            self.assertEqual(len(e.amulet_entities[1]),1)

    def test_random_dmg_pool_includes_ambush_excludes_dead(self):
        e=_env()
        for n,kw in (("amb",{"ambush":True}),
                     ("unt",{"untargetable":True}),("dead",{})):
            f=Follower({"name":n,"type":"follower","cost":2,
                        "atk":2,"hp":5},summon_sick=False)
            for k,v in kw.items(): setattr(f,k,v)
            if n=="dead": f.hp=0
            e.boards[1].append(f)
        got=e._resolve_targets(
            {"action_type":"dmg_follower",
             "target":"random_opp_follower","target_count":5},
            0,-1,-1,-1,None,None,"chosen_opp_follower")
        self.assertEqual({f.name for _,f in got},{"amb","unt"})

if __name__=="__main__":
    unittest.main()
