# -*- coding: utf-8 -*-
"""線G9：隨機分布/種子/隨機目標池。"""
import os, sys, types, unittest
from collections import Counter
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower, FastRNG  # noqa

def _f(name,kw=()):
    return Follower({"name":name,"type":"follower","cost":2,"atk":2,
        "hp":2,"keywords":list(kw),"effects_v2":{"branches":[],
        "keywords":list(kw)}})

class TestG9(unittest.TestCase):
    def test_seed_deterministic_clone(self):
        a=FastRNG(42); seq=[a.randrange(100) for _ in range(5)]
        b=FastRNG(42)
        self.assertEqual(seq,[b.randrange(100) for _ in range(5)])
        c=a.clone()
        self.assertEqual([a.randrange(10) for _ in range(3)],
                         [c.randrange(10) for _ in range(3)])
    def test_distribution_uniform(self):
        r=FastRNG(1); cnt=Counter(r.randrange(3) for _ in range(30000))
        for v in cnt.values():
            self.assertTrue(9000 < v < 11000)
        r=FastRNG(2); cnt=Counter(tuple(sorted(r.sample(range(4),2)))
                                   for _ in range(12000))
        self.assertEqual(len(cnt),6)
        for v in cnt.values():
            self.assertTrue(1500 < v < 2500)
    def test_random_other_includes_untargetable(self):
        env=SVHeadlessEnv([],[],seed=9)
        env.hands=[[],[]];env.decks=[[],[]];env.hp=[20,20]
        src,ally=_f("src"),_f("光紋",["untargetable"])
        env.boards=[[src,ally],[]]
        env.execute_compiled_branches(
            {"name":"x","effects_v2":{"branches":[{
                "trigger":"fanfare","actions":[{
                    "action_type":"buff_follower","value":3,
                    "target":"random_other_my_follower"}]}]}},
            trigger="fanfare",owner=0,self_follower=src)
        self.assertEqual(ally.atk,5)
    def test_chosen_other_excludes_untargetable(self):
        env=SVHeadlessEnv([],[],seed=9)
        env.hands=[[],[]];env.decks=[[],[]];env.hp=[20,20]
        src,ally=_f("src"),_f("光紋",["untargetable"])
        env.boards=[[src,ally],[]]
        env.execute_compiled_branches(
            {"name":"x","effects_v2":{"branches":[{
                "trigger":"fanfare","actions":[{
                    "action_type":"buff_follower","value":3,
                    "target":"chosen_other_my_follower"}]}]}},
            trigger="fanfare",owner=0,self_follower=src)
        self.assertEqual(ally.atk,2)

if __name__=="__main__":
    unittest.main()
