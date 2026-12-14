# -*- coding: utf-8 -*-
"""線F13 沉默/移除效果稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

def _f(**kw):
    card={"name":"x","atk":2,"hp":2,"keywords":["ward"],
          "effects_v2":{"branches":[]}}
    card.update(kw); return Follower(card,summon_sick=False)

class TestF13(unittest.TestCase):
    def test_silence_clears_cannot_evolve(self):
        f=_f(effects_v2={"cannot_evolve":True,"branches":[]})
        self.assertTrue(f.cannot_evolve)
        f.silence(); self.assertFalse(f.cannot_evolve)
    def test_temp_silence_restores_cannot_evolve(self):
        f=_f(effects_v2={"cannot_evolve":True,"branches":[]})
        f.silence("until_end_of_turn")
        self.assertFalse(f.cannot_evolve)
        f.remove_temp_effects(own_turn_end=True)
        self.assertTrue(f.cannot_evolve); self.assertFalse(f.silenced)
    def test_silence_clears_immune_turn(self):
        f=_f(super_evolved=True); f.immune_turn=True
        f.silence()
        self.assertFalse(f.immune_turn)
        self.assertFalse(f.super_traits_active)
    def test_init_silenced_clears(self):
        f=_f(silenced=True,
             effects_v2={"cannot_evolve":True,"branches":[]})
        self.assertFalse(f.cannot_evolve); self.assertFalse(f.ward)
    def test_remove_keyword_self(self):
        env=SVHeadlessEnv([],[],seed=13)
        card={"name":"伊蘭翠","type":"follower","cost":5,"atk":4,
              "hp":4,"keywords":["ward"],"effects_v2":{"branches":[{
                  "trigger":"evolve","condition_type":"none",
                  "actions":[{"action_type":"remove_keyword",
                              "keyword":"ward","target":"self"}]}]}}
        f=Follower(card,summon_sick=False); env.boards[0].append(f)
        env.execute_compiled_branches(card,trigger="evolve",
                                      owner=0,self_follower=f)
        self.assertFalse(f.ward)

if __name__=="__main__":
    unittest.main()
