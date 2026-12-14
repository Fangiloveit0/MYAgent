# -*- coding: utf-8 -*-
"""線F8：紋章上限/同名去重含打出路徑。"""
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
    env.active=0;env.cur_pp=[10,10];env.max_pp=[10,10];env.hp=[20,20]
    return env

def _crest(name):
    return {"name":name,"type":"spell","cost":1,
            "effects_v2":{"is_emblem":True,"branches":[]}}

class TestF8(unittest.TestCase):
    def test_play_emblem_dedup_and_cap(self):
        env=_env()
        env.hands[0]=[_crest("紋章甲"),_crest("紋章甲")]
        env.step(0); env.step(0)
        self.assertEqual(len(env.emblems[0]),1)
        env.emblems[0]=[_crest(f"紋章{i}") for i in range(5)]
        env.hands[0]=[_crest("紋章乙")]
        env.step(0)
        self.assertEqual(len(env.emblems[0]),5)

    def test_gain_emblem_still_capped(self):
        env=_env()
        env.emblems[0]=[_crest(f"紋章{i}") for i in range(5)]
        env.execute_compiled_branches(
            {"name":"x","effects_v2":{"branches":[{
                "trigger":"fanfare","actions":[{
                    "action_type":"gain_emblem",
                    "token_name":"新紋章"}]}]}},
            trigger="fanfare",owner=0)
        self.assertEqual(len(env.emblems[0]),5)

    def test_expire_no_graveyard(self):
        env=_env()
        e=_crest("紋章甲"); e["countdown"]=1
        e["effects_v2"]["branches"]=[{"trigger":"last_words",
            "actions":[{"action_type":"heal","value":2}]}]
        env.emblems[0]=[e]; env.hp=[10,20]
        env._expire_emblem(0,e)
        self.assertEqual(env.emblems[0],[])
        self.assertEqual(env.hp[0],12)
        self.assertEqual(env.graveyard[0],0)

if __name__=="__main__":
    unittest.main()
