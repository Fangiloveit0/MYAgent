# -*- coding: utf-8 -*-
"""線G15 結界/屏障/免傷：守護之壁 compile 正規化。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from compile_effects_llm import (  # noqa
    compile_with_local_heuristic as C, compile_card_rule_based)
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

class TestG15(unittest.TestCase):
    def test_guard_wall_is_barrier_not_ward(self):
        self.assertEqual(C("【疾馳】\n【守護之壁】","x","follower")
                         ["keywords"], ["storm","barrier"])
        self.assertEqual(C("【守護】\n【守護之壁】","x","follower")
                         ["keywords"], ["ward","barrier"])
    def test_guard_wall_grant_and_evo(self):
        r=C("入場曲 給予1個自己的從者【守護之壁】。","x","follower")
        a=r["branches"][0]["actions"][0]
        self.assertEqual((a["action_type"],a["keyword"]),
                         ("gain_keyword","barrier"))
        r=C("進化時 獲得【守護之壁】。","x","follower")
        self.assertEqual(r["branches"][0]["actions"][0]["keyword"],
                         "barrier")
        evo=compile_card_rule_based({
            "name":"x","type":"follower","skill_text":"【突進】",
            "evo_skill_text":"【突進】\n【守護之壁】"})
        self.assertEqual(evo["evo_keywords"],["rush","barrier"])
    def test_compiled_barrier_blocks_once_immune_keeps(self):
        env=SVHeadlessEnv([],[],seed=15)
        kw=C("【守護之壁】","x","follower")["keywords"]
        f=Follower({"name":"x","type":"follower","cost":3,"atk":2,
                    "hp":5,"keywords":kw,
                    "effects_v2":{"keywords":kw,"branches":[]}})
        self.assertTrue(f.barrier and not f.ward)
        self.assertEqual(env._damage_follower(1,f,3),0)
        self.assertEqual((f.hp,f.barrier),(5,False))
        self.assertEqual(env._damage_follower(1,f,3),3)
        self.assertEqual(f.hp,2)

if __name__=="__main__":
    unittest.main()
