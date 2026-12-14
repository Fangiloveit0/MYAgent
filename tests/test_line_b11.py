# -*- coding: utf-8 -*-
"""線B11 抽牌/加入/檢索 value<=0 不生成。"""
import os,sys,types,unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n,types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa
def _c(n): return {"name":n,"type":"follower","cost":1,"atk":1,
                   "hp":1,"class_id":2,"effects_v2":{"branches":[]}}
class TestB11(unittest.TestCase):
    def _run(self,act):
        env=SVHeadlessEnv([],[],seed=11)
        env.hands=[[],[_c("o1")]]
        env.decks=[[_c(f"d{i}") for i in range(5)],[_c("od")]]
        env.active=0
        src={"name":"src","type":"spell","cost":1,"effects_v2":
             {"branches":[{"trigger":"fanfare",
              "condition_type":"none","actions":[act]}]}}
        env.execute_compiled_branches(src,trigger="fanfare",owner=0)
        return env
    def test_nonpositive_no_generate(self):
        for act in ({"action_type":"draw_then_summon_drawn","value":0},
                    {"action_type":"copy_opp_deck_to_hand","value":0},
                    {"action_type":"copy_opp_hand_to_hand","value":-1}):
            e=self._run(act)
            self.assertEqual(len(e.hands[0]),0,act)
            self.assertEqual(len(e.decks[0]),5,act)
        e=self._run({"action_type":"add_to_deck","value":0,
                     "token_name":"妖精"})
        self.assertEqual(len(e.decks[0]),5)
    def test_positive_still_works(self):
        e=self._run({"action_type":"copy_opp_hand_to_hand","value":1})
        self.assertEqual(len(e.hands[0]),1)
        e=self._run({"action_type":"add_to_deck","value":2,
                     "token_name":"妖精"})
        self.assertEqual(len(e.decks[0]),7)
if __name__=="__main__": unittest.main()
