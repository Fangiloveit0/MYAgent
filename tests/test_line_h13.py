# -*- coding: utf-8 -*-
"""線H13 增幅：逐次結算/計數安全/side=opp。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa

def _sb(name="sb",actions=None,cond="none",thr=0):
    return {"name":name,"type":"spell","cost":5,"effects_v2":{
        "branches":[{"trigger":"hand_spellboost",
                     "condition_type":cond,
                     "condition_threshold":thr,
                     "actions":actions or [{
                         "action_type":"cost_reduce_self",
                         "value":1}]}]}}

class TestH13(unittest.TestCase):
    def test_threshold_fires_once_sequential(self):
        env=SVHeadlessEnv([],[],seed=13)
        env.hands[0]=[_sb("t",[{"action_type":"draw","value":1}],
                          cond="spellboost",thr=2)]
        env.decks[0]=[{"name":"x","type":"spell","cost":1}]*5
        env._apply_spellboost_to_hand(0,2)
        self.assertEqual(len(env.hands[0]),2)  # 只抽1
        self.assertEqual(env.hands[0][0]["spellboost_count"],2)

    def test_drawn_card_gets_count_next_boost(self):
        env=SVHeadlessEnv([],[],seed=13)
        env.hands[0]=[_sb("d",[{"action_type":"draw","value":1}])]
        env.decks[0]=[_sb(),_sb()]
        env._apply_spellboost_to_hand(0,2)
        sb=[c for c in env.hands[0] if c["name"]=="sb"]
        self.assertEqual(sb[0].get("spellboost_count"),1)
        self.assertEqual(sb[0].get("cost_reduction"),1)

    def test_count_safe_and_side_opp(self):
        env=SVHeadlessEnv([],[],seed=13)
        bad=_sb(); bad["spellboost_count"]=None
        env.hands[1]=[bad]
        src={"name":"x","type":"spell","cost":1,"effects_v2":{
            "branches":[{"trigger":"fanfare",
                         "condition_type":"none","actions":[{
                             "action_type":"spellboost_hand",
                             "value":1,"side":"opp"}]}]}}
        env.execute_compiled_branches(src,trigger="fanfare",owner=0)
        self.assertEqual(env.hands[1][0]["spellboost_count"],1)
        self.assertEqual(env.hands[1][0].get("cost_reduction"),1)

    def test_single_sequential(self):
        env=SVHeadlessEnv([],[],seed=13)
        card=_sb("t",[{"action_type":"draw","value":1}],
                 cond="spellboost",thr=2)
        env.hands[0]=[card]
        env.decks[0]=[{"name":"x","type":"spell","cost":1}]*5
        env._apply_spellboost_to_hand_card(0,card,2)
        self.assertEqual(len(env.hands[0]),2)

if __name__=="__main__":
    unittest.main()
