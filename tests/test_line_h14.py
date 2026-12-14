# -*- coding: utf-8 -*-
"""線H14：連擊 combo 條件稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

def _env(combo=0):
    e=SVHeadlessEnv([],[],seed=14)
    e.hands=[[],[]];e.boards=[[],[]];e.decks=[[]]*2
    e.active=0;e.cur_pp=[10,10];e.max_pp=[10,10]
    e.hp=[20,20];e.combo_count=[combo,0]
    return e

def _magachiyo():
    # 煙管的罪人型：combo<3 指定單體、>=3 全體互斥
    return {"name":"煙管","type":"follower","cost":1,
            "atk":1,"hp":1,"effects_v2":{
            "target_mode":"opp_follower","branches":[
            {"trigger":"fanfare","condition_type":"threshold",
             "condition_metric":"combo_count",
             "condition_op":"<","condition_threshold":3,
             "actions":[{"action_type":"dmg_follower",
                         "target":"chosen_opp_follower",
                         "value":4}]},
            {"trigger":"fanfare","condition_type":"threshold",
             "condition_metric":"combo_count",
             "condition_op":">=","condition_threshold":3,
             "actions":[{"action_type":"dmg_all_opp",
                         "target":"all_opp_followers",
                         "value":4}]}]}}

class TestH14(unittest.TestCase):
    def test_threshold_combo_target_mode_includes_self(self):
        # 第2張（combo=1）：單體指定；第3張（combo=2）：
        # 連擊3全體，不需指定（原誤判仍需指定）
        for combo,mode in ((1,"opp_follower"),(2,None)):
            e=_env(combo);card=_magachiyo();e.hands[0]=[card]
            self.assertEqual(e._fanfare_chosen_mode(card)[0],
                             mode,combo)

    def test_threshold_combo_legal_slots(self):
        e=_env(2)
        e.boards[1]=[Follower({"name":"o","type":"follower",
            "cost":1,"atk":1,"hp":5,"keywords":[]})]
        e.hands[0]=[_magachiyo()]
        slots=[i for i in range(13) if e.get_legal_mask()[i]]
        self.assertEqual(slots,[0])
        e.step(0)
        self.assertEqual(e.boards[1][0].hp,1)  # 全體4傷

    def test_threshold_combo_static_cost_includes_self(self):
        card={"name":"x","type":"spell","cost":5,
              "effects_v2":{"branches":[{
                  "trigger":"fanfare",
                  "condition_type":"threshold",
                  "condition_metric":"combo_count",
                  "condition_op":">=",
                  "condition_threshold":3,
                  "actions":[{"action_type":
                              "cost_reduce_self",
                              "value":2}]}]}}
        self.assertEqual(_env(2)._effective_cost(card),3)
        self.assertEqual(_env(1)._effective_cost(card),5)

    def test_hand_end_combo_excludes_self(self):
        # 緋岸橙醉型：手牌結束觸發，本卡未打出不計
        e=_env()
        spell={"name":"緋岸","type":"spell","cost":4,
               "effects_v2":{"branches":[{
                   "trigger":"hand_end_of_turn",
                   "condition_type":"combo",
                   "condition_threshold":3,
                   "actions":[{"action_type":
                               "cost_reduce_self",
                               "value":1}]}]}}
        filler=lambda: {"name":"f","type":"spell","cost":1,
                        "effects_v2":{"branches":[]}}
        e.hands[0]=[filler(),filler(),spell]
        e.step(0);e.step(0);e.step(158)
        self.assertEqual(e._effective_cost(spell),4)

if __name__=="__main__":
    unittest.main()
