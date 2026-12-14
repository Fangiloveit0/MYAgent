# -*- coding: utf-8 -*-
"""線B6：PP/Bonus PP/爆能/費用修正稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa

def _env(active=0,turn=3):
    e=SVHeadlessEnv([],[],seed=6)
    e.hands=[[],[]];e.boards=[[],[]]
    e.decks=[[{"name":"x","type":"spell","cost":1}]*5,
             [{"name":"y","type":"spell","cost":1}]*5]
    e.active=active;e.turn=turn;e.cur_pp=[3,3];e.max_pp=[3,3]
    e.hp=[20,20]
    return e

def _act(e,atype,val,**kw):
    a={"action_type":atype,"value":val};a.update(kw)
    e.execute_compiled_branches(
        {"name":"c","effects_v2":{"branches":[
            {"trigger":"fanfare","actions":[a]}]}},
        trigger="fanfare",owner=e.active)

class TestB6(unittest.TestCase):
    def test_bonus_pp_windows_and_once(self):
        e=_env(active=1)
        self.assertTrue(e.step(157));self.assertEqual(e.cur_pp[1],4)
        self.assertFalse(e.step(157))  # 同窗不可重複
        e=_env(active=0)
        self.assertFalse(e.step(157))  # 先攻無 Bonus PP
        e=_env(active=1,turn=6);e.extra_pp_used=[True,False]
        self.assertTrue(e.step(157))  # 第6回合起第二顆

    def test_ramp_max_only_and_legacy_value(self):
        e=_env();_act(e,"ramp",1)
        self.assertEqual((e.max_pp[0],e.cur_pp[0]),(4,3))
        e=_env();e._execute_legacy_effects(
            {"name":"l","effects":{"ramp":2}},0)
        self.assertEqual(e.max_pp[0],5)
        e.max_pp[0]=9;e._execute_legacy_effects(
            {"name":"l","effects":{"ramp":2}},0)
        self.assertEqual(e.max_pp[0],10)

    def test_restore_pp_cap_and_bonus_preserved(self):
        e=_env();e.cur_pp[0]=2;_act(e,"restore_pp",5)
        self.assertEqual(e.cur_pp[0],3)  # 不超過上限
        e.cur_pp[0]=4;_act(e,"restore_pp",2)
        self.assertEqual(e.cur_pp[0],4)  # Bonus PP 不反扣

    def test_enhance_total_paid_with_cost_increase(self):
        e=_env(turn=7);e.cur_pp=[7,7];e.max_pp=[7,7]
        e.hands[0]=[{"name":"enh","type":"spell","cost":5,
            "cost_reduction":-2,"effects_v2":{"branches":[
            {"trigger":"fanfare","condition_type":"enhance",
             "condition_threshold":7,"actions":[
             {"action_type":"dmg_face","value":3}]}]}}]
        self.assertTrue(e.step(0))
        self.assertEqual((e.cur_pp[0],e.hp[1]),(0,17))

    def test_cost_increase_opp_temp_expiry(self):
        e=_env();e.hands[1]=[{"name":"a","type":"follower",
            "cost":3,"atk":1,"hp":1}]
        _act(e,"cost_increase_hand",2,target="opp_leader",
             duration="until_opp_end_of_turn")
        self.assertEqual(e._effective_cost(e.hands[1][0]),5)
        e.step(158)  # 我方結束不到期
        self.assertEqual(e._effective_cost(e.hands[1][0]),5)
        e.step(158)  # 敵方結束到期
        self.assertEqual(e._effective_cost(e.hands[1][0]),3)

if __name__=="__main__":
    unittest.main()
