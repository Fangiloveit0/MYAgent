# -*- coding: utf-8 -*-
"""線G14 爆能出牌前判定不重複加費用。"""
import os,sys,types,unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n,types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa

class TestG14(unittest.TestCase):
    def _card(self):
        return {"name":"爆能指定","type":"spell","cost":2,
                "effects_v2":{"target_mode":"none","branches":[{
                    "trigger":"fanfare","condition_type":"enhance",
                    "condition_threshold":6,"actions":[{
                        "action_type":"dmg_follower",
                        "target":"chosen_opp_follower","value":3}]}]}}
    def test_preplay_enhance_not_double_count(self):
        env=SVHeadlessEnv([],[],seed=14); card=self._card()
        env.cur_pp=[5,0]
        self.assertEqual(env._fanfare_chosen_mode(card),(None,True))
        env.cur_pp=[6,0]
        self.assertEqual(env._fanfare_chosen_mode(card),
                         ("opp_follower",True))
    def test_execution_still_pays_total(self):
        env=SVHeadlessEnv([],[],seed=14); card=self._card()
        env.hands=[[],[]]; env.cur_pp=[4,0]  # 基礎2已扣
        env.execute_compiled_branches(card,"fanfare",owner=0)
        self.assertEqual(env.cur_pp[0],0)

if __name__=="__main__":
    unittest.main()
