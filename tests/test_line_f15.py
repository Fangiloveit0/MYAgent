# -*- coding: utf-8 -*-
"""線F15 compile增益句式稽核。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from compile_effects_llm import _extract_actions  # noqa

def _buffs(text):
    acts,_=_extract_actions(text)
    return [(a["action_type"],a.get("value"),a.get("secondary_value"),
             a.get("target"),a.get("target_count")) for a in acts
            if a["action_type"].startswith("buff")]

class TestF15(unittest.TestCase):
    def test_random_enemy_not_duplicated(self):
        self.assertEqual(_buffs("給予隨機2個敵方從者-1/-1。"),
            [("buff_follower",-1,-1,"random_opp_follower",2)])
    def test_compound_no_cross_clause_debuff(self):
        self.assertEqual(
            _buffs("給予1個自己的從者+2/+1並給予1個敵方從者-1/-1。"),
            [("buff_ally",2,1,"chosen_my_follower",None),
             ("buff_follower",-1,-1,"chosen_opp_follower",None)])
        self.assertEqual(
            _buffs("給予自己的全體從者+1/+1，給予敵方全體從者-1/-1。"),
            [("buff_all_ally",1,1,"all_my_followers",None),
             ("buff_follower",-1,-1,"all_opp_followers",None)])
    def test_multi_chosen_target_count(self):
        self.assertEqual(_buffs("給予2個自己的從者+1/+1。"),
            [("buff_ally",1,1,"chosen_my_follower",2)])
        self.assertEqual(_buffs("給予2個敵方從者-1/-1。"),
            [("buff_follower",-1,-1,"chosen_opp_follower",2)])
        self.assertEqual(_buffs("給予2個從者+1/+1。"),
            [("buff_follower",1,1,"chosen_any_follower",2)])
    def test_ally_wording(self):
        self.assertEqual(_buffs("給予我方全體從者+2/+2。"),
            [("buff_all_ally",2,2,"all_my_followers",None)])
        self.assertEqual(_buffs("給予1個我方從者+2/+2。"),
            [("buff_ally",2,2,"chosen_my_follower",None)])
        self.assertEqual(_buffs("給予1個我方從者攻擊力+2。"),
            [("buff_ally",2,0,"chosen_my_follower",None)])
    def test_hand_deck_buff_not_self(self):
        self.assertEqual(_buffs("手牌中的自己的從者卡全體獲得+1/+1。"),
            [("buff_hand_follower",1,1,None,None)])
        self.assertEqual(_buffs("給予自己手牌中的1張從者卡+2/+2。"),
            [("buff_hand_follower_single",2,2,None,None)])
        self.assertEqual(_buffs("自己的牌庫中的從者卡全體獲得+1/+1。"),
            [("buff_deck_followers",1,1,None,None)])
    def test_baseline_unchanged(self):
        self.assertEqual(_buffs("給予1個自己的從者+2/+1。"),
            [("buff_ally",2,1,"chosen_my_follower",None)])
        self.assertEqual(_buffs("此從者獲得+2/+2。"),
            [("buff_self",2,2,"self",None)])
        self.assertEqual(_buffs("給予自己的全體從者-1/-1。"),
            [("buff_follower",-1,-1,"all_my_followers",None)])

if __name__=="__main__":
    unittest.main()
