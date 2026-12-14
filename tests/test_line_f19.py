# -*- coding: utf-8 -*-
"""線F19 compile增益句式二輪。"""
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

class TestF19(unittest.TestCase):
    def test_all_word_order(self):
        self.assertEqual(_buffs("給予我方從者全體+1/+1。"),
            [("buff_all_ally",1,1,"all_my_followers",None)])
        self.assertEqual(_buffs("給予敵方從者全體-1/-1。"),
            [("buff_follower",-1,-1,"all_opp_followers",None)])
        self.assertEqual(_buffs("給予全部自己的從者+1/+1。"),
            [("buff_all_ally",1,1,"all_my_followers",None)])
        self.assertEqual(_buffs("給予全部敵方從者-1/-1。"),
            [("buff_follower",-1,-1,"all_opp_followers",None)])
        self.assertEqual(_buffs("給予全部從者+1/+1。"),
            [("buff_follower",1,1,"all_followers",None)])
        self.assertEqual(_buffs("自己的從者全體攻擊力+1。"),
            [("buff_all_ally",1,0,"all_my_followers",None)])
        self.assertEqual(_buffs("敵方從者全體攻擊力-1。"),
            [("buff_follower",-1,0,"all_opp_followers",None)])
    def test_dual_axis_single_write_merged(self):
        self.assertEqual(_buffs("此從者攻擊力+2、生命值+2。"),
            [("buff_self",2,2,"self",None)])
        self.assertEqual(_buffs("給予1個自己的從者攻擊力+2、生命值+1。"),
            [("buff_ally",2,1,"chosen_my_follower",None)])
        self.assertEqual(_buffs("給予自己的全體從者攻擊力+1、生命值+1。"),
            [("buff_all_ally",1,1,"all_my_followers",None)])
        self.assertEqual(_buffs("給予隨機1個自己的從者攻擊力+2、生命值+1。"),
            [("buff_follower",2,1,"random_my_follower",None)])
        self.assertEqual(_buffs("此從者攻擊力與生命值+2。"),
            [("buff_self",2,2,"self",None)])
    def test_random_hand_deck_single_axis(self):
        self.assertEqual(_buffs("給予隨機1個自己的從者攻擊力+2。"),
            [("buff_follower",2,0,"random_my_follower",None)])
        self.assertEqual(_buffs("給予隨機2個敵方從者攻擊力-2。"),
            [("buff_follower",-2,0,"random_opp_follower",2)])
        self.assertEqual(_buffs("給予自己手牌中的從者卡攻擊力+1。"),
            [("buff_hand_follower",1,0,None,None)])
        self.assertEqual(_buffs("給予手牌中的1張從者卡攻擊力+2。"),
            [("buff_hand_follower_single",2,0,None,None)])
        self.assertEqual(_buffs("給予自己的牌庫中的從者卡攻擊力+1。"),
            [("buff_deck_followers",1,0,None,None)])
    def test_misc_single_axis(self):
        self.assertEqual(_buffs("此從者獲得+2攻擊力。"),
            [("buff_self",2,0,"self",None)])
        self.assertEqual(_buffs("給予1個敵方從者攻擊力+2。"),
            [("buff_follower",2,0,"chosen_opp_follower",None)])
        self.assertEqual(_buffs("給予1個從者攻擊力+2。"),
            [("buff_follower",2,0,"chosen_any_follower",None)])
        self.assertEqual(_buffs("給予2個自己的從者攻擊力+1。"),
            [("buff_ally",1,0,"chosen_my_follower",2)])
        self.assertEqual(_buffs("此從者-1/-1。"),
            [("buff_self",-1,-1,"self",None)])
    def test_baseline_unchanged(self):
        self.assertEqual(
            _buffs("給予1個自己的從者+2/+1並給予1個敵方從者-1/-1。"),
            [("buff_ally",2,1,"chosen_my_follower",None),
             ("buff_follower",-1,-1,"chosen_opp_follower",None)])
        self.assertEqual(_buffs("此從者獲得+2/+2。"),
            [("buff_self",2,2,"self",None)])
        self.assertEqual(_buffs("給予自己的全體從者-1/-1。"),
            [("buff_follower",-1,-1,"all_my_followers",None)])

if __name__=="__main__":
    unittest.main()
