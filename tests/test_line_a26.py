# -*- coding: utf-8 -*-
"""線A26 compile增益句式三輪。"""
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
             a.get("target"),a.get("target_count"),a.get("side"),
             a.get("filter_class_id")) for a in acts
            if a["action_type"].startswith("buff")]

class TestA26(unittest.TestCase):
    def test_all_word_order_no_duplicate(self):
        self.assertEqual(_buffs("給予自己的全部從者+1/+1。"),
            [("buff_all_ally",1,1,"all_my_followers",None,None,None)])
        self.assertEqual(_buffs("給予所有自己的從者攻擊力+1。"),
            [("buff_all_ally",1,0,"all_my_followers",None,None,None)])
        self.assertEqual(_buffs("給予我方全部從者攻擊力+1。"),
            [("buff_all_ally",1,0,"all_my_followers",None,None,None)])
        self.assertEqual(_buffs("給予敵方全部從者-1/-1。"),
            [("buff_follower",-1,-1,"all_opp_followers",None,None,None)])
        self.assertEqual(_buffs("給予敵方的全體從者攻擊力-1。"),
            [("buff_follower",-1,0,"all_opp_followers",None,None,None)])
        self.assertEqual(_buffs("給予雙方從者全體+1/+1。"),
            [("buff_follower",1,1,"all_followers",None,None,None)])
        self.assertEqual(_buffs("給予雙方從者全體攻擊力+1。"),
            [("buff_follower",1,0,"all_followers",None,None,None)])
        # 敵方全體單軸原另生 all_followers 重複一筆
        self.assertEqual(_buffs("使敵方全體從者攻擊力-1、生命值-1。"),
            [("buff_follower",-1,-1,"all_opp_followers",None,None,None)])
    def test_hand_deck_all_and_side(self):
        self.assertEqual(_buffs("給予自己手牌中的全部從者卡+1/+1。"),
            [("buff_hand_follower",1,1,None,None,None,None)])
        self.assertEqual(_buffs("給予自己的手牌從者卡+1/+1。"),
            [("buff_hand_follower",1,1,None,None,None,None)])
        self.assertEqual(_buffs("給予牌庫中的所有從者卡攻擊力+1。"),
            [("buff_deck_followers",1,0,None,None,None,None)])
        self.assertEqual(_buffs("給予敵方手牌中的從者卡-1/-1。"),
            [("buff_hand_follower",-1,-1,None,None,"opp",None)])
        self.assertEqual(_buffs("給予敵方牌庫中的從者卡-1/-1。"),
            [("buff_deck_followers",-1,-1,None,None,"opp",None)])
    def test_class_limited(self):
        self.assertEqual(_buffs("給予自己的夜魔從者全體+1/+1。"),
            [("buff_all_ally",1,1,"all_my_followers",None,None,5)])
        self.assertEqual(_buffs("給予自己的夜魔從者全體攻擊力+1。"),
            [("buff_all_ally",1,0,"all_my_followers",None,None,5)])
        self.assertEqual(_buffs("給予1個自己的夜魔從者+1/+1。"),
            [("buff_ally",1,1,"chosen_my_follower",None,None,5)])
        self.assertEqual(_buffs("給予1個自己的夜魔從者攻擊力+1。"),
            [("buff_ally",1,0,"chosen_my_follower",None,None,5)])
    def test_self_alongside_and_multi_dual_axis(self):
        self.assertEqual(
            sorted(_buffs("此從者+1/+1，給予1個自己的從者+2/+2。")),
            sorted([("buff_self",1,1,"self",None,None,None),
                    ("buff_ally",2,2,"chosen_my_follower",None,None,None)]))
        self.assertEqual(
            sorted(_buffs("此從者-1/-1，給予1個自己的從者+2/+2。")),
            sorted([("buff_self",-1,-1,"self",None,None,None),
                    ("buff_ally",2,2,"chosen_my_follower",None,None,None)]))
        self.assertEqual(_buffs("給予2個自己的從者攻擊力+1、生命值+1。"),
            [("buff_ally",1,1,"chosen_my_follower",2,None,None)])
        self.assertEqual(_buffs("給予2個敵方從者攻擊力-1、生命值-1。"),
            [("buff_follower",-1,-1,"chosen_opp_follower",2,None,None)])
    def test_baseline_unchanged(self):
        self.assertEqual(_buffs("此從者獲得+2/+2。"),
            [("buff_self",2,2,"self",None,None,None)])
        self.assertEqual(_buffs("給予全部從者+1/+1。"),
            [("buff_follower",1,1,"all_followers",None,None,None)])
        self.assertEqual(
            _buffs("給予1個自己的從者+2/+1並給予1個敵方從者-1/-1。"),
            [("buff_ally",2,1,"chosen_my_follower",None,None,None),
             ("buff_follower",-1,-1,"chosen_opp_follower",None,None,None)])

if __name__=="__main__":
    unittest.main()
