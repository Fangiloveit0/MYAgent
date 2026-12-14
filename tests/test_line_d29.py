# -*- coding: utf-8 -*-
"""線D29 compile增益五輪。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import _extract_actions  # noqa


def _buffs(text):
    acts, _ = _extract_actions(text)
    return [(a["action_type"], a.get("value"), a.get("secondary_value"),
             a.get("target"), a.get("target_count"), a.get("side"),
             a.get("filter_class_id"), a.get("filter_cost_max"),
             a.get("filter_keyword"), a.get("filter_atk_max"))
            for a in acts if a["action_type"].startswith("buff")]


class TestD29(unittest.TestCase):
    def test_hand_deck_both_single_class_cost(self):
        self.assertEqual(_buffs("給予雙方手牌中的從者卡+1/+1。"),
            [("buff_hand_follower", 1, 1, None, None, None, None, None, None, None),
             ("buff_hand_follower", 1, 1, None, None, "opp", None, None, None, None)])
        self.assertEqual(_buffs("給予雙方牌庫中的從者卡攻擊力+1。"),
            [("buff_deck_followers", 1, 0, None, None, None, None, None, None, None),
             ("buff_deck_followers", 1, 0, None, None, "opp", None, None, None, None)])
        self.assertEqual(_buffs("給予1張自己手牌中的從者卡攻擊力+2。"),
            [("buff_hand_follower_single", 2, 0, None, None, None, None, None, None, None)])
        self.assertEqual(_buffs("給予指定1張敵方手牌中的從者卡-1/-1。"),
            [("buff_hand_follower_single", -1, -1, None, None, "opp", None, None, None, None)])
        self.assertEqual(_buffs("給予自己手牌中的夜魔從者卡+1/+1。"),
            [("buff_hand_follower", 1, 1, None, None, None, 5, None, None, None)])
        self.assertEqual(_buffs("給予自己手牌中費用3以下的從者卡+1/+1。"),
            [("buff_hand_follower", 1, 1, None, None, None, None, 3, None, None)])
        self.assertEqual(_buffs("給予牌庫中的夜魔從者卡攻擊力+1。"),
            [("buff_deck_followers", 1, 0, None, None, None, 5, None, None, None)])

    def test_all_word_order_and_enemy_class(self):
        self.assertEqual(_buffs("給予我方的全體從者+1/+1。"),
            [("buff_all_ally", 1, 1, "all_my_followers", None, None, None, None, None, None)])
        self.assertEqual(_buffs("給予我方全體的從者攻擊力+1。"),
            [("buff_all_ally", 1, 0, "all_my_followers", None, None, None, None, None, None)])
        self.assertEqual(_buffs("給予敵方的從者全體-1/-1。"),
            [("buff_follower", -1, -1, "all_opp_followers", None, None, None, None, None, None)])
        self.assertEqual(_buffs("給予敵方全體的從者攻擊力-1。"),
            [("buff_follower", -1, 0, "all_opp_followers", None, None, None, None, None, None)])
        self.assertEqual(_buffs("給予敵方全體夜魔從者-1/-1。"),
            [("buff_follower", -1, -1, "all_opp_followers", None, None, 5, None, None, None)])
        self.assertEqual(_buffs("給予1個敵方夜魔從者-2/-2。"),
            [("buff_follower", -2, -2, "chosen_opp_follower", None, None, 5, None, None, None)])
        self.assertEqual(_buffs("給予1個我方的從者+2/+2。"),
            [("buff_ally", 2, 2, "chosen_my_follower", None, None, None, None, None, None)])
        self.assertEqual(_buffs("給予2個我方的從者+1/+1。"),
            [("buff_ally", 1, 1, "chosen_my_follower", 2, None, None, None, None, None)])

    def test_keyword_stat_filter_no_spurious_gain(self):
        for text, exp in (
            ("給予1個具有【守護】的自己的從者+2/+2。",
             ("buff_ally", 2, 2, "chosen_my_follower", None, None, None, None, "ward", None)),
            ("給予1個具有【守護】的敵方從者-2/-2。",
             ("buff_follower", -2, -2, "chosen_opp_follower", None, None, None, None, "ward", None)),
            ("給予1個具有【守護】的從者+2/+2。",
             ("buff_follower", 2, 2, "chosen_any_follower", None, None, None, None, "ward", None)),
            ("給予具有【守護】的敵方全體從者-1/-1。",
             ("buff_follower", -1, -1, "all_opp_followers", None, None, None, None, "ward", None)),
            ("給予1個攻擊力3以下的自己的從者+2/+2。",
             ("buff_ally", 2, 2, "chosen_my_follower", None, None, None, None, None, 3)),
            ("給予攻擊力3以下的敵方全體從者-1/-1。",
             ("buff_follower", -1, -1, "all_opp_followers", None, None, None, None, None, 3)),
        ):
            acts, _ = _extract_actions(text)
            self.assertEqual(_buffs(text), [exp], text)
            self.assertFalse(any(a["action_type"] == "gain_keyword"
                                 for a in acts), text)

    def test_zero_axis_and_self_card(self):
        self.assertEqual(_buffs("給予自己的全體從者0/+1。"),
            [("buff_all_ally", 0, 1, "all_my_followers", None, None, None, None, None, None)])
        self.assertEqual(_buffs("給予敵方全體從者0/-1。"),
            [("buff_follower", 0, -1, "all_opp_followers", None, None, None, None, None, None)])
        self.assertEqual(_buffs("給予1個敵方從者0/-2。"),
            [("buff_follower", 0, -2, "chosen_opp_follower", None, None, None, None, None, None)])
        self.assertEqual(_buffs("給予手牌中的從者卡0/+1。"),
            [("buff_hand_follower", 0, 1, None, None, None, None, None, None, None)])
        self.assertEqual(_buffs("這張卡攻擊力+2。"),
            [("buff_self", 2, 0, "self", None, None, None, None, None, None)])

    def test_single_axis_alongside_dual(self):
        self.assertEqual(sorted(_buffs("此從者攻擊力+2，給予自己的全體從者+1/+1。")),
            sorted([("buff_self", 2, 0, "self", None, None, None, None, None, None),
                    ("buff_all_ally", 1, 1, "all_my_followers", None, None, None, None, None, None)]))
        self.assertEqual(sorted(_buffs("給予1個自己的從者+2/+2，給予1個敵方從者攻擊力-2。")),
            sorted([("buff_ally", 2, 2, "chosen_my_follower", None, None, None, None, None, None),
                    ("buff_follower", -2, 0, "chosen_opp_follower", None, None, None, None, None, None)]))
        self.assertEqual(sorted(_buffs("給予自己的全體從者+1/+1，給予敵方全體從者攻擊力-1。")),
            sorted([("buff_all_ally", 1, 1, "all_my_followers", None, None, None, None, None, None),
                    ("buff_follower", -1, 0, "all_opp_followers", None, None, None, None, None, None)]))
        self.assertEqual(_buffs("給予自己的全體從者攻擊力+1、生命值+1。"),
            [("buff_all_ally", 1, 1, "all_my_followers", None, None, None, None, None, None)])
        self.assertEqual(_buffs("給予手牌中的從者卡攻擊力+1。"),
            [("buff_hand_follower", 1, 0, None, None, None, None, None, None, None)])


if __name__ == "__main__":
    unittest.main()
