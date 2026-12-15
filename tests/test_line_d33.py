# -*- coding: utf-8 -*-
"""線D33 compile增益八輪。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import _extract_actions  # noqa


def _buffs(text):
    acts, needs = _extract_actions(text)
    return needs, [(a["action_type"], a.get("value"),
                    a.get("secondary_value"), a.get("target"),
                    a.get("duration"), a.get("target_count"),
                    a.get("filter_keyword"))
                   for a in acts if a["action_type"].startswith("buff")]


class TestD33(unittest.TestCase):
    def test_hand_deck_without_card_suffix(self):
        self.assertEqual(_buffs("給予自己的手牌中的從者全體+1/+1。"),
            (False, [("buff_hand_follower", 1, 1, None, None, None, None)]))
        self.assertEqual(_buffs("自己的手牌中的從者全體獲得+1/+1。"),
            (False, [("buff_hand_follower", 1, 1, None, None, None, None)]))
        self.assertEqual(_buffs("給予牌庫中的從者全體+1/+1。"),
            (False, [("buff_deck_followers", 1, 1, None, None, None, None)]))
        self.assertEqual(_buffs("給予自己的手牌中的從者攻擊力+1。"),
            (False, [("buff_hand_follower", 1, 0, None, None, None, None)]))

    def test_all_variants_side(self):
        self.assertEqual(_buffs("給予其他從者全體+1/+1。"),
            (False, [("buff_follower", 1, 1, "all_other_followers",
                      None, None, None)]))
        self.assertEqual(_buffs("給予其他從者全體攻擊力+1。"),
            (False, [("buff_follower", 1, 0, "all_other_followers",
                      None, None, None)]))
        self.assertEqual(_buffs("給予雙方的從者全體+1/+1。"),
            (False, [("buff_follower", 1, 1, "all_followers",
                      None, None, None)]))
        self.assertEqual(_buffs("給予雙方的從者全體攻擊力+1。"),
            (False, [("buff_follower", 1, 0, "all_followers",
                      None, None, None)]))
        self.assertEqual(_buffs("給予敵方的所有從者-1/-1。"),
            (False, [("buff_follower", -1, -1, "all_opp_followers",
                      None, None, None)]))
        self.assertEqual(_buffs("敵方的所有從者攻擊力-1。"),
            (False, [("buff_follower", -1, 0, "all_opp_followers",
                      None, None, None)]))

    def test_random_give_word_order(self):
        self.assertEqual(_buffs("隨機給予1個自己的從者+2/+2。"),
            (False, [("buff_follower", 2, 2, "random_my_follower",
                      None, None, None)]))
        self.assertEqual(_buffs("隨機給予2個自己的從者+1/+1。"),
            (False, [("buff_follower", 1, 1, "random_my_follower",
                      None, 2, None)]))
        self.assertEqual(_buffs("隨機給予1個敵方從者攻擊力-2。"),
            (False, [("buff_follower", -2, 0, "random_opp_follower",
                      None, None, None)]))

    def test_he_dual_and_any_and_kw_order(self):
        self.assertEqual(_buffs("給予自己的從者全體攻擊力和生命值+1。"),
            (False, [("buff_all_ally", 1, 1, "all_my_followers",
                      None, None, None)]))
        self.assertEqual(_buffs("給予任一從者+2/+2。"),
            (False, [("buff_follower", 2, 2, "chosen_any_follower",
                      None, None, None)]))
        self.assertEqual(_buffs("給予任意1個從者攻擊力+2。"),
            (False, [("buff_follower", 2, 0, "chosen_any_follower",
                      None, None, None)]))
        self.assertEqual(_buffs("給予1個自己的具有【守護】的從者+2/+2。"),
            (False, [("buff_ally", 2, 2, "chosen_my_follower",
                      None, None, "ward")]))

    def test_duration_and_no_carrier(self):
        self.assertEqual(
            _buffs("給予1個自己的從者+2/+2直到自己的回合結束。"),
            (False, [("buff_ally", 2, 2, "chosen_my_follower",
                      "until_end_of_turn", None, None)]))
        self.assertEqual(
            _buffs("給予自己的從者全體+1/+1直到下個敵方回合結束。"),
            (False, [("buff_all_ally", 1, 1, "all_my_followers",
                      "until_opp_end_of_turn", None, None)]))
        for text in ("給予1個自己的從者等同於其攻擊力的生命值。",
                     "給予自己的從者全體等同於場上從者數量的攻擊力。",
                     "給予1個自己的從者+X/+X。"):
            needs, buffs = _buffs(text)
            self.assertTrue(needs, text)
            self.assertEqual(buffs, [], text)


if __name__ == "__main__":
    unittest.main()
