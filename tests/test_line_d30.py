# -*- coding: utf-8 -*-
"""線D30 compile增益六輪（接D29衝突重做）。"""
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
                    a.get("filter_cost_min"), a.get("filter_evolved"))
                   for a in acts if a["action_type"].startswith("buff")]


class TestD30(unittest.TestCase):
    def test_other_all_no_double_and_all_word_order(self):
        self.assertEqual(_buffs("給予其他自己的從者全體+1/+1。"),
            (False, [("buff_all_ally", 1, 1, "all_other_my_followers", None, None)]))
        self.assertEqual(_buffs("給予其他自己的從者全體攻擊力+1。"),
            (False, [("buff_all_ally", 1, 0, "all_other_my_followers", None, None)]))
        self.assertEqual(_buffs("給予全體自己的從者+1/+1。"),
            (False, [("buff_all_ally", 1, 1, "all_my_followers", None, None)]))
        self.assertEqual(_buffs("給予全體敵方從者-1/-1。"),
            (False, [("buff_follower", -1, -1, "all_opp_followers", None, None)]))
        self.assertEqual(_buffs("給予全體自己的從者生命值+1。"),
            (False, [("buff_all_ally", 0, 1, "all_my_followers", None, None)]))

    def test_other_chosen_de(self):
        self.assertEqual(_buffs("給予1個其他的自己的從者+2/+2。"),
            (False, [("buff_follower", 2, 2, "chosen_other_my_follower", None, None)]))
        self.assertEqual(_buffs("給予1個其他的從者+2/+2。"),
            (False, [("buff_follower", 2, 2, "chosen_other_any_follower", None, None)]))
        self.assertEqual(_buffs("給予隨機1個其他的自己的從者+2/+2。"),
            (False, [("buff_follower", 2, 2, "random_other_my_follower", None, None)]))

    def test_cost_filter_before_count_and_all(self):
        self.assertEqual(_buffs("給予費用5以上的自己的從者全體+1/+1。"),
            (False, [("buff_all_ally", 1, 1, "all_my_followers", 5, None)]))
        self.assertEqual(_buffs("給予費用5以上的1個自己的從者+2/+2。"),
            (False, [("buff_ally", 2, 2, "chosen_my_follower", 5, None)]))

    def test_evolved_filter(self):
        self.assertEqual(_buffs("給予1個已進化的自己的從者+2/+2。"),
            (False, [("buff_ally", 2, 2, "chosen_my_follower", None, 1)]))
        self.assertEqual(_buffs("給予1個未進化的自己的從者+2/+2。"),
            (False, [("buff_ally", 2, 2, "chosen_my_follower", None, 0)]))
        self.assertEqual(_buffs("給予1個已進化的敵方從者-2/-2。"),
            (False, [("buff_follower", -2, -2, "chosen_opp_follower", None, 1)]))
        self.assertEqual(_buffs("給予已進化的自己的從者全體+1/+1。"),
            (False, [("buff_all_ally", 1, 1, "all_my_followers", None, 1)]))
        self.assertEqual(_buffs("給予未進化的自己的從者全體攻擊力+1。"),
            (False, [("buff_all_ally", 1, 0, "all_my_followers", None, 0)]))
        self.assertEqual(_buffs("給予1個已進化的自己的從者攻擊力+2。"),
            (False, [("buff_ally", 2, 0, "chosen_my_follower", None, 1)]))

    def test_no_carrier_needs_llm(self):
        for text in ("給予敵方的其他從者全體-1/-1。",
                     "給予1個自己的護符攻擊力+1。",
                     "給予敵方主戰者攻擊力+1。"):
            needs, buffs = _buffs(text)
            self.assertTrue(needs, text)
            self.assertEqual(buffs, [], text)
        needs, _ = _buffs("給予1個其他敵方從者-2/-2。")
        self.assertTrue(needs)


if __name__ == "__main__":
    unittest.main()
