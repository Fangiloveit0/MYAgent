# -*- coding: utf-8 -*-
"""線AU254 X成長/變量效果 compile 稽核。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import _extract_actions  # noqa

def one(text):
    acts, need = _extract_actions(text)
    assert len(acts) == 1, (text, acts)
    return acts[0], need

class TestAU254(unittest.TestCase):
    def test_buff_targets(self):
        cases = (
            ("獲得+X/+X。X為自己手牌數量", "buff_self", "self"),
            ("使自己的全體從者獲得+X/+X。X為自己手牌數量",
             "buff_all_ally", "all_my_followers"),
            ("使自己的1個從者獲得+X/+X。X為自己手牌數量",
             "buff_ally", "chosen_my_follower"),
            ("使1個敵方從者獲得-X/-X。X為自己手牌數量",
             "buff_follower", "chosen_opp_follower"))
        for text, atype, tgt in cases:
            a, need = one(text)
            self.assertEqual((a["action_type"], a["target"]), (atype, tgt), text)
            self.assertEqual(a["value_source"], "my_hand_count", text)
            self.assertEqual(a["secondary_source"], "my_hand_count", text)
            self.assertFalse(need, text)

    def test_mixed_axes(self):
        a, need = one("獲得+X/+1。X為自己手牌數量")
        self.assertEqual((a["value"], a["secondary_value"]), (1, 1))
        self.assertEqual(a["value_source"], "my_hand_count")
        self.assertNotIn("secondary_source", a)
        self.assertFalse(need)
        a, need = one("獲得+1/+X。X為自己手牌數量")
        self.assertNotIn("value_source", a)
        self.assertEqual(a["secondary_source"], "my_hand_count")
        self.assertFalse(need)

    def test_offset_and_multiplier(self):
        a, need = one("給予敵方主戰者X點傷害。X為自己手牌數量+2")
        self.assertEqual((a["base_value"], a["value"]), (2, 1))
        self.assertFalse(need)
        a, need = one("給予敵方主戰者X點傷害。X為自己手牌數量-1")
        self.assertEqual(a["base_value"], -1)
        self.assertFalse(need)
        a, need = one("獲得+X/+X。X為自己手牌數量+1")
        self.assertEqual((a["base_value"], a["secondary_base_value"]), (1, 1))
        self.assertFalse(need)
        a, need = one("給予敵方主戰者X點傷害。X為自己手牌數量乘以2")
        self.assertEqual(a["value"], 2)
        self.assertFalse(need)

    def test_fullwidth_and_heal_random(self):
        a, need = one("獲得＋X／＋X。Ｘ為自己手牌數量")
        self.assertEqual(a["action_type"], "buff_self")
        self.assertFalse(need)
        a, need = one("回復自己的主戰者X點生命。X為自己手牌數量")
        self.assertEqual((a["action_type"], a["target"]),
                         ("heal", "my_leader"))
        self.assertFalse(need)
        a, need = one("給予隨機X個敵方從者1點傷害。X為自己手牌數量")
        self.assertEqual(a["target"], "random_opp_follower")
        self.assertEqual(a["target_count_source"], "my_hand_count")
        self.assertFalse(need)
        a, need = one("破壞X個隨機敵方從者。X為自己手牌數量")
        self.assertEqual(a["target"], "random_opp_follower")
        self.assertFalse(need)

    def test_unresolved_x_needs_llm(self):
        for text in ("費用-X。X為自己手牌數量",
                     "獲得X個土之印。X為自己手牌數量",
                     "獲得+X/+X"):
            acts, need = _extract_actions(text)
            self.assertTrue(need, text)

if __name__ == "__main__":
    unittest.main()
