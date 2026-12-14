# -*- coding: utf-8 -*-
"""線A23：compile 捨棄句式二輪。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa

def _disc(text):
    r = C(text, "測試")
    acts = [a for b in r["branches"] for a in b["actions"]
            if a["action_type"] == "discard_hand"]
    return r, acts

class TestA23(unittest.TestCase):
    def test_word_order(self):
        for t in ("入場曲 捨棄手牌中1張卡片，抽1張牌。",
                  "入場曲 將1張手牌捨棄，抽1張牌。",
                  "入場曲 將手牌中1張卡片捨棄。"):
            r, acts = _disc(t)
            self.assertEqual(len(acts), 1, t)
            self.assertFalse(r["needs_llm"], t)

    def test_random_and_opp_type(self):
        _, acts = _disc("入場曲 隨機捨棄1張法術卡。")
        self.assertTrue(acts[0].get("random_choice"))
        self.assertEqual(acts[0].get("filter_type"), "spell")
        _, acts = _disc("入場曲 使敵方隨機捨棄1張法術卡。")
        self.assertEqual(acts[0].get("target"), "opp_leader")
        self.assertTrue(acts[0].get("random_choice"))

    def test_both_and_cost_and_all_type(self):
        _, acts = _disc("入場曲 雙方隨機捨棄1張手牌。")
        self.assertEqual(acts[0].get("target"), "both_players")
        _, acts = _disc("入場曲 捨棄1張費用為3的手牌。")
        self.assertEqual(acts[0].get("filter_cost"), 3)
        _, acts = _disc("入場曲 捨棄1張費用3以上的法術卡。")
        self.assertEqual(acts[0].get("filter_cost_min"), 3)
        self.assertEqual(acts[0].get("filter_type"), "spell")
        _, acts = _disc("入場曲 捨棄所有法術卡。")
        self.assertEqual((acts[0]["value"], acts[0].get("filter_type")),
                         (9, "spell"))

    def test_repeat_and_or_type(self):
        _, acts = _disc("入場曲 捨棄1張手牌，再捨棄1張手牌。")
        self.assertEqual(len(acts), 2)
        r, acts = _disc("入場曲 捨棄1張護符卡或法術卡。")
        self.assertTrue(r["needs_llm"])
        self.assertEqual(acts, [])

if __name__ == "__main__":
    unittest.main()
