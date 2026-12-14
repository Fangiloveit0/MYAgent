# -*- coding: utf-8 -*-
"""Step142：魔力增幅稽核修正。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","pyautogui","mss","pytesseract","keyboard","win32gui","win32ui","win32con"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa: E402

def _card(name, cost=3, typ="follower", branches=None):
    return {"id": name, "name": name, "type": typ, "cost": cost,
            "atk": 2, "hp": 2, "keywords": [],
            "effects_v2": {"branches": branches or []}}

class SpellboostTest(unittest.TestCase):
    def test_only_spellboost_cards_accumulate(self):
        env = SVHeadlessEnv([], [], seed=142)
        env.hands = [[], []]; env.boards = [[], []]
        env.decks = [[_card(f"牌{i}") for i in range(10)]] * 2
        env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
        env.turn = 5
        sb = _card("門檻卡", 5, branches=[{
            "trigger": "fanfare", "condition_type": "spellboost",
            "condition_threshold": 2,
            "actions": [{"action_type": "draw", "value": 1}]}])
        plain = _card("普通卡", 3)
        spell = _card("法術", 1, "spell", [{
            "trigger": "fanfare", "condition_type": "none",
            "actions": [{"action_type": "draw", "value": 1}]}])
        env.hands[0] = [spell, sb, plain]
        env.step(0)
        by_name = {c["name"]: c for c in env.hands[0]}
        self.assertEqual(by_name["門檻卡"]["spellboost_count"], 1)
        self.assertEqual(env._effective_cost(by_name["門檻卡"]), 5)  # 門檻型不自動減費
        self.assertNotIn("spellboost_count", by_name["普通卡"])
        # 法術抽到的卡不在手牌時不吃這次增幅
        drawn = [c for c in env.hands[0]
                 if c["name"] not in ("門檻卡", "普通卡")]
        self.assertTrue(all(
            "spellboost_count" not in c for c in drawn))

    def test_zone_change_resets_spellboost(self):
        card = _card("門檻卡", 5)
        card["spellboost_count"] = 3
        reset = SVHeadlessEnv._reset_cost_mods(card)
        self.assertNotIn("spellboost_count", reset)

if __name__ == "__main__":
    unittest.main()
