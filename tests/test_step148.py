# -*- coding: utf-8 -*-
"""Step148：tutor/手牌牌堆 filter_keyword 強制檢查。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","pyautogui","mss","pytesseract","keyboard","win32gui","win32ui","win32con"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa: E402

def _card(name, keywords=None, v2kw=None, evokw=None, class_id=7):
    return {"id": name, "name": name, "type": "follower", "cost": 2,
            "atk": 2, "hp": 2, "keywords": keywords or [],
            "class_id": class_id,
            "effects_v2": {"keywords": v2kw or [],
                           "evo_keywords": evokw or [],
                           "branches": []}}

def _env(deck):
    env = SVHeadlessEnv([], [], seed=148)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [deck, [_card(f"敵{i}") for i in range(5)]]
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    return env

def _tutor(env):
    card = _card("檢索卡")
    card["effects_v2"]["branches"] = [{
        "trigger": "fanfare", "condition_type": "none",
        "actions": [{"action_type": "tutor", "value": 1,
                     "filter_type": "follower",
                     "filter_class_id": 7,
                     "filter_keyword": "bane"}]}]
    env.execute_compiled_branches(card, trigger="fanfare", owner=0)

class TutorKeywordTest(unittest.TestCase):
    def test_tutor_only_picks_bane(self):
        # 無必殺者費用曲線再好也不得檢索；必殺在 effects_v2.keywords
        env = _env([_card("無必殺"), _card("有必殺", v2kw=["bane"])])
        _tutor(env)
        self.assertEqual([c["name"] for c in env.hands[0]], ["有必殺"])

    def test_tutor_no_bane_no_pick(self):
        env = _env([_card("無必殺"), _card("進化才必殺", evokw=["bane"])])
        _tutor(env)
        self.assertEqual(env.hands[0], [])
        self.assertEqual(len(env.decks[0]), 2)

    def test_card_filter_keyword_sources(self):
        act = {"filter_keyword": "ward"}
        self.assertTrue(SVHeadlessEnv._card_filter_ok(
            act, _card("a", keywords=["ward"])))
        self.assertFalse(SVHeadlessEnv._card_filter_ok(
            act, _card("b", evokw=["ward"])))

if __name__ == "__main__":
    unittest.main()
