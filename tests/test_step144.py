# -*- coding: utf-8 -*-
"""Step144：死靈術/葬送。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","pyautogui","mss","pytesseract","keyboard","win32gui","win32ui","win32con"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa: E402

def _card(name, branches=None):
    return {"id": name, "name": name, "type": "follower", "cost": 2,
            "atk": 2, "hp": 2, "keywords": [],
            "effects_v2": {"branches": branches or []}}

def _env():
    env = SVHeadlessEnv([], [], seed=144)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[_card(f"牌{i}") for i in range(10)]] * 2
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    return env

class NecroBurialTest(unittest.TestCase):
    def test_necromancy_keeps_graveyard_identities(self):
        env = _env()
        env.graveyard[0] = 5
        env.graveyard_cards[0] = [_card(f"墓{i}") for i in range(5)]
        card = _card("死靈卡", [{
            "trigger": "fanfare", "condition_type": "necromancy",
            "condition_threshold": 3,
            "actions": [{"action_type": "draw", "value": 1}]}])
        env.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(env.graveyard[0], 2)
        self.assertEqual(len(env.graveyard_cards[0]), 5)

    def test_burial_triggers_last_words(self):
        env = _env()
        fodder = _card("素材", [{
            "trigger": "last_words", "condition_type": "none",
            "actions": [{"action_type": "draw", "value": 1}]}])
        env.hands[0] = [fodder]
        card = _card("葬送卡", [{
            "trigger": "fanfare", "condition_type": "burial_rite",
            "condition_threshold": 1,
            "actions": [{"action_type": "heal", "target": "my_leader",
                         "value": 1}]}])
        env.hp[0] = 10
        env.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(env.hp[0], 11)
        self.assertEqual(len(env.hands[0]), 1)  # 謝幕曲抽1
        self.assertEqual(env.destroyed_followers[0][0]["name"], "素材")

if __name__ == "__main__":
    unittest.main()


class AvariceStep145Test(unittest.TestCase):
    def test_drawn_this_turn_and_avarice(self):
        env = _env()
        env._draw_cards(0, 2)
        self.assertEqual(env._metric("drawn_this_turn", 0), 2)
        card = _card("貪婪卡", [{
            "trigger": "fanfare", "condition_type": "avarice",
            "condition_threshold": 2,
            "actions": [{"action_type": "heal",
                         "target": "my_leader", "value": 2}]}])
        env.hp[0] = 10
        env.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(env.hp[0], 12)
