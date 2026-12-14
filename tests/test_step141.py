# -*- coding: utf-8 -*-
"""Step141：手牌進化/超進化/使用卡片觸發。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","pyautogui","mss","pytesseract","keyboard","win32gui","win32ui","win32con"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402

def _card(name, cost=5, branches=None):
    return {"id": name, "name": name, "type": "follower", "cost": cost,
            "atk": 2, "hp": 2, "keywords": [],
            "effects_v2": {"branches": branches or []}}

class HandTriggerTest(unittest.TestCase):
    def _env(self):
        env = SVHeadlessEnv([], [], seed=141)
        env.hands = [[], []]; env.boards = [[], []]
        env.decks = [[_card(f"牌{i}") for i in range(10)]] * 2
        env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
        env.ep = [2, 2]; env.sep = [2, 2]; env.turn = 8
        return env

    def test_super_evolve_reduces_hand_cost(self):
        env = self._env()
        env.boards[0] = [Follower(_card("場上"))]
        hand = _card("深淵研究家", 6, [{
            "trigger": "hand_ally_super_evolved",
            "condition_type": "none",
            "actions": [{"action_type": "cost_reduce_self",
                         "value": 3}]}])
        env.hands[0] = [hand]
        env.step(122)  # 超進化第1格
        self.assertEqual(env._effective_cost(hand), 3)

    def test_card_played_reduces_hand_cost(self):
        env = self._env()
        hand = _card("香風", 4, [{
            "trigger": "hand_card_played",
            "condition_type": "none",
            "actions": [{"action_type": "cost_reduce_self",
                         "value": 1}]}])
        env.hands[0] = [_card("打出的卡", 1), hand]
        env.step(0)  # 打出第1張手牌（action 編碼以 mask 為準時調整）
        self.assertEqual(env._effective_cost(hand), 3)

if __name__ == "__main__":
    unittest.main()
