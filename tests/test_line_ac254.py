# -*- coding: utf-8 -*-
"""線AC254：PP/費用增減稽核。

爆能費用取代原費用、費用增減不平移爆能總付：增費使
有效費用（8）高於爆能值（7）時，7PP 應可打出且總付 7
（舊版 mask 擋牌、8PP 打出中途 cur_pp 先扣 8 再退 1）。
回復 PP 上限、ramp 上限 10、付費回復不足整段不發、
費用變為後增減、過量減費抵增費一併鎖定現行語意。
來源：shadowverse.gg Glossary（Enhance cost replaces
normal cost）、官方 battle 說明 PP 上限 10。
"""
import os
import sys
import types
import unittest

for _name in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
              "pytesseract", "keyboard", "win32gui", "win32ui",
              "win32con"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
_pydantic = types.ModuleType("pydantic")
_pydantic.BaseModel = object
_pydantic.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _pydantic)
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _env(cur=7, max_pp=7):
    env = SVHeadlessEnv([], [], seed=254)
    env.hands, env.decks, env.boards = [[], []], [[], []], [[], []]
    env.active, env.turn = 0, 5
    env.max_pp, env.cur_pp = [max_pp, 7], [cur, 7]
    env.hp = [20, 20]
    return env


def _card(cost=5, branches=None, **kw):
    card = {"id": "x", "name": "x", "type": 1, "cost": cost,
            "atk": 1, "hp": 1, "keywords": [], "target": "none",
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}
    card.update(kw)
    return card


_ENH = [{"trigger": "fanfare", "condition_type": "enhance",
         "condition_threshold": 7,
         "actions": [{"action_type": "draw", "value": 1}]}]


class TestEnhanceTotalPay(unittest.TestCase):
    def test_increased_cost_enhance_playable_at_tier(self):
        env = _env(cur=7)
        env.hands[0] = [_card(5, _ENH, cost_reduction=-3)]
        self.assertEqual(env._effective_cost(env.hands[0][0]), 8)
        self.assertEqual(env.get_legal_mask()[0], 1.0)
        self.assertTrue(env.step(0))
        self.assertEqual(env.cur_pp[0], 0)  # 總付爆能值 7

    def test_increased_cost_enhance_total_not_effective(self):
        env = _env(cur=8, max_pp=8)
        env.hands[0] = [_card(5, _ENH, cost_reduction=-3)]
        self.assertTrue(env.step(0))
        self.assertEqual(env.cur_pp[0], 1)

    def test_reduced_cost_enhance_total_is_tier(self):
        env = _env(cur=7)
        env.hands[0] = [_card(5, _ENH, cost_reduction=3)]
        self.assertTrue(env.step(0))
        self.assertEqual(env.cur_pp[0], 0)

    def test_below_tier_pays_effective(self):
        env = _env(cur=6, max_pp=6)
        env.hands[0] = [_card(5, _ENH)]
        self.assertTrue(env.step(0))
        self.assertEqual(env.cur_pp[0], 1)


class TestPpCapsAndCostMods(unittest.TestCase):
    def _fire(self, env, actions):
        env.execute_compiled_branches(
            _card(0, [{"trigger": "fanfare", "actions": actions}]),
            trigger="fanfare", owner=0)

    def test_restore_pp_cap_and_bonus_not_reduced(self):
        env = _env(cur=6)
        self._fire(env, [{"action_type": "restore_pp", "value": 5}])
        self.assertEqual(env.cur_pp[0], 7)
        env.cur_pp[0] = 8  # Bonus PP 超上限不反扣
        self._fire(env, [{"action_type": "restore_pp", "value": 1}])
        self.assertEqual(env.cur_pp[0], 8)

    def test_ramp_cap_10_cur_unchanged(self):
        env = _env(cur=10, max_pp=10)
        self._fire(env, [{"action_type": "ramp", "value": 1}])
        self.assertEqual((env.max_pp[0], env.cur_pp[0]), (10, 10))
        env = _env(cur=7)
        self._fire(env, [{"action_type": "ramp", "value": 1}])
        self.assertEqual((env.max_pp[0], env.cur_pp[0]), (8, 7))

    def test_paid_restore_pp_insufficient_skips_branch(self):
        env = _env(cur=1)
        self._fire(env, [{"action_type": "restore_pp", "value": -2},
                         {"action_type": "draw", "value": 1}])
        self.assertEqual(env.cur_pp[0], 1)
        self.assertEqual(len(env.hands[0]), 0)

    def test_set_cost_then_modifiers_and_excess_reduction(self):
        env = _env()
        self.assertEqual(env._effective_cost(
            _card(5, _set_cost=1, cost_reduction=-3)), 4)
        self.assertEqual(env._effective_cost(
            _card(5, _set_cost=1, cost_reduction=3)), 0)
        card = _card(2, cost_reduction=5)
        self.assertEqual(env._effective_cost(card), 0)
        card["cost_reduction"] -= 3  # 之後費用+3 被過量減費抵銷
        self.assertEqual(env._effective_cost(card), 0)


if __name__ == "__main__":
    unittest.main()
