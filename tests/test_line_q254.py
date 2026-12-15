# -*- coding: utf-8 -*-
"""線Q254：一般進化（非超進化）規則守衛。

官方依據（Cygames 官網 Battles 頁）：EP/SEP 各可使用2次；
先攻第5回合/後攻第4回合可進化，先攻第7/後攻第6可超進化；
進化+2/+2，進場當回合進化可攻擊敵方從者（不可打主戰者，
疾馳除外）。一般進化無超進化的免傷/不被破壞保護。
來源：https://shadowverse-wb.com/en/system/cardbattle/battle/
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

from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(name="卡", atk=2, hp=2, branches=None, **extra):
    card = {"id": name, "name": name, "type": "follower", "cost": 1,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}
    card.update(extra)
    return card


def _env(turn=5, active=0):
    env = SVHeadlessEnv([], [], seed=254)
    env.hands = [[], []]
    env.decks = [[_card(f"牌庫{i}") for i in range(10)],
                 [_card(f"敵牌庫{i}") for i in range(10)]]
    env.boards = [[], []]
    env.active = active
    env.turn = turn
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


class TestEvolveUnlockAndPoints(unittest.TestCase):
    def test_unlock_matrix(self):
        # (active, turn, evo合法, sevo合法)：先攻5/7、後攻4/6
        for active, turn, evo, sevo in (
                (0, 4, 0, 0), (0, 5, 1, 0), (0, 6, 1, 0), (0, 7, 1, 1),
                (1, 3, 0, 0), (1, 4, 1, 0), (1, 5, 1, 0), (1, 6, 1, 1)):
            env = _env(turn, active)
            env.boards[active] = [
                Follower(_card("甲"), summon_sick=False)]
            mask = env.get_legal_mask()
            self.assertEqual(mask[117], float(evo),
                             (active, turn, "evo"))
            self.assertEqual(mask[122], float(sevo),
                             (active, turn, "sevo"))

    def test_initial_points_both_two(self):
        env = _env()
        self.assertEqual(env.ep, [2, 2])
        self.assertEqual(env.sep, [2, 2])

    def test_evolve_costs_ep_not_sep_once_per_turn(self):
        env = _env(turn=7)
        env.boards[0] = [Follower(_card("甲"), summon_sick=False),
                         Follower(_card("乙"), summon_sick=False)]
        self.assertTrue(env.step(117))
        self.assertEqual(env.ep, [1, 2])
        self.assertEqual(env.sep, [2, 2])
        mask = env.get_legal_mask()
        # 同回合不可再耗點進化/超進化（合計1次）
        self.assertEqual(mask[118], 0.0)
        self.assertEqual(mask[123], 0.0)
        self.assertFalse(env.step(123))
        self.assertEqual(env.sep, [2, 2])

    def test_no_ep_no_evolve(self):
        env = _env()
        env.ep[0] = 0
        env.boards[0] = [Follower(_card("甲"), summon_sick=False)]
        self.assertEqual(env.get_legal_mask()[117], 0.0)
        self.assertFalse(env.step(117))
        self.assertEqual(env.ep, [0, 2])


class TestEvolveAttackRights(unittest.TestCase):
    def test_entered_then_evolve_attacks_follower_not_face(self):
        env = _env()
        f = Follower(_card("甲"), summon_sick=True)
        env.boards[0] = [f]
        env.boards[1] = [Follower(_card("敵", 3, 3),
                                  summon_sick=False)]
        self.assertTrue(env.step(117))
        self.assertEqual((f.atk, f.hp), (4, 4))
        mask = env.get_legal_mask()
        self.assertEqual(mask[127], 0.0)  # 不可打主戰者
        self.assertEqual(mask[128], 1.0)  # 可打敵從者
        self.assertTrue(env.step(128))
        self.assertEqual(f.hp, 1)  # 一般進化受戰鬥傷害，無保護
        self.assertEqual(env.boards[1], [])

    def test_already_attacked_evolve_no_reattack(self):
        env = _env()
        f = Follower(_card("甲"), summon_sick=False)
        env.boards[0] = [f]
        env.boards[1] = [Follower(_card("敵", 1, 5),
                                  summon_sick=False)]
        self.assertTrue(env.step(128))
        self.assertTrue(env.step(117))
        self.assertFalse(f.can_attack)
        self.assertEqual(env.get_legal_mask()[128], 0.0)


class TestNormalEvolveNoProtection(unittest.TestCase):
    def test_bane_kills_normal_evolved(self):
        env = _env()
        f = Follower(_card("甲", 2, 5), summon_sick=False)
        env.boards[0] = [f]
        env.boards[1] = [Follower(
            _card("必殺", 1, 1, keywords=["bane"]),
            summon_sick=False)]
        self.assertTrue(env.step(117))
        self.assertFalse(getattr(f, "immune_turn", False))
        self.assertTrue(env.step(128))
        self.assertNotIn(f, env.boards[0])

    def test_effect_evolve_free_and_point_evolve_still_open(self):
        env = _env()
        a = Follower(_card("甲"), summon_sick=True)
        b = Follower(_card("乙"), summon_sick=False)
        env.boards[0] = [a, b]
        src = _card("來源", branches=[{
            "trigger": "fanfare", "condition_type": "none",
            "actions": [{"action_type": "evolve_follower",
                         "target": "chosen_my_follower",
                         "value": 0}]}])
        env.execute_compiled_branches(
            src, trigger="fanfare", owner=0, context_follower=a)
        self.assertTrue(a.evolved)
        self.assertEqual((a.atk, a.hp), (4, 4))
        self.assertTrue(a.can_attack)
        self.assertFalse(a.can_face)
        self.assertEqual(env.ep, [2, 2])  # 效果進化不耗 EP
        # 同回合仍可耗點進化另一隻
        self.assertEqual(env.get_legal_mask()[118], 1.0)
        self.assertTrue(env.step(118))
        self.assertEqual(env.ep, [1, 2])


if __name__ == "__main__":
    unittest.main()
