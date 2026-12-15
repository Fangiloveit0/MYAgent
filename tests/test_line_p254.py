# -*- coding: utf-8 -*-
"""線P254：超進化保護邊界（Nai 定版＋官方規則交叉核對）。

自己回合（每個自己回合，非僅超進化當回合）受到傷害變0、
不被能力破壞；攻擊敵從者不受反擊傷害、必殺不破壞。
對手回合無保護；消失（banish）非破壞，不擋。
來源：GameWith Super-Evolution Guide、shadowverse.gg Glossary。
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
sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "sv_ai_v2"))

from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(name="卡", atk=2, hp=2, branches=None):
    return {"id": name, "name": name, "type": "follower",
            "cost": 1, "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}


def _br(atype, target, val=0):
    return {"trigger": "fanfare", "condition_type": "none",
            "actions": [{"action_type": atype, "target": target,
                         "value": val, "secondary_value": 0,
                         "keyword": ""}]}


def _env(active=0):
    env = SVHeadlessEnv([], [], seed=254)
    env.hands = [[], []]
    env.decks = [[_card(f"d{i}") for i in range(10)],
                 [_card(f"e{i}") for i in range(10)]]
    env.boards = [[], []]
    env.active = active
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


def _super(name="S", atk=5, hp=5):
    f = Follower(_card(name, atk, hp), summon_sick=False)
    f.evolved = f.super_evolved = True
    f.super_traits_active = True
    return f


class TestSuperEvolveProtection(unittest.TestCase):
    def test_attack_bane_big_defender_no_damage(self):
        env = _env()
        atk = _super()
        dfn = Follower(_card("D", 9, 3), summon_sick=False)
        dfn.bane = True
        env.boards = [[atk], [dfn]]
        self.assertTrue(env.step(128))  # 攻擊敵從者1
        self.assertEqual(atk.hp, 5)
        self.assertIn(atk, env.boards[0])
        self.assertEqual(env.hp[1], 19)  # 追擊1傷

    def test_effect_destroy_and_damage_blocked_own_turn(self):
        for atype, target, val in (
                ("destroy_opp_follower", "chosen_opp_follower", 0),
                ("destroy_opp_follower", "all_opp_followers", 0),
                ("destroy_opp_follower", "random_opp_follower", 0),
                ("dmg_all_opp", "all_opp_followers", 99)):
            env = _env()
            f = _super()
            env.boards = [[f], []]
            env.execute_compiled_branches(
                _card("X", branches=[_br(atype, target, val)]),
                trigger="fanfare", owner=1, chosen_opp=0)
            self.assertEqual(f.hp, 5, atype + target)
            self.assertIn(f, env.boards[0])

    def test_no_protection_on_opp_turn(self):
        env = _env(active=1)
        f = _super()
        env.boards = [[f], []]
        env.execute_compiled_branches(
            _card("X", branches=[_br(
                "destroy_opp_follower", "chosen_opp_follower")]),
            trigger="fanfare", owner=1, chosen_opp=0)
        self.assertNotIn(f, env.boards[0])

    def test_banish_not_blocked(self):
        # 消失非破壞：超進化保護不擋（官方「不被能力破壞」）
        env = _env()
        f = _super()
        env.boards = [[f], []]
        env.execute_compiled_branches(
            _card("X", branches=[_br(
                "banish_follower", "chosen_opp_follower")]),
            trigger="fanfare", owner=1, chosen_opp=0)
        self.assertNotIn(f, env.boards[0])

    def test_silence_then_super_evolve_immune_encoding(self):
        # 先沉默後超進化：特性生效，回合刷新 immune_turn 不誤清
        env = _env()
        f = _super()
        f.silenced = True
        env.boards = [[f], []]
        self.assertTrue(env._is_invincible(0, f))
        env.active = 1
        self.assertTrue(env.step(158))  # 對手回合結束→我方回合
        self.assertTrue(f.immune_turn)


if __name__ == "__main__":
    unittest.main()
