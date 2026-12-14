# -*- coding: utf-8 -*-
"""Step137：土之印護符實體化（官方土之印說明，與證據同型合併）。

官方：土之印護符進場數量1、舊土之印護符消失合計、佔一格；
土之印+N 無護符時召喚大地之魔片使其數量為N；歸零破壞；
不能被能力破壞、不能被對手能力指定。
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
_pydantic.Field = lambda *args, **kwargs: None
sys.modules.setdefault("pydantic", _pydantic)
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _act(action_type, value=0, **extra):
    act = {"action_type": action_type, "value": value,
           "secondary_value": 0, "keyword": "", "target": ""}
    act.update(extra)
    return act


def _branch(trigger, actions, **extra):
    br = {"trigger": trigger, "condition_type": "none",
          "condition_threshold": 0, "actions": actions}
    br.update(extra)
    return br


def _card(name="卡", cost=1, atk=2, hp=2, ctype="follower",
          branches=None, **extra):
    card = {"id": name, "name": name, "type": ctype, "cost": cost,
            "atk": atk, "hp": hp, "keywords": [], "target": "none",
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "is_earth_sigil": False,
                           "branches": branches or []}}
    card.update(extra)
    return card


def _sigil(name="魔女的鍊金釜", branches=None):
    card = _card(name, cost=2, atk=0, hp=0, ctype="amulet",
                 branches=branches, tribes=[8])
    card["effects_v2"]["is_earth_sigil"] = True
    return card


def _env():
    env = SVHeadlessEnv([], [], seed=137)
    env.hands = [[], []]
    env.decks = [[_card(f"牌庫{i}") for i in range(20)],
                 [_card(f"敵牌庫{i}") for i in range(20)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


class EarthSigilTest(unittest.TestCase):
    def test_gain_summons_magic_sediment_entity(self):
        env = _env()
        env._adjust_earth_sigils(0, 3)
        entities = env._earth_sigil_entities(0)
        self.assertEqual(len(entities), 1)
        self.assertEqual(entities[0]["card"]["name"], "大地之魔片")
        self.assertEqual(env.earth_sigils[0], 3)
        self.assertEqual(env._board_slots_used(0), 1)
        self.assertEqual(env.amulet_count[0], 1)

    def test_new_sigil_amulet_banishes_old_and_sums(self):
        env = _env()
        env._adjust_earth_sigils(0, 3)
        env._enter_amulet_entity(0, _sigil())
        entities = env._earth_sigil_entities(0)
        self.assertEqual(len(entities), 1)
        self.assertEqual(entities[0]["card"]["name"], "魔女的鍊金釜")
        self.assertEqual(env.earth_sigils[0], 4)
        self.assertEqual(env._board_slots_used(0), 1)
        self.assertEqual(env.graveyard[0], 0)  # 消失不進墓地

    def test_earth_rite_consume_to_zero_destroys(self):
        env = _env()
        env._adjust_earth_sigils(0, 2)
        card = _card("土秘法術", ctype="spell", branches=[
            _branch("fanfare", [_act("draw", 1)],
                    condition_type="earth_rite",
                    condition_threshold=2)])
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0)
        self.assertEqual(env.earth_sigils[0], 0)
        self.assertEqual(env._earth_sigil_entities(0), [])
        self.assertEqual(env.graveyard[0], 0)  # 破壞進墓地
        self.assertEqual(len(env.hands[0]), 1)

    def test_destroy_amulet_cannot_destroy_sigil(self):
        env = _env()
        env._adjust_earth_sigils(0, 2)
        card = _card("拆護符", ctype="spell", branches=[
            _branch("fanfare", [_act(
                "destroy_amulet", 1,
                target="all_my_followers")])])
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0)
        self.assertEqual(env.earth_sigils[0], 2)
        self.assertEqual(len(env._earth_sigil_entities(0)), 1)

    def test_full_board_gain_no_phantom(self):
        env = _env()
        env.boards[0] = [Follower(_card(f"從者{i}"))
                         for i in range(5)]
        env._adjust_earth_sigils(0, 2)
        self.assertEqual(env.earth_sigils[0], 0)
        self.assertEqual(env._earth_sigil_entities(0), [])

    def test_full_board_sigil_play_legal_with_old_sigil(self):
        env = _env()
        env._adjust_earth_sigils(0, 1)
        env.boards[0] = [Follower(_card(f"從者{i}"))
                         for i in range(4)]
        env.hands[0] = [_sigil()]
        mask = env.get_legal_mask()
        self.assertTrue(any(mask[i] > 0 for i in range(160)))

    def test_amulet_count_is_entities_not_stack(self):
        env = _env()
        env._adjust_earth_sigils(0, 5)
        self.assertEqual(
            env._metric("my_amulet_count", 0), 1)
        self.assertEqual(env._metric("earth_sigils", 0), 5)


if __name__ == "__main__":
    unittest.main()
