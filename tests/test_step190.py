# -*- coding: utf-8 -*-
"""Step190：數字類型正規化覆蓋稽核。

官方 cards.json 類型為數字（1從者/2護符/3倒數護符/
4法術）。Step174/177 已修滿場守衛與拉怪池，但手牌
計數 metric（my_hand_spell/follower/amulet_count）、
葬送條件與素材、buff_hand_follower(_single)、
buff_deck_followers、fuse 素材、已破壞護符複本召喚、
墓地回收 filter_type 仍只認字串類型，數字類型卡
被排除（計數恆 0、葬送不發動、增益落空、護符複本
被當從者召喚）。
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

from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _card(name, ctype, cost=2, atk=2, hp=2, branches=None):
    return {"id": name, "name": name, "type": ctype,
            "cost": cost, "atk": atk, "hp": hp, "keywords": [],
            "target": "none",
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}


def _env():
    env = SVHeadlessEnv([], [], seed=190)
    env.hands = [[], []]
    env.decks = [[_card(f"d{i}", 1, cost=1, atk=1, hp=1)
                  for i in range(20)],
                 [_card(f"e{i}", 1, cost=1, atk=1, hp=1)
                  for i in range(20)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 5
    env.max_pp = [5, 5]
    env.cur_pp = [5, 5]
    env.hp = [20, 20]
    return env


def _fire(env, actions, **branch_kw):
    branch = {"trigger": "fanfare", "actions": actions}
    branch.update(branch_kw)
    env.execute_compiled_branches(
        _card("來源", 4, branches=[branch]),
        trigger="fanfare", owner=0)


class TestNumericCardType(unittest.TestCase):
    def test_hand_count_metrics(self):
        env = _env()
        env.hands[0] = [_card("從", 1), _card("護", 2),
                        _card("倒", 3), _card("法", 4)]
        self.assertEqual(env._metric("my_hand_follower", 0), 1)
        self.assertEqual(env._metric("my_hand_amulet_count", 0), 2)
        self.assertEqual(env._metric("my_hand_spell", 0), 1)

    def test_burial_rite_numeric_fodder(self):
        env = _env()
        env.hands[0] = [_card("素材", 1)]
        _fire(env, [{"action_type": "draw", "value": 1}],
              condition_type="burial_rite",
              condition_threshold=1)
        # 素材被葬送進墓地、抽 1 張
        self.assertEqual(env.graveyard[0], 1)
        self.assertEqual(len(env.hands[0]), 1)
        self.assertNotEqual(env.hands[0][0]["name"], "素材")

    def test_buff_hand_and_deck_numeric(self):
        env = _env()
        env.hands[0] = [_card("手從", 1), _card("手法", 4)]
        _fire(env, [{"action_type": "buff_hand_follower",
                     "value": 2, "secondary_value": 2}])
        self.assertEqual(
            (env.hands[0][0]["atk"], env.hands[0][0]["hp"]),
            (4, 4))
        _fire(env, [{"action_type": "buff_deck_followers",
                     "value": 1, "secondary_value": 1}])
        self.assertEqual(
            (env.decks[0][0]["atk"], env.decks[0][0]["hp"]),
            (2, 2))

    def test_destroyed_amulet_copy_numeric(self):
        env = _env()
        chosen = _card("死護符", 3)
        chosen["_entered_field"] = True
        self.assertTrue(env._summon_graveyard_copy(chosen, 0))
        self.assertEqual(env.boards[0], [])
        self.assertEqual(len(env.amulet_entities[0]), 1)
        self.assertEqual(
            env.amulet_entities[0][0]["card"]["name"], "死護符")

    def test_graveyard_recovery_filter_numeric(self):
        env = _env()
        env.graveyard[0] = 1
        env.graveyard_cards[0] = [_card("墓從", 1)]
        _fire(env, [{"action_type": "add_to_hand", "value": 1,
                     "source": "graveyard",
                     "filter_type": "follower"}])
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["墓從"])


    def test_board_candidates_exclude_numeric_spell(self):
        from module_1_database import score_board_candidates
        ranked = [{"id": "a", "dist": 1.0,
                   "card": {"name": "法", "type": 4}},
                  {"id": "b", "dist": 2.0,
                   "card": {"name": "從", "type": 1}}]
        out = score_board_candidates(ranked)
        self.assertEqual([e["id"] for e in out], ["b"])


if __name__ == "__main__":
    unittest.main()
