# -*- coding: utf-8 -*-
"""Step140：[近似] metric/condition 缺件批次修復。"""
import json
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
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))

from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(name, cost=2, class_id=0, **kw):
    card = {"id": name, "name": name, "type": "follower",
            "cost": cost, "atk": 2, "hp": 2, "keywords": [],
            "class_id": class_id,
            "effects_v2": {"branches": []}}
    card.update(kw)
    return card


def _env(deck_names):
    env = SVHeadlessEnv([], [], seed=140)
    env.hands = [[], []]
    env.boards = [[], []]
    env.decks = [[_card(n) for n in deck_names],
                 [_card(f"敵{i}") for i in range(10)]]
    env.active = 0
    env.cur_pp = [10, 10]
    env.max_pp = [10, 10]
    return env


def _override(name):
    with open(os.path.join(
            ROOT, "sv_ai_v2", "effect_overrides.json"),
            encoding="utf-8") as fh:
        data = json.load(fh)
    entry = next(e for e in data["overrides"]
                 if e["names"][0] == name)
    card = _card(name, 3)
    card["effects_v2"] = entry["effects"]
    return card


class Step140Test(unittest.TestCase):
    def test_all_board_cost1_includes_opp_and_amulet(self):
        env = _env(["a", "b"])
        env.boards[1] = [Follower(_card("敵1費", 1))]
        self.assertEqual(env._metric(
            "all_other_board_original_cost_1_count", 0), 1)

    def test_hand_neutral_count(self):
        env = _env(["a", "b"])
        env.hands[0] = [_card("中立", class_id=0),
                        _card("職業", class_id=3)]
        self.assertEqual(
            env._metric("my_hand_neutral_count", 0), 1)

    def test_highlander_branches(self):
        env = _env(["a", "b", "c"])  # 無重複
        env.boards[1] = [Follower(_card("敵甲")),
                         Follower(_card("敵乙"))]
        env.hp[0] = 10
        env.execute_compiled_branches(
            _override("白燐斂"), trigger="fanfare", owner=0)
        env._cleanup_dead_followers(1)
        self.assertEqual(len(env.boards[1]), 0)

        env = _env(["a", "a", "c"])  # 有重複：只破壞指定1張
        env.boards[1] = [Follower(_card("敵甲")),
                         Follower(_card("敵乙"))]
        env.execute_compiled_branches(
            _override("白燐斂"), trigger="fanfare", owner=0,
            chosen_opp=0)
        env._cleanup_dead_followers(1)
        self.assertEqual(len(env.boards[1]), 1)


if __name__ == "__main__":
    unittest.main()
