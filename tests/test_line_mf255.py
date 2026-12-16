# -*- coding: utf-8 -*-
"""MF255：大遊戲世界自身 1 費計入同費條件。

官方日文「自分が他のカードをプレイしたとき、場にそれ以外の
元のコストXのカードがあるなら」：「それ以外」指被打出卡以外，
大遊戲世界自身（1 費）在場，打出原 1 費卡倒數 -1。
Nai 2026-12-16 截圖：倒數 2，打出原 1 費降費至 0 的
馬納歷亞魔彈後倒數未降（舊 sim 排除執行中卡）。
"""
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
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(name, cost=1, type="follower", atk=1, hp=1, **extra):
    card = {"id": name, "name": name, "type": type, "cost": cost,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": []}}
    card.update(extra)
    return card


def _env_with_world(countdown=2):
    env = SVHeadlessEnv([], [], seed=255)
    env.hands = [[], []]
    env.decks = [[_card("牌庫%d" % i) for i in range(20)],
                 [_card("敵牌庫%d" % i) for i in range(20)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 4
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    path = os.path.join(os.path.dirname(__file__), "..",
                        "sv_ai_v2", "effect_overrides.json")
    with open(path, encoding="utf-8") as f:
        entry = [e for e in json.load(f)["overrides"]
                 if e["card_ids"] == [10503210]][0]
    world = {"id": 10503210, "name": "大遊戲世界", "type": "amulet",
             "cost": 1, "atk": 0, "hp": 0, "keywords": [],
             "effects_v2": entry["effects"]}
    env.hands[0] = [world]
    assert env.step(0)
    assert len(env.amulet_entities[0]) == 1
    env.amulet_entities[0][0]["countdown"] = countdown
    return env


class TestGreatWorldSelfCounts(unittest.TestCase):
    def test_screenshot_reduced_one_cost_spell(self):
        # 截圖局面：倒數2、場上無其他1費卡，打出原1費降費0法術。
        env = _env_with_world(2)
        env.boards[0] = [Follower(
            _card("馬納歷亞記錄者", cost=3, atk=5, hp=4),
            summon_sick=False)]
        env.boards[1] = [Follower(_card("幽冥中尉", cost=2, atk=2),
                                  summon_sick=False)]
        bullet = _card("馬納歷亞魔彈", cost=1, type="spell",
                       atk=0, hp=0, cost_reduction=1)
        env.hands[0] = [bullet]
        self.assertTrue(env.step(0))
        self.assertEqual(env.amulet_entities[0][0]["countdown"], 1)

    def test_one_cost_follower_counts_world(self):
        env = _env_with_world(5)
        env.hands[0] = [_card("一費從者", cost=1)]
        self.assertTrue(env.step(0))
        self.assertEqual(env.amulet_entities[0][0]["countdown"], 4)

    def test_one_cost_amulet_counts_world_not_itself(self):
        env = _env_with_world(5)
        env.hands[0] = [_card("一費護符", cost=1, type="amulet",
                               atk=0, hp=0)]
        self.assertTrue(env.step(0))
        world = [e for e in env.amulet_entities[0]
                 if e["card"]["name"] == "大遊戲世界"][0]
        self.assertEqual(world["countdown"], 4)

    def test_no_same_cost_no_decrement(self):
        # 打出2費、場上只有大遊戲世界1費：不倒數（打出卡不自計）。
        env = _env_with_world(5)
        env.hands[0] = [_card("二費從者", cost=2, atk=2, hp=2)]
        self.assertTrue(env.step(0))
        self.assertEqual(env.amulet_entities[0][0]["countdown"], 5)


if __name__ == "__main__":
    unittest.main()
