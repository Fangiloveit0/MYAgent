# -*- coding: utf-8 -*-
"""線A254：loot 等生成法術本體條目（森林的奧祕/閃耀的金幣/
黃金之杯/黃金之靴/黃金短劍/黃金首飾）。

此前六張皆無本體 override 條目，生成後效果分支為空；
本線補 identity{type:spell,cost} 與本體 effects，生成身分
由 Step253 通用機制套用，此處鎖條目本身與打出結算。
"""
import copy
import json
import os
import sys
import types
import unittest

for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic")
_p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from effect_overrides import find_override, load_overrides  # noqa: E402

EXPECTED = {
    "森林的奧祕": 0, "閃耀的金幣": 0, "黃金之杯": 1,
    "黃金之靴": 1, "黃金短劍": 1, "黃金首飾": 1,
}


def _entry(name):
    entry = find_override({"name": name}, load_overrides())
    assert entry is not None, name
    return entry


def _card(name):
    entry = _entry(name)
    ident = entry["identity"]
    return {"id": name, "name": name, "type": ident["type"],
            "cost": ident["cost"], "atk": 0, "hp": 0, "keywords": [],
            "target": "none",
            "effects_v2": copy.deepcopy(entry["effects"])}


def _env():
    env = SVHeadlessEnv([], [], seed=254)
    env.hands = [[], []]
    env.boards = [[], []]
    env.decks = [[{"id": f"牌庫{i}", "name": f"牌庫{i}", "type": "follower",
                   "cost": 1, "atk": 1, "hp": 1, "keywords": [],
                   "effects_v2": {"target_mode": "none", "keywords": [],
                                  "branches": []}}
                  for i in range(20)],
                 []]
    env.active = 0
    env.turn = 7
    env.cur_pp = [10, 10]
    env.max_pp = [10, 10]
    env.hp = [20, 20]
    return env


def _follower(name="從者", atk=2, hp=3):
    return Follower({"id": name, "name": name, "type": "follower",
                     "cost": 2, "atk": atk, "hp": hp, "keywords": [],
                     "effects_v2": {"target_mode": "none", "keywords": [],
                                    "branches": []}})


class TestEntries(unittest.TestCase):
    def test_identity_and_branches(self):
        for name, cost in EXPECTED.items():
            with self.subTest(name=name):
                entry = _entry(name)
                # JT255B 補齊森林的奧祕 identity 全欄位
                expect = ({"type": "spell", "cost": 0, "atk": 0,
                           "hp": 0, "tribes": [], "class_id": 1}
                          if name == "森林的奧祕" else
                          {"type": "spell", "cost": cost})
                self.assertEqual(entry["identity"], expect)
                self.assertTrue(entry["effects"]["branches"])
                self.assertTrue(entry["source"])


class TestPlay(unittest.TestCase):
    def test_forest_heals_one_not_board(self):
        env = _env()
        env.hp[0] = 18
        env.hands[0] = [_card("森林的奧祕")]
        self.assertTrue(env.step(0))
        self.assertEqual(env.hp[0], 19)
        self.assertEqual(env.boards[0], [])

    def test_coin_choose_one_not_board(self):
        env = _env()
        enemy = _follower("敵從者", 2, 3)
        env.boards[1] = [enemy]
        deck_before = len(env.decks[0])
        env.hands[0] = [_card("閃耀的金幣")]
        self.assertTrue(env.step(0))
        drew = deck_before - len(env.decks[0])
        damaged = 3 - enemy.hp
        # 二選一：抽1 或 隨機敵從者2傷，恰一項發生
        self.assertIn((drew, damaged), [(1, 0), (0, 2)])
        self.assertEqual(env.boards[0], [])

    def test_goblet_heals_two_not_board(self):
        env = _env()
        env.hp[0] = 18
        env.hands[0] = [_card("黃金之杯")]
        self.assertTrue(env.step(0))
        self.assertEqual(env.hp[0], 20)
        self.assertEqual(env.boards[0], [])

    def test_boots_buff_rush(self):
        env = _env()
        ally = _follower()
        env.boards[0] = [ally]
        env.hands[0] = [_card("黃金之靴")]
        self.assertTrue(env.step(8))  # 手牌0 指定我方場上0
        self.assertEqual((ally.atk, ally.hp), (3, 3))
        self.assertTrue(ally.can_attack)

    def test_blade_one_damage_not_board(self):
        env = _env()
        enemy = _follower("敵從者", 2, 3)
        env.boards[1] = [enemy]
        env.hands[0] = [_card("黃金短劍")]
        self.assertTrue(env.step(2))  # 手牌0 指定敵方場上0
        self.assertEqual((3 - enemy.hp) + (20 - env.hp[1]), 1)
        self.assertEqual(env.boards[0], [])

    def test_necklace_buff_ward(self):
        env = _env()
        ally = _follower()
        env.boards[0] = [ally]
        env.hands[0] = [_card("黃金首飾")]
        self.assertTrue(env.step(8))
        self.assertEqual((ally.atk, ally.hp), (2, 4))
        self.assertTrue(ally.ward)


if __name__ == "__main__":
    unittest.main()
