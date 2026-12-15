# -*- coding: utf-8 -*-
"""線G253：具名生成法術/護符身分守衛（Nai 截圖指正）。

天劍的深淵是法術，卻被生成為 1 費 1/1 從者進場。根因模式與
Step136 召喚真理相同：具名生成卡查不到身分時，_generated_card
落入 1 費 1/1 從者佔位。本守衛從 effect_overrides.json 的實際
add_to_hand 動作生成（不手寫 filter 欄位），確保不論修正落在
override、token 表或 sim 生成身分，深淵系列法術都不再變從者，
且打出後結算效果、不進場。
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

# (來源卡 id, 生成的深淵法術名)；七張皆為法術（天晶/天眼/天書
# 的 override 已標 filter_type=spell，其餘四張目前未標）。
DEPTHS = [
    (10614120, "天槍的深淵"),
    (10624120, "天劍的深淵"),
    (10634120, "天晶的深淵"),
    (10644120, "天刀的深淵"),
    (10654120, "天眼的深淵"),
    (10664120, "天書的深淵"),
    (10674120, "天斧的深淵"),
]


def _card(name="卡", cost=1, atk=2, hp=2, ctype="follower",
          branches=None, **extra):
    card = {"id": name, "name": name, "type": ctype, "cost": cost,
            "atk": atk, "hp": hp, "keywords": [],
            "target": "none",
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "is_earth_sigil": False,
                           "branches": branches or []}}
    card.update(extra)
    return card


def _env():
    env = SVHeadlessEnv([], [], seed=253)
    env.hands = [[], []]
    env.decks = [[_card(f"牌庫{i}") for i in range(20)],
                 [_card(f"敵牌庫{i}") for i in range(20)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


def _override_add_action(source_id, token_name):
    """取來源卡 override 中實際的 add_to_hand 動作（原樣）。"""
    path = os.path.join(os.path.dirname(__file__), "..",
                        "sv_ai_v2", "effect_overrides.json")
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    for entry in data["overrides"]:
        if source_id not in entry.get("card_ids", []):
            continue
        for branch in entry["effects"].get("branches", []):
            for act in branch.get("actions", []):
                if (act.get("action_type") == "add_to_hand"
                        and act.get("token_name") == token_name):
                    return dict(act)
    raise AssertionError(
        f"override 查無 {source_id} 生成 {token_name} 的動作")


def _generate(env, source_id, token_name):
    return env._generated_card(
        _override_add_action(source_id, token_name))


class TestDepthsGeneratedIdentity(unittest.TestCase):
    def test_all_depths_are_spells_not_1_1_followers(self):
        env = _env()
        for source_id, name in DEPTHS:
            with self.subTest(name=name):
                gen = _generate(env, source_id, name)
                self.assertEqual(gen["name"], name)
                self.assertEqual(
                    gen["type"], "spell",
                    f"{name} 應為法術，生成身分為 {gen['type']}")
                self.assertEqual(
                    (gen.get("atk"), gen.get("hp")), (0, 0),
                    f"{name} 法術不應有體值")
                branches = (gen.get("effects_v2") or {}).get(
                    "branches") or []
                self.assertTrue(
                    branches, f"{name} 生成後應帶本體效果分支")

    def test_generated_amulet_is_not_follower(self):
        # 護符對照組（Step136 神域的物證模式）：生成身分須為
        # 護符，打出後進護符區而非從者戰場。
        env = _env()
        gen = env._generated_card({
            "action_type": "add_to_hand", "source": "generated",
            "token_name": "神域的物證", "value": 1,
            "filter_type": "amulet"})
        self.assertEqual(gen["type"], "amulet")
        self.assertEqual((gen.get("atk"), gen.get("hp")), (0, 0))
        env.hands[0] = [gen]
        self.assertTrue(env.step(0))
        self.assertEqual(env.boards[0], [])
        self.assertEqual(len(env.amulet_entities[0]), 1)


class TestDepthsPlayResolution(unittest.TestCase):
    def test_play_eld_sword_depths_damages_not_enters(self):
        # 天劍的深淵：指定敵從者造成傷害（爆能強化時更高），
        # 打出後自己戰場不得出現同名 1/1。
        env = _env()
        gen = _generate(env, 10624120, "天劍的深淵")
        env.boards[1] = [Follower(
            _card("敵從者", atk=2, hp=10))]
        env.hands[0] = [gen]
        self.assertTrue(
            env.step(2), "指定敵方從者 0（t=2）打出應合法")
        self.assertEqual(
            [f.name for f in env.boards[0]], [],
            "法術打出後不應進場")
        self.assertLess(
            env.boards[1][0].hp, 10,
            "天劍的深淵應對指定敵從者造成傷害")

    def test_play_eld_blade_depths_face_and_heal(self):
        # 天刀的深淵（90044330 本體條目）：使用時敵主戰者
        # 1 傷、自己主戰者回復 1；打出後不進場。
        env = _env()
        gen = _generate(env, 10644120, "天刀的深淵")
        env.hp = [19, 20]
        env.hands[0] = [gen]
        self.assertTrue(env.step(0))
        self.assertEqual([f.name for f in env.boards[0]], [])
        self.assertEqual(env.hp, [20, 19])


if __name__ == "__main__":
    unittest.main()
