# -*- coding: utf-8 -*-
"""線CN255：once_per_turn 敵回合語意稽核。

查證：覆寫共 9 筆 once_per_turn。5 筆卡文明示「每個自己
的回合僅限1次」；4 筆紋章筆記簡寫「每回合1次」，其中
波搖花‧遊夜/焦灰的弒滅者‧珀德奈特紋章英文為 once on
each of your turns（GameWith https://gamewith.net/shadowverse-wb/69080），
與 sim 自己回合語意（敵回合不發動不消耗、持有者回合
開始重置，Step184）一致，不翻。瑟霏/奈茵赫倫紋章原文
未查證，維持現行待實機定版。

真 bug 在 compile：once 子句原靜默丟棄、needs_llm 亦不
標，compiled 分支無限次觸發（含敵回合誤發）。修：自己
回合版剝除並設 once_per_turn（獨立段/句號後子句以
pending 套至下一分支）；無「自己」的每回合版/敵方回合
版語意未定版，標 needs_llm+partial 不臆測。
"""
import json
import os
import sys
import types
import unittest

for _n in ("cv2", "httpx", "imagehash", "keyboard",
           "pyautogui", "mss", "pytesseract",
           "win32gui", "win32ui", "win32con"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic")
_p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
import compile_effects_llm as C  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _branches(text):
    r = C.compile_with_local_heuristic(text)
    return r, r.get("branches", [])


class TestCompileOnce(unittest.TestCase):
    def test_own_turn_clause_in_segment(self):
        for text in (
                "當自己使用法術時，每個自己的回合僅限發動1次："
                "給予敵方主戰者2點傷害。",
                "當自己使用法術時，每個自己的回合僅限1次，"
                "給予敵方主戰者2點傷害。"):
            r, b = _branches(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual(len(b), 1, text)
            self.assertEqual(b[0]["trigger"], "spell_played")
            self.assertTrue(b[0].get("once_per_turn"), text)

    def test_clause_before_trigger_attaches_to_next(self):
        for text in (
                "每個自己的回合僅限1次，當自己使用法術時，"
                "給予敵方主戰者2點傷害。",
                "入場曲：抽1張卡片。每個自己的回合僅限1次，"
                "當自己使用法術時，給予敵方主戰者2點傷害。"):
            r, b = _branches(text)
            self.assertFalse(r["needs_llm"], text)
            spell = [x for x in b if x["trigger"] == "spell_played"]
            self.assertEqual(len(spell), 1, text)
            self.assertTrue(spell[0].get("once_per_turn"), text)
            fan = [x for x in b if x["trigger"] == "fanfare"]
            for x in fan:  # 不誤套前段入場曲
                self.assertFalse(x.get("once_per_turn"), text)

    def test_ambiguous_clause_flagged_not_applied(self):
        for text in (
                "當自己使用法術時，每回合僅限1次，"
                "給予敵方主戰者2點傷害。",
                "當自己使用法術時，每個敵方回合僅限1次，"
                "給予敵方主戰者2點傷害。",
                "每回合僅限1次，當自己使用法術時，"
                "給予敵方主戰者2點傷害。"):
            r, b = _branches(text)
            self.assertTrue(r["needs_llm"], text)
            for x in b:
                self.assertFalse(x.get("once_per_turn"), text)

    def test_trailing_clause_not_silent(self):
        r, b = _branches("入場曲：抽1張卡片。每個自己的回合僅限1次。")
        self.assertTrue(r["needs_llm"])

    def test_no_clause_unchanged(self):
        r, b = _branches("當自己使用法術時，給予敵方主戰者2點傷害。")
        self.assertFalse(r["needs_llm"])
        self.assertFalse(b[0].get("once_per_turn"))


def _filler(i):
    return {"id": f"d{i}", "name": f"牌庫{i}", "type": "follower",
            "cost": 1, "atk": 1, "hp": 1, "keywords": [],
            "target": "none",
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": []}}


class TestSimEnemyTurn(unittest.TestCase):
    def test_compiled_branch_enemy_turn_no_fire_no_consume(self):
        r, b = _branches(
            "當自己使用法術時，每個自己的回合僅限1次，"
            "給予敵方主戰者2點傷害。")
        card = {"id": "cn255", "name": "CN255", "type": "follower",
                "cost": 3, "atk": 3, "hp": 3, "keywords": [],
                "target": "none",
                "effects_v2": {"target_mode": "none",
                               "keywords": [], "branches": b}}
        env = SVHeadlessEnv([], [], seed=255)
        env.hands = [[], []]
        env.decks = [[_filler(i) for i in range(20)],
                     [_filler(i) for i in range(20)]]
        env.boards = [[], []]
        env.active = 1  # 敵方回合
        env.turn = 5
        env.max_pp = [5, 5]
        env.cur_pp = [5, 5]
        env.hp = [20, 20]
        f = Follower(card, summon_sick=False)
        env.boards[0] = [f]

        def fire():
            env.execute_compiled_branches(
                f.card_data, "spell_played", owner=0,
                self_follower=f)

        fire()
        self.assertEqual(env.hp[1], 20)  # 敵回合不發動
        env.step(158)  # 敵方結束，我方回合開始（重置）
        self.assertEqual(env.active, 0)
        fire()
        self.assertEqual(env.hp[1], 18)  # 未被敵回合消耗
        fire()
        self.assertEqual(env.hp[1], 18)  # 同自己回合僅1次
        env.step(158)
        fire()
        self.assertEqual(env.hp[1], 18)  # 敵回合仍不發動
        env.step(158)
        fire()
        self.assertEqual(env.hp[1], 16)  # 下個自己回合重置


class TestOverrideInventory(unittest.TestCase):
    def test_once_override_count_locked(self):
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "effect_overrides.json")
        with open(path, encoding="utf-8-sig") as fh:
            data = json.load(fh)

        def count(o):
            if isinstance(o, dict):
                return (1 if o.get("once_per_turn") else 0) + \
                    sum(count(v) for v in o.values())
            if isinstance(o, list):
                return sum(count(v) for v in o)
            return 0

        # 線CN255 盤點：9 筆（新增/移除須重新查證敵回合語意）
        self.assertEqual(count(data), 9)


if __name__ == "__main__":
    unittest.main()
