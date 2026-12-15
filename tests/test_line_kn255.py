# -*- coding: utf-8 -*-
"""線KN255：稽核殘留58判讀——琳庫露超進化加10張入牌堆誤報。

Nai 真卡庫重跑2000局硬異常0、可疑58全 cards_created_many，
動作122/123（超進化）牌庫+手牌淨增恰10。根因：步履《愚者》
‧琳庫露（10534110）官方超進化效果「增加10張同名到牌堆」
（override source 官網原文逐張核對；既有 test_line_d2 已驗
add_to_deck 10），非 sim bug。修稽核器：快照帶進化/超進化
分支合法加牌量，淨增門檻扣除；超量仍抓。
"""
import os
import sys
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic")
_p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)

import invariant_audit as ia  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402

LHYNKAL = {
    "card_id": 10534110, "name": "步履《愚者》‧琳庫露",
    "type": "follower", "cost": 4, "class_id": 6,
    "atk": 3, "hp": 3, "keywords": ["rush"],
    "effects_v2": {"branches": [{
        "trigger": "super_evolve", "condition_type": "none",
        "actions": [{"action_type": "add_to_deck",
                     "token_name": "步履《愚者》‧琳庫露",
                     "value": 10}]}],
        "keywords": ["rush"], "target_mode": "none"}}


def _env():
    env = SVHeadlessEnv([], [], seed=255)
    env.hands, env.decks = [[], []], [[], []]
    env.active, env.turn = 0, 9
    env.cur_pp, env.max_pp = [9, 9], [9, 9]
    env.ep, env.sep = [2, 2], [2, 2]
    env.boards = [[Follower(dict(LHYNKAL))], []]
    return env


def _cats(env, mutate, action):
    pre = ia.snapshot(env)
    mutate(env)
    post = ia.snapshot(env)
    auditor = ia.Auditor(0, 1, ("a", "b"))
    auditor.check_transition(pre, action, post, 0, True, True)
    return [a["category"] for a in auditor.anomalies]


class TestSuperEvolveDeckGain(unittest.TestCase):
    def test_real_super_evolve_adds_10_no_anomaly(self):
        env = _env()
        pre = ia.snapshot(env)
        ok = env.step(122)
        self.assertTrue(ok)
        self.assertEqual(len(env.decks[0]), 10)
        post = ia.snapshot(env)
        auditor = ia.Auditor(0, 1, ("a", "b"))
        auditor.check_transition(pre, 122, post, 0, True, True)
        cats = [a["category"] for a in auditor.anomalies]
        self.assertNotIn("cards_created_many", cats)
        self.assertNotIn("deck_gain_many", cats)

    def test_gain_beyond_allowance_flagged(self):
        env = _env()
        cats = _cats(env, lambda e: e.decks.__setitem__(
            0, [{"name": "x"}] * 17), 122)
        self.assertIn("cards_created_many", cats)

    def test_plain_evolve_gain10_flagged(self):
        # 超進化分支不應在一般進化（117）放行
        env = _env()
        cats = _cats(env, lambda e: e.decks.__setitem__(
            0, [{"name": "x"}] * 10), 117)
        self.assertIn("cards_created_many", cats)

    def test_other_follower_super_evolve_gain10_flagged(self):
        env = _env()
        env.boards[0].append(Follower({
            "card_id": 1, "name": "甲", "type": "follower",
            "cost": 2, "atk": 2, "hp": 2, "keywords": [],
            "effects_v2": {"branches": [], "keywords": [],
                           "target_mode": "none"}}))
        cats = _cats(env, lambda e: e.decks.__setitem__(
            0, [{"name": "x"}] * 10), 123)
        self.assertIn("cards_created_many", cats)


if __name__ == "__main__":
    unittest.main()
