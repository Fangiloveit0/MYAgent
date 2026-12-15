# -*- coding: utf-8 -*-
"""線KL255：對局不變量稽核器。

Nai 2026-12-15 要求建立更快發現 bug 的方法，不靠他看回放
（月兔妖連續攻擊不受反擊即回放發現）。稽核器大量對局每步
快照比對；本測試驗證它抓得到該型異常，且正常對局不誤報硬異常。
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


def _card(cid, name, cost=2, atk=2, hp=2, branches=None):
    return {"card_id": cid, "name": name, "type": "follower",
            "cost": cost, "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"branches": branches or [],
                           "keywords": [], "target_mode": "none"}}


def _env_with_boards():
    env = SVHeadlessEnv([], [], seed=255)
    env.hands, env.decks = [[], []], [[], []]
    env.active, env.turn = 0, 9
    env.cur_pp, env.max_pp = [9, 9], [9, 9]
    rabbit = Follower(_card(10962120, "奇蹟的月兔妖", 2, 2, 1))
    rabbit.can_attack = True
    knight = Follower(_card(1, "鐵甲騎士", 3, 3, 5))
    env.boards = [[rabbit], [knight]]
    return env, rabbit, knight


class TestAuditorCatchesReplayBug(unittest.TestCase):
    def test_no_counter_damage_flagged(self):
        # 月兔妖2/1打鐵甲騎士3/5，血未減 = 可疑無反擊
        env, rabbit, knight = _env_with_boards()
        pre = ia.snapshot(env)
        knight.hp = 3  # 模擬 bug 結算：只扣防禦者
        post = ia.snapshot(env)
        auditor = ia.Auditor(0, 1, ("a", "b"))
        auditor.check_transition(pre, 128, post, 84, True, True)
        cats = [a["category"] for a in auditor.anomalies]
        self.assertIn("no_counter_damage", cats)

    def test_attack_over_count_flagged(self):
        env, rabbit, knight = _env_with_boards()
        auditor = ia.Auditor(0, 1, ("a", "b"))
        for step in range(3):
            pre = ia.snapshot(env)
            knight.hp -= 2
            post = ia.snapshot(env)
            auditor.check_transition(pre, 128, post, step, True, True)
        cats = [a["category"] for a in auditor.anomalies]
        self.assertIn("attack_over_count", cats)

    def test_engage_repeat_nonrepeatable_flagged(self):
        env, rabbit, knight = _env_with_boards()
        rabbit.acted_this_turn = True
        pre = ia.snapshot(env)
        post = ia.snapshot(env)
        auditor = ia.Auditor(0, 1, ("a", "b"))
        auditor.check_transition(pre, 160, post, 0, True, True)
        cats = [a["category"] for a in auditor.anomalies]
        self.assertIn("engage_repeat_nonrepeatable", cats)

    def test_normal_combat_no_hard_anomaly(self):
        env, rabbit, knight = _env_with_boards()
        pre = ia.snapshot(env)
        self.assertTrue(env.step(128))
        post = ia.snapshot(env)
        auditor = ia.Auditor(0, 1, ("a", "b"))
        auditor.check_transition(pre, 128, post, 0, True, True)
        hard = [a for a in auditor.anomalies
                if a["severity"] == "hard"]
        self.assertEqual(hard, [])
        # 2/1 打 3/5 應同歸於盡離場、騎士剩 3 血
        self.assertEqual(env.boards[0], [])
        self.assertEqual(env.boards[1][0].hp, 3)


class TestAuditRun(unittest.TestCase):
    def test_synthetic_decks_14(self):
        decks = ia.load_synthetic_decks()
        self.assertEqual(len(decks), 14)
        for name, cards in decks:
            self.assertGreaterEqual(len(cards), 40, name)

    def test_small_run_no_hard(self):
        report = ia.run_audit(games=30, seed=255, policy="random",
                              decks_mode="synthetic")
        self.assertEqual(report["finished"], 30)
        self.assertEqual(report["hard_count"], 0,
                         report["hard_by_category"])


if __name__ == "__main__":
    unittest.main()
