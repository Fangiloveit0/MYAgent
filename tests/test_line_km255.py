# -*- coding: utf-8 -*-
"""線KM255：稽核可疑1366判讀——全屬稽核誤報/門檻，修排除條件。

Nai 本機真卡庫2000局硬異常0、可疑1366。逐類根因：
combo_delta=gain_combo效果、pp_spent=融合付費段、
leader_hp_swing=後期OTK、no_counter=clash先殺防禦者、
cards/deck_gain=生成洗回、combat_mismatch=交戰觸發/buff抵銷、
pp_gain=restore_pp、bane=抗能力破壞、same_repeat=同槽位新卡。
本測試驗證誤報情境不報、真異常仍抓。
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


def _card(cid, name, cost=2, atk=2, hp=2, branches=None, keywords=None):
    return {"card_id": cid, "name": name, "type": "follower",
            "cost": cost, "atk": atk, "hp": hp,
            "keywords": keywords or [],
            "effects_v2": {"branches": branches or [],
                           "keywords": keywords or [],
                           "target_mode": "none"}}


def _env(turn=9):
    env = SVHeadlessEnv([], [], seed=255)
    env.hands, env.decks = [[], []], [[], []]
    env.active, env.turn = 0, turn
    env.cur_pp, env.max_pp = [9, 9], [9, 9]
    env.boards = [[], []]
    return env


def _cats(env, mutate, action):
    pre = ia.snapshot(env)
    mutate(env)
    post = ia.snapshot(env)
    auditor = ia.Auditor(0, 1, ("a", "b"))
    auditor.check_transition(pre, action, post, 0, True, True)
    return [a["category"] for a in auditor.anomalies]


class TestComboAndPP(unittest.TestCase):
    def test_combo_play_plus2_gain_combo_ok(self):
        env = _env()
        cats = _cats(env, lambda e: e.combo_count.__setitem__(0, 2), 0)
        self.assertNotIn("combo_delta", cats)

    def test_combo_play_plus0_flagged(self):
        env = _env()
        cats = _cats(env, lambda e: None, 0)
        self.assertIn("combo_delta", cats)

    def test_fusion_pp_spent_ok(self):
        env = _env()
        cats = _cats(env, lambda e: e.cur_pp.__setitem__(0, 7), 166)
        self.assertNotIn("pp_spent_without_play", cats)

    def test_attack_pp_spent_flagged(self):
        env = _env()
        env.boards = [[Follower(_card(1, "甲"))],
                      [Follower(_card(2, "乙"))]]
        cats = _cats(env, lambda e: e.cur_pp.__setitem__(0, 7), 128)
        self.assertIn("pp_spent_without_play", cats)

    def test_pp_gain_restore_ok_and_huge_flagged(self):
        env = _env()
        env.cur_pp = [5, 9]
        cats = _cats(env, lambda e: e.cur_pp.__setitem__(0, 7), 117)
        self.assertNotIn("pp_gain_many", cats)
        env = _env()
        env.cur_pp = [1, 9]
        cats = _cats(env, lambda e: e.cur_pp.__setitem__(0, 9), 117)
        self.assertIn("pp_gain_many", cats)


class TestCardsAndLeaderSwing(unittest.TestCase):
    def test_cards_gain5_ok_gain7_flagged(self):
        env = _env()
        env.decks = [[{"name": "x"}] * 10, []]
        cats = _cats(env, lambda e: e.decks.__setitem__(
            0, [{"name": "x"}] * 15), 0)
        self.assertNotIn("cards_created_many", cats)
        env = _env()
        env.decks = [[{"name": "x"}] * 10, []]
        cats = _cats(env, lambda e: e.decks.__setitem__(
            0, [{"name": "x"}] * 17), 0)
        self.assertIn("cards_created_many", cats)

    def test_leader_swing_late_otk_ok_early_flagged(self):
        env = _env(turn=12)
        env.hp = [20, 20]
        cats = _cats(env, lambda e: e.hp.__setitem__(1, -2), 0)
        self.assertNotIn("leader_hp_swing", cats)
        env = _env(turn=3)
        env.hp = [20, 20]
        cats = _cats(env, lambda e: e.hp.__setitem__(1, -2), 0)
        self.assertIn("leader_hp_swing", cats)


class TestCombatExclusions(unittest.TestCase):
    def _boards(self, atk_branches=None, def_keywords=None):
        env = _env()
        atk = Follower(_card(10854120, "陽與月之薔薇‧賽蕾絲",
                             atk=3, hp=6, branches=atk_branches))
        atk.can_attack = True
        dfn = Follower(_card(2, "幽冥中尉", atk=1, hp=1,
                             keywords=def_keywords))
        env.boards = [[atk], [dfn]]
        return env, atk, dfn

    def test_clash_kill_no_counter_ok(self):
        clash = [{"trigger": "clash", "condition_type": "none",
                  "actions": [{"action_type": "dmg_follower",
                               "target": "entered_follower",
                               "value": 4}]}]
        env, atk, dfn = self._boards(atk_branches=clash)
        cats = _cats(env, lambda e: e.boards.__setitem__(1, []), 128)
        self.assertNotIn("no_counter_damage", cats)

    def test_no_clash_kill_no_counter_flagged(self):
        env, atk, dfn = self._boards()
        cats = _cats(env, lambda e: e.boards.__setitem__(1, []), 128)
        self.assertIn("no_counter_damage", cats)

    def test_combat_mismatch_buff_offset_ok(self):
        env = _env()
        atk = Follower(_card(1, "甲", atk=3, hp=6))
        atk.can_attack = True
        dfn = Follower(_card(2, "乙", atk=1, hp=5))
        env.boards = [[atk], [dfn]]

        def mutate(e):
            dfn.hp, dfn.max_hp = 4, 7  # +2/+2 buff 抵銷，實傷3
            atk.hp = 5
        cats = _cats(env, mutate, 128)
        self.assertNotIn("combat_damage_mismatch", cats)

    def test_bane_vs_cannot_be_destroyed_ok(self):
        env, atk, dfn = self._boards()
        atk.bane = True
        dfn.cannot_be_destroyed_by_effects = True
        dfn.hp = 5
        cats = _cats(env, lambda e: setattr(atk, "hp", 5), 128)
        self.assertNotIn("bane_not_kill", cats)

    def test_bane_not_kill_flagged(self):
        env, atk, dfn = self._boards()
        atk.bane = True
        dfn.hp = 5
        cats = _cats(env, lambda e: setattr(atk, "hp", 5), 128)
        self.assertIn("bane_not_kill", cats)


class TestSameActionRepeat(unittest.TestCase):
    def test_play_same_slot_repeat_ok(self):
        env = _env()
        auditor = ia.Auditor(0, 1, ("a", "b"))
        for step in range(6):
            env.combo_count[0] = step
            pre = ia.snapshot(env)
            env.combo_count[0] = step + 1
            post = ia.snapshot(env)
            auditor.check_transition(pre, 0, post, step, True, True)
        cats = [a["category"] for a in auditor.anomalies]
        self.assertNotIn("same_action_repeat", cats)

    def test_attack_same_entity_repeat_flagged(self):
        env = _env()
        atk = Follower(_card(1, "甲", atk=2, hp=9))
        atk.can_attack = True
        dfn = Follower(_card(2, "乙", atk=0, hp=9))
        env.boards = [[atk], [dfn]]
        auditor = ia.Auditor(0, 1, ("a", "b"))
        for step in range(5):
            pre = ia.snapshot(env)
            dfn.hp -= 1
            post = ia.snapshot(env)
            auditor.check_transition(pre, 128, post, step, True, True)
        cats = [a["category"] for a in auditor.anomalies]
        self.assertIn("same_action_repeat", cats)


if __name__ == "__main__":
    unittest.main()
