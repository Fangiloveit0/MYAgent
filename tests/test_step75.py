# -*- coding: utf-8 -*-
"""Step75：進化/超進化效果核對回歸測試。

官方規則依據：雙方2EP+2SEP、先攻T5/T7後攻T4/T6解鎖、
耗點進化/超進化每回合合計1次、超進化同時觸發進化時、
超進化者控制者回合免傷且不被能力破壞、攻擊破壞敵從者
給主戰者1傷、效果進化不觸發進化時。
執行：python3 tests/test_step75.py（在 step75/ 目錄下）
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

from compile_effects_llm import (  # noqa: E402
    compile_card_rule_based, compile_with_local_heuristic as C)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(name="卡", atk=2, hp=2, branches=None, **extra):
    card = {"id": name, "name": name, "type": "follower", "cost": 1,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}
    card.update(extra)
    return card


def _br(trigger, atype, value, **extra):
    br = {"trigger": trigger, "condition_type": "none",
          "condition_threshold": 0,
          "actions": [{"action_type": atype, "value": value,
                       "secondary_value": 0, "keyword": "",
                       "target": extra.pop("target", "")}]}
    br.update(extra)
    return br


def _env(turn=7):
    env = SVHeadlessEnv([], [], seed=75)
    env.hands = [[], []]
    env.decks = [[_card(f"牌庫{i}") for i in range(10)],
                 [_card(f"敵牌庫{i}") for i in range(10)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = turn
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


class TestCompilerEvo(unittest.TestCase):
    def test_evo_keywords_kept(self):
        c = compile_card_rule_based({
            "name": "甲", "type": "follower",
            "skill_text": "【入場曲】抽1張牌。",
            "evo_skill_text": "【守護】【必殺】"})
        self.assertEqual(c["keywords"], [])
        self.assertEqual(sorted(c["evo_keywords"]), ["bane", "ward"])

    def test_evo_lastwords_evolved_only(self):
        c = compile_card_rule_based({
            "name": "甲", "type": "follower",
            "skill_text": "【謝幕曲】抽1張牌。",
            "evo_skill_text": "【謝幕曲】抽2張牌。"})
        lw = [b for b in c["branches"] if b["trigger"] == "last_words"]
        self.assertEqual(len(lw), 2)
        self.assertFalse(lw[0].get("evolved_only"))
        self.assertTrue(lw[1].get("evolved_only"))

    def test_target_mode_not_polluted_by_evolve(self):
        c = C("【進化時】給予1個敵方從者3點傷害。")
        self.assertEqual(c["target_mode"], "none")
        c2 = C("【入場曲】給予1個敵方從者3點傷害。")
        self.assertEqual(c2["target_mode"], "opp_follower")

    def test_buff_all_other_phrasing(self):
        c = C("【超進化時】使自己戰場上全部的其他從者卡+2/+2。")
        acts = c["branches"][0]["actions"]
        self.assertEqual(acts[0]["action_type"], "buff_all_ally")
        self.assertEqual(acts[0]["target"], "all_other_my_followers")

    def test_keyword_leak(self):
        c = C("【進化時】此從者獲得+2/+2與【守護】。")
        self.assertNotIn("ward", c["keywords"])
        c2 = C("【進化時】守護。")
        self.assertNotIn("ward", c2["keywords"])

    def test_choose_group_offset(self):
        c = compile_card_rule_based({
            "name": "甲", "type": "follower",
            "skill_text": "【進化時】選擇1項：抽1張牌；回復自己主戰者2點生命。",
            "evo_skill_text": "【超進化時】選擇1項：抽1張牌；回復自己主戰者2點生命。"})
        groups = {b["choose_group"] for b in c["branches"]}
        self.assertEqual(len(groups), 2)

    def test_cannot_evolve_flag(self):
        c = C("此從者不能進化。")
        self.assertTrue(c["cannot_evolve"])

    def test_super_state_split(self):
        c = C("【入場曲】若此從者處於超進化狀態，則抽1張牌。")
        self.assertEqual(c["branches"][0]["condition_metric"],
                         "self_super_evolved")


class TestSimulatorEvo(unittest.TestCase):
    def test_once_per_turn(self):
        env = _env()
        env.boards[0] = [Follower(_card("a"), summon_sick=False),
                         Follower(_card("b"), summon_sick=False)]
        self.assertTrue(env.step(117))
        self.assertFalse(env.step(118))   # 第二次進化
        self.assertFalse(env.step(123))   # 同回合超進化
        self.assertEqual(env.ep[0], 1)
        self.assertEqual(env.sep[0], 2)

    def test_evolved_cannot_super_evolve(self):
        env = _env()
        f = Follower(_card("a"), summon_sick=False)
        f.evolved = True
        env.boards[0] = [f]
        self.assertEqual(env.get_legal_mask()[122], 0)
        self.assertFalse(env.step(122))
        self.assertEqual((f.atk, f.hp), (2, 2))

    def test_super_evolve_triggers_both(self):
        env = _env()
        card = _card("a", branches=[
            _br("evolve", "dmg_face", 2),
            _br("super_evolve", "dmg_face", 3)])
        env.boards[0] = [Follower(card, summon_sick=False)]
        self.assertTrue(env.step(122))
        self.assertEqual(env.hp[1], 15)

    def test_evolve_applies_evo_keywords(self):
        env = _env(turn=5)
        card = _card("a")
        card["effects_v2"]["evo_keywords"] = ["ward", "bane"]
        f = Follower(card, summon_sick=False)
        self.assertFalse(f.ward)
        env.boards[0] = [f]
        self.assertTrue(env.step(117))
        self.assertTrue(f.ward and f.bane)
        self.assertEqual((f.atk, f.hp), (4, 4))

    def test_invincible_own_turn_every_turn(self):
        env = _env()
        f = Follower(_card("a", atk=5, hp=5), summon_sick=False)
        f.evolved = f.super_evolved = True
        env.boards[0] = [f]
        # 自己回合：免傷
        self.assertEqual(env._damage_follower(0, f, 3), 0)
        self.assertEqual(f.hp, 5)
        # 對手回合：不免傷
        env.active = 1
        self.assertEqual(env._damage_follower(0, f, 3), 3)
        self.assertEqual(f.hp, 2)
        # 沉默後自己回合也不免
        env.active = 0
        f.silenced = True
        self.assertEqual(env._damage_follower(0, f, 1), 1)

    def test_sevo_kill_face_damage_later_turn(self):
        env = _env()
        atk = Follower(_card("a", atk=5, hp=5), summon_sick=False)
        atk.evolved = atk.super_evolved = True
        atk.immune_turn = False  # 非超進化當回合
        env.boards[0] = [atk]
        env.boards[1] = [Follower(_card("b", atk=1, hp=1),
                                  summon_sick=False)]
        self.assertTrue(env.step(127 + 0 * 6 + 1))
        self.assertEqual(env.hp[1], 19)

    def test_evolved_only_lastwords(self):
        env = _env()
        card = _card("a", branches=[
            _br("last_words", "draw", 1),
            _br("last_words", "draw", 2, evolved_only=True)])
        f = Follower(card, summon_sick=False)
        env.boards[0] = [f]
        f.hp = 0
        env._cleanup_dead_followers(0)
        self.assertEqual(len(env.hands[0]), 1)  # 未進化只抽1
        env2 = _env()
        f2 = Follower(card, summon_sick=False)
        f2.evolved = True
        env2.boards[0] = [f2]
        f2.hp = 0
        env2._cleanup_dead_followers(0)
        self.assertEqual(len(env2.hands[0]), 2)  # 已進化只抽2

    def test_cannot_evolve_mask(self):
        env = _env()
        card = _card("a")
        card["effects_v2"]["cannot_evolve"] = True
        env.boards[0] = [Follower(card, summon_sick=False)]
        mask = env.get_legal_mask()
        self.assertEqual((mask[117], mask[122]), (0, 0))

    def test_clone_evolved_this_turn(self):
        env = _env()
        env.boards[0] = [Follower(_card("a"), summon_sick=False)]
        env.step(117)
        cl = env.clone()
        self.assertTrue(cl.evolved_this_turn[0])
        self.assertEqual(cl.get_legal_mask()[122], 0)


if __name__ == "__main__":
    unittest.main()
