# -*- coding: utf-8 -*-
"""線Y254：土印/證據合併、消耗、策動與生成稽核。

缺漏：具名大地之魔片/理想鄉‧尼坎赫亞在生成入手與召喚
兩路徑落入 1費1/1 從者佔位（僅神域的物證有特例）。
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
_pydantic.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _pydantic)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _env():
    env = SVHeadlessEnv([], [], seed=254)
    env.hands = [[], []]
    env.decks = [[{"name": f"牌{i}", "type": "follower",
                   "cost": 1, "atk": 1, "hp": 1, "keywords": [],
                   "effects_v2": {"branches": []}}
                  for i in range(20)],
                 [{"name": f"敵牌{i}", "type": "follower",
                   "cost": 1, "atk": 1, "hp": 1, "keywords": [],
                   "effects_v2": {"branches": []}}
                  for i in range(20)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


def _cast(env, act):
    card = {"name": "法術", "type": "spell", "cost": 1,
            "atk": 0, "hp": 0, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": [{
                               "trigger": "fanfare",
                               "condition_type": "none",
                               "actions": [act]}]}}
    env.execute_compiled_branches(card, trigger="fanfare", owner=0)


class TestGeneratedIdentity(unittest.TestCase):
    def test_generated_sediment_is_sigil_amulet(self):
        env = _env()
        card = env._generated_card(
            {"token_name": "大地之魔片", "value": 1})
        self.assertEqual(card["type"], "amulet")
        self.assertEqual((card["atk"], card["hp"]), (0, 0))
        self.assertEqual(card["tribes"], [8])
        self.assertTrue(card["effects_v2"]["is_earth_sigil"])

    def test_generated_nacreheim_is_evidence_amulet(self):
        env = _env()
        card = env._generated_card(
            {"token_name": "理想鄉‧尼坎赫亞", "value": 1})
        self.assertEqual(card["type"], "amulet")
        self.assertEqual(card["tribes"], [21])
        triggers = [b["trigger"] for b in
                    card["effects_v2"]["branches"]]
        self.assertEqual(triggers, ["banished", "act"])


class TestSummonMerge(unittest.TestCase):
    def test_summon_sediment_merges_not_follower(self):
        env = _env()
        env._adjust_earth_sigils(0, 2)
        _cast(env, {"action_type": "summon_follower", "value": 1,
                    "secondary_value": 0,
                    "token_name": "大地之魔片"})
        self.assertEqual(env.boards[0], [])
        self.assertEqual(len(env.amulet_entities[0]), 1)
        self.assertEqual(env.earth_sigils[0], 3)

    def test_summon_nacreheim_merges_evidence(self):
        env = _env()
        _cast(env, {"action_type": "summon_follower", "value": 1,
                    "secondary_value": 0,
                    "token_name": "神域的物證"})
        env._adjust_evidence(0, 1)
        self.assertEqual(env.evidence_count[0], 2)
        _cast(env, {"action_type": "summon_follower", "value": 1,
                    "secondary_value": 0,
                    "token_name": "理想鄉‧尼坎赫亞"})
        self.assertEqual(env.boards[0], [])
        self.assertEqual(len(env.amulet_entities[0]), 1)
        self.assertEqual(
            env.amulet_entities[0][0]["card"]["name"],
            "理想鄉‧尼坎赫亞")
        self.assertEqual(env.evidence_count[0], 3)


class TestConsumeEngage(unittest.TestCase):
    def test_earth_sigil_gain_full_board_no_ghost(self):
        env = _env()
        from module_2_simulator import Follower
        env.boards[0] = [Follower(
            {"name": f"f{i}", "type": "follower", "cost": 1,
             "atk": 1, "hp": 1, "keywords": [],
             "effects_v2": {"branches": []}}) for i in range(5)]
        env._adjust_earth_sigils(0, 2)
        self.assertEqual(env.earth_sigils[0], 0)
        self.assertEqual(env.amulet_entities[0], [])

    def test_evidence_engage_consumes_and_destroys_at_zero(self):
        env = _env()
        _cast(env, {"action_type": "summon_follower", "value": 1,
                    "secondary_value": 0,
                    "token_name": "神域的物證"})
        card = env.amulet_entities[0][0]["card"]
        env.pending_act[0] = [card]
        hand_before = len(env.hands[0])
        done = env._try_act(card, owner=0, manual=True)
        self.assertGreaterEqual(done, 1)
        self.assertEqual(env.evidence_count[0], 0)
        self.assertEqual(env.amulet_entities[0], [])
        self.assertGreater(len(env.hands[0]), hand_before)


if __name__ == "__main__":
    unittest.main()
