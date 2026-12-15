# -*- coding: utf-8 -*-
"""線C253：_generated_card 通用具名生成卡身分。

覆寫條目 identity（type/cost/atk/hp）+ effects 通用套用；
無 identity 但動作明示 filter_type 時套用覆寫 effects；
皆無維持佔位並標 generated_identity_unknown，不臆測。
"""
import json
import os
import sys
import tempfile
import types
import unittest

for _name in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
_p = types.ModuleType("pydantic")
_p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

import module_2_simulator as sim  # noqa: E402
from effect_overrides import (  # noqa: E402
    find_override_by_name, load_overrides)
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _env():
    env = SVHeadlessEnv([], [], seed=253)
    env.hands = [[], []]
    env.decks = [[], []]
    env.boards = [[], []]
    env.active = 0
    env.turn = 5
    env.cur_pp = [10, 10]
    env.max_pp = [10, 10]
    return env


class TestGeneratedIdentity(unittest.TestCase):
    def test_identity_spell_not_follower_placeholder(self):
        entry = {
            "card_ids": [90024330], "names": ["測試深淵法術"],
            "source": "test", "mode": "replace",
            "identity": {"type": "spell", "cost": 0,
                         "atk": 0, "hp": 0, "class_id": 2},
            "effects": {
                "target_mode": "opp_follower", "keywords": [],
                "branches": [{
                    "trigger": "fanfare",
                    "condition_type": "none",
                    "actions": [{
                        "action_type": "dmg_follower",
                        "target": "chosen_opp_follower",
                        "value": 1}]}]}}
        orig = sim.find_override_by_name
        sim.find_override_by_name = (
            lambda n: entry if n == "測試深淵法術" else None)
        try:
            gen = _env()._generated_card({
                "action_type": "add_to_hand", "source": "generated",
                "token_name": "測試深淵法術", "value": 1})
        finally:
            sim.find_override_by_name = orig
        self.assertEqual(gen["type"], "spell")
        self.assertEqual(gen["cost"], 0)
        self.assertEqual((gen["atk"], gen["hp"]), (0, 0))
        self.assertEqual(gen["card_id"], 90024330)
        self.assertEqual(gen["target"], "opp_follower")
        self.assertTrue(gen["effects_v2"]["branches"])
        self.assertNotIn("generated_identity_unknown", gen)

    def test_explicit_spell_uses_override_effects(self):
        # 天晶的深淵：動作明示 spell/6費，舊版 effects 為空。
        gen = _env()._generated_card({
            "action_type": "add_to_hand", "filter_cost": 6,
            "filter_type": "spell", "generated_cost": 6,
            "token_name": "天晶的深淵", "value": 1})
        self.assertEqual(gen["type"], "spell")
        self.assertEqual((gen["atk"], gen["hp"]), (0, 0))
        self.assertTrue(gen["effects_v2"]["branches"])

    def test_unknown_named_card_flagged_not_guessed(self):
        gen = _env()._generated_card({
            "action_type": "add_to_hand", "source": "generated",
            "token_name": "不存在的生成卡XYZ", "value": 1})
        self.assertTrue(gen["generated_identity_unknown"])
        self.assertEqual(gen["effects_v2"]["branches"], [])

    def test_special_cases_unchanged(self):
        env = _env()
        truth = env._generated_card({
            "action_type": "add_to_hand", "source": "generated",
            "token_name": "召喚真理", "value": 1})
        self.assertEqual((truth["type"], truth["cost"]),
                         ("spell", 2))
        self.assertNotIn("generated_identity_unknown", truth)
        ev = env._generated_card({
            "action_type": "add_to_hand", "source": "generated",
            "token_name": "神域的物證", "value": 1,
            "filter_type": "amulet"})
        self.assertEqual(ev["type"], "amulet")
        self.assertEqual(ev["tribes"], [21])

    def test_same_name_copy_unchanged(self):
        src = {"name": "同名法術", "type": "spell", "cost": 1,
               "atk": 0, "hp": 0, "keywords": [],
               "effects_v2": {"target_mode": "none",
                              "keywords": [],
                              "branches": [{
                                  "trigger": "fanfare",
                                  "condition_type": "none",
                                  "actions": []}]}}
        gen = _env()._generated_card(
            {"action_type": "add_to_hand", "source": "generated",
             "token_name": "同名法術", "value": 1}, src)
        self.assertEqual(gen["type"], "spell")
        self.assertNotIn("generated_identity_unknown", gen)

    def test_find_by_name_and_identity_validation(self):
        hit = find_override_by_name("天書的深淵")
        self.assertIsNotNone(hit)
        self.assertIs(hit, find_override_by_name("天書的深淵"))
        self.assertIsNone(find_override_by_name("不存在的卡XYZ"))
        bad = {"overrides": [{
            "names": ["壞卡"], "source": "test",
            "identity": {"type": "spell", "cost": "1"},
            "effects": {"branches": []}}]}
        with tempfile.NamedTemporaryFile(
                "w", suffix=".json", delete=False,
                encoding="utf-8") as fh:
            json.dump(bad, fh)
            path = fh.name
        try:
            with self.assertRaises(ValueError):
                load_overrides(path)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
