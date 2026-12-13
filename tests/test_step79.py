# -*- coding: utf-8 -*-
"""Step79：牌效人工覆寫層（優先於自動解析）。"""
import json
import os
import sys
import tempfile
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
    apply_manual_override, process_single_card,
    validate_override_effects, effects_audit, format_effects_audit,
    _apply_overrides_to_db)
from effect_overrides import (  # noqa: E402
    load_overrides, find_override, apply_override,
    core_card_names, override_coverage)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _entry(**kw):
    e = {"names": ["測試卡"], "source": "test",
         "effects": {"keywords": ["ward"], "branches": [
             {"trigger": "fanfare", "actions": [
                 {"action_type": "draw", "value": 2}]}]}}
    e.update(kw)
    return e


class TestOverrideLayer(unittest.TestCase):
    def test_seed_overrides_load_and_match(self):
        entries = load_overrides()
        self.assertGreaterEqual(len(entries), 3)
        for name in ("好奇的探鼠", "死境的弒滅者·徒姬",
                     "傍死のアナテマ・徒姫", "入神的實驗體"):
            self.assertIsNotNone(
                find_override({"name_ja": name}, entries), name)
        for e in entries:  # 種子覆寫 schema 皆合法
            self.assertTrue(validate_override_effects(e["effects"]))

    def test_override_wins_over_auto_parse(self):
        # 卡文故意寫抽1，人工覆寫抽2+守護，結果以人工為準
        card = {"card_id": "x1", "name": "測試卡", "type": "follower",
                "cost": 2, "skill_text": "【入場曲】抽1張牌。",
                "keywords": []}
        _cid, out, err = process_single_card(
            "x1", dict(card), "local", "", None, [_entry()])
        self.assertIsNone(err)
        eff = out["effects_v2"]
        self.assertTrue(eff["manual_override"])
        self.assertEqual(eff["keywords"], ["ward"])
        self.assertEqual(
            eff["branches"][0]["actions"][0]["value"], 2)
        self.assertFalse(out["needs_llm"])

    def test_no_override_keeps_auto(self):
        card = {"card_id": "x2", "name": "別的卡", "type": "follower",
                "cost": 2, "skill_text": "【入場曲】抽1張牌。",
                "keywords": []}
        _cid, out, err = process_single_card(
            "x2", dict(card), "local", "", None, [_entry()])
        self.assertIsNone(err)
        self.assertNotIn("manual_override", out["effects_v2"])
        self.assertEqual(
            out["effects_v2"]["branches"][0]["actions"][0]["value"], 1)

    def test_merge_mode_and_card_id_match(self):
        entry = _entry(names=[], card_ids=["x9"], mode="merge",
                       effects={"keywords": ["storm"]})
        compiled = {"keywords": [], "branches": [
            {"trigger": "fanfare", "actions": []}],
            "needs_llm": True, "unparsed_segments": ["x"]}
        out = apply_manual_override(
            {"card_id": "x9"}, compiled, [entry])
        self.assertEqual(out["keywords"], ["storm"])
        self.assertEqual(len(out["branches"]), 1)  # merge 保留分支
        self.assertFalse(out["needs_llm"])

    def test_bad_override_fails_loud(self):
        bad = _entry(effects={"branches": [
            {"trigger": "fanfare", "actions": [
                {"action_type": "draww", "value": 1}]}]})
        with self.assertRaises(ValueError):
            validate_override_effects(bad["effects"])
        card = {"card_id": "x1", "name": "測試卡", "type": "follower",
                "cost": 2, "skill_text": "【入場曲】抽1張牌。",
                "keywords": []}
        _cid, _out, err = process_single_card(
            "x1", dict(card), "local", "", None, [bad])
        self.assertIsNotNone(err)  # 明示錯誤，不靜默退回自動解析

    def test_missing_source_rejected(self):
        with tempfile.NamedTemporaryFile(
                "w", suffix=".json", delete=False,
                encoding="utf-8") as f:
            json.dump({"overrides": [
                {"names": ["a"], "effects": {}}]}, f)
            path = f.name
        try:
            with self.assertRaises(ValueError):
                load_overrides(path)
        finally:
            os.unlink(path)

    def test_apply_to_db_without_recompile(self):
        db = {"x1": {"card_id": "x1", "name": "測試卡",
                     "effects_v2": {"branches": []},
                     "needs_llm": True}}
        self.assertEqual(_apply_overrides_to_db(db, [_entry()]), 1)
        self.assertTrue(db["x1"]["effects_v2"]["manual_override"])
        self.assertFalse(db["x1"]["needs_llm"])
        self.assertEqual(_apply_overrides_to_db(db, [_entry()]), 0)

    def test_core_coverage_inventory(self):
        core = core_card_names()
        self.assertGreater(len(core), 100)  # 13 套主流核心卡
        cov = override_coverage()
        self.assertEqual(cov["core_total"], len(core))
        self.assertEqual(
            len(cov["covered"]) + len(cov["missing"]), len(core))

    def test_audit_reports_manual_override(self):
        cards = {"m1": {"card_id": "m1", "name": "好奇的探鼠",
                        "type": "follower", "cost": 1,
                        "skill_text": "【突進】", "keywords": []}}
        audit = effects_audit(cards, latest_packs=0)
        self.assertEqual(audit["manual_override"], 1)
        self.assertIn("人工覆寫", format_effects_audit(audit))

    def test_seed_mouse_sim_behavior(self):
        # 人工覆寫探鼠：空場 1/1、2 張其他 1 費才 3/2
        entries = load_overrides()
        mouse = {"card_id": "mouse", "name": "好奇的探鼠",
                 "type": "follower", "cost": 1, "atk": 1, "hp": 1,
                 "life": 1, "keywords": ["rush"]}
        mouse["effects_v2"] = apply_manual_override(
            mouse, {"branches": []}, entries)
        for others, expect in ((0, (1, 1)), (2, (3, 2))):
            env = SVHeadlessEnv([], [])
            env.hands = [[dict(mouse)], []]
            env.decks = [[], []]
            env.boards = [[Follower(
                {"card_id": f"o{i}", "name": f"他{i}", "cost": 1,
                 "atk": 1, "hp": 1, "life": 1, "keywords": [],
                 "effects_v2": {"branches": []}})
                for i in range(others)], []]
            env.active, env.turn = 0, 1
            env.max_pp, env.cur_pp = [1, 0], [1, 0]
            env.step(0)
            f = env.boards[0][-1]
            self.assertEqual((f.atk, f.hp), expect)


if __name__ == "__main__":
    unittest.main()
