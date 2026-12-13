# -*- coding: utf-8 -*-
"""Step86：主流核心依官網原文逐張人工編寫覆寫完整性。"""
import json
import os
import sys
import types
import unittest

_pydantic = types.ModuleType("pydantic")
_pydantic.BaseModel = object
_pydantic.Field = lambda *args, **kwargs: None
sys.modules.setdefault("pydantic", _pydantic)
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

from compile_effects_llm import validate_override_effects  # noqa: E402
from effect_overrides import (  # noqa: E402
    core_card_names, load_overrides, normalize_name)


class TestStep86ManualCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries = load_overrides()

    def test_core_162_distinct_cards_covered(self):
        ids = [e["card_ids"][0] for e in self.entries]
        self.assertEqual(len(ids), 162)
        self.assertEqual(len(set(ids)), 162)
        # 主流 13 套共 169 個卡名（同卡不同寫法/重複出現）
        self.assertEqual(len(core_card_names()), 169)
        def _key(n):
            return normalize_name(n).replace("・", "").replace("‧", "")
        ja_names = {_key(n) for e in self.entries for n in e["names"]}
        for name in core_card_names():
            self.assertIn(_key(name), ja_names, name)

    def test_all_schema_valid_with_notes_and_source(self):
        for e in self.entries:
            self.assertTrue(e["source"].strip())
            self.assertTrue(e.get("reading_notes", "").strip(),
                            e["names"])
            validate_override_effects(e["effects"], str(e["names"]))

    def test_partial_or_unsupported_marked_needs_llm(self):
        for e in self.entries:
            incomplete = any(
                br.get("partial")
                or br.get("trigger") == "unsupported"
                or br.get("condition_type") == "unsupported"
                for br in e["effects"].get("branches") or [])
            if incomplete:
                self.assertTrue(e["effects"].get("needs_llm"),
                                e["names"])

    def test_seed_cards_reauthored_from_official(self):
        by_name = {n: e for e in self.entries for n in e["names"]}
        for name in ("好奇的探鼠", "死境的弒滅者‧徒姬",
                     "入神的實驗體"):
            self.assertIn(name, by_name)
            self.assertIn("official_cht", by_name[name]["source"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
