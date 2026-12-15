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
        # Step 90–103 補寫 token／各 set 主卡後，覆寫已擴充至
        # 474 筆、475 張 distinct card_id（JS/JT/JU/JV 主動稽核整合後），不再等於 162；
        # 改為子集檢查：162 張核心卡皆被覆寫覆蓋。
        all_ids = {cid for e in self.entries
                   for cid in e["card_ids"]}
        self.assertEqual(len(all_ids), 475)  # 線JO/JP/JQ255、線JS1 +8、線JS3 +5
        # 主流 14 套共 183 個卡名（Step124 護符主教新增14名）
        self.assertEqual(len(core_card_names()), 183)
        def _key(n):
            return normalize_name(n).replace("・", "").replace("‧", "")
        ja_names = {_key(n) for e in self.entries for n in e["names"]}
        by_name = {_key(n): e for e in self.entries
                   for n in e["names"]}
        core_ids = set()
        for name in core_card_names():
            self.assertIn(_key(name), ja_names, name)
            core_ids.update(by_name[_key(name)]["card_ids"])
        # 183 個核心卡名對應 176 張 distinct card_id（Step124）
        #（Storm Blast 暴風噴射 10131320／10831310 同筆覆寫），
        # 且全部皆在覆寫的 distinct card_ids 內。
        self.assertEqual(len(core_ids), 176)
        self.assertTrue(core_ids <= all_ids)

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
