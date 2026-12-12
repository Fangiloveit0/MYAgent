"""Step53：匯入牌組內容顯示驗證（卡名清單 + nai_deck 比對）。

覆蓋：deck_content_rows 費用排序/張數合併/未知 id 明示、
format_deck_content、parse_reference_deck_text、
compare_deck_with_reference（完全相同/逐卡差異/卡名對不到
不判定/同名多版本消歧）、format_reference_comparison、
import_share_link 成功後 UI 顯示文字含清單與比對結果、
加入訓練池亦顯示內容、匯入失敗不附清單。
執行：python3 tests/test_step53.py（在 step53/ 目錄下）
"""
import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)

import control_panel as cp  # noqa: E402

HASH = "1.2." + ".".join(f"A{i:03d}" for i in range(40))
SHARE_URL = f"https://shadowverse-wb.com/web/Deck/share?hash={HASH}"


def _nai_reference():
    with open(os.path.join(SRC, "examples", "nai_deck.txt"),
              encoding="utf-8") as f:
        return f.read()


def _nai_cards_and_ids():
    """依 nai_deck.txt 建假卡池（name_ja 對照）與對應 40 張 ids。"""
    cards, ids = {}, []
    for i, (name, count) in enumerate(
            cp.parse_reference_deck_text(_nai_reference())):
        cid = str(11020000 + i)
        cards[cid] = {"name": f"中文卡{i}", "name_ja": name,
                      "cost": 1 + (i % 8), "class_id": 2}
        ids.extend([cid] * count)
    return cards, ids


class FakeManager:
    def __init__(self, cards=None):
        self.db = types.SimpleNamespace(cards=cards or {})
        self.active_deck_name = ""
        self.active_deck_ids = []

    def import_deck_text(self, text, name=None):
        ids = [ln.strip() for ln in text.splitlines() if ln.strip()]
        self.active_deck_ids = ids
        self.active_deck_name = name or "shared_deck"
        return {"ok": len(ids) == 40, "name": self.active_deck_name,
                "count": len(ids), "error": None}


def _html(ids):
    return "".join(f'{{"card_id": "{cid}"}}' for cid in ids)


class DeckContentRowsTest(unittest.TestCase):
    def test_sorted_by_cost_and_counts_merged(self):
        cards = {"1": {"name": "高費卡", "cost": 7},
                 "2": {"name": "低費卡", "cost": 1},
                 "3": {"name": "中費卡", "cost": 3}}
        rows = cp.deck_content_rows(["1", "2", "2", "3", "2"], cards)
        self.assertEqual(
            [(r["name"], r["cost"], r["count"]) for r in rows],
            [("低費卡", 1, 3), ("中費卡", 3, 1), ("高費卡", 7, 1)])

    def test_unknown_id_explicit_and_last(self):
        cards = {"1": {"name": "已知卡", "cost": 2}}
        rows = cp.deck_content_rows(["999", "1"], cards)
        self.assertTrue(rows[0]["known"])
        self.assertFalse(rows[1]["known"])
        self.assertIsNone(rows[1]["cost"])
        self.assertIn("999", rows[1]["name"])
        text = cp.format_deck_content(["999", "1"], cards)
        self.assertIn("共 2 張、2 種", text)
        self.assertIn("2費 已知卡 ×1", text)
        self.assertIn("卡池查無", text)

    def test_no_cards_shows_ids_with_note(self):
        text = cp.format_deck_content(["111", "111"], None)
        self.assertIn("卡片資料庫未載入", text)
        self.assertIn("111", text)
        self.assertIn("×2", text)


class ReferenceCompareTest(unittest.TestCase):
    def test_parse_reference(self):
        entries = cp.parse_reference_deck_text(_nai_reference())
        self.assertEqual(len(entries), 16)
        self.assertEqual(sum(c for _, c in entries), 40)

    def test_identical_via_name_ja(self):
        cards, ids = _nai_cards_and_ids()
        comp = cp.compare_deck_with_reference(
            ids, cards, reference_text=_nai_reference())
        self.assertTrue(comp["comparable"], comp["unresolved"])
        self.assertTrue(comp["identical"])
        self.assertEqual(comp["diffs"], [])
        self.assertIn("完全相同", cp.format_reference_comparison(comp))

    def test_diff_listed_per_card(self):
        cards, ids = _nai_cards_and_ids()
        cards["11029999"] = {"name": "替換卡", "cost": 5}
        ids = ids[:-1] + ["11029999"]  # 最後一張換掉
        comp = cp.compare_deck_with_reference(
            ids, cards, reference_text=_nai_reference())
        self.assertTrue(comp["comparable"])
        self.assertFalse(comp["identical"])
        names = {d["name"]: d for d in comp["diffs"]}
        self.assertEqual(names["替換卡"]["imported"], 1)
        self.assertEqual(names["替換卡"]["reference"], 0)
        text = cp.format_reference_comparison(comp)
        self.assertIn("有差異", text)
        self.assertIn("替換卡：匯入 ×1 / 參考 ×0", text)

    def test_unresolved_names_not_judged(self):
        # 卡池只有中文名、無 name_ja 對照（未 build-meta 情境）
        cards, ids = _nai_cards_and_ids()
        for card in cards.values():
            del card["name_ja"]
        comp = cp.compare_deck_with_reference(
            ids, cards, reference_text=_nai_reference())
        self.assertFalse(comp["comparable"])
        self.assertIsNone(comp["identical"])
        self.assertEqual(len(comp["unresolved"]), 16)
        text = cp.format_reference_comparison(comp)
        self.assertIn("無法完整比對", text)
        self.assertIn("不判定相同或不同", text)
        self.assertIn("build-meta", text)

    def test_ambiguous_same_name(self):
        cards = {"1": {"name": "同名卡", "cost": 1},
                 "2": {"name": "同名卡", "cost": 2}}
        comp = cp.compare_deck_with_reference(
            ["1"] * 3, cards, reference_text="同名卡 x3\n")
        self.assertTrue(comp["comparable"])  # 以匯入牌組內版本消歧
        self.assertTrue(comp["identical"])
        comp2 = cp.compare_deck_with_reference(
            ["9"] * 3, cards, reference_text="同名卡 x3\n")
        self.assertFalse(comp2["comparable"])
        self.assertIn("無法消歧", comp2["unresolved"][0])


class ImportDisplayIntegrationTest(unittest.TestCase):
    def test_share_link_success_shows_content_and_identical(self):
        cards, ids = _nai_cards_and_ids()
        r = cp.import_share_link(
            SHARE_URL, manager=FakeManager(cards), name="imported_8827",
            fetcher=lambda url: _html(ids))
        self.assertTrue(r["ok"], r.get("error"))
        text = cp.format_deck_import_result(r)
        self.assertIn("匯入成功", text)
        self.assertIn("牌組內容（共 40 張、16 種", text)
        self.assertIn("中文卡0 ×3", text)  # 顯示中文卡名供核對
        self.assertIn("完全相同", text)

    def test_share_link_diff_shown(self):
        cards, ids = _nai_cards_and_ids()
        cards["11029999"] = {"name": "替換卡", "cost": 5}
        ids = ids[:-1] + ["11029999"]
        r = cp.import_share_link(
            SHARE_URL, manager=FakeManager(cards),
            fetcher=lambda url: _html(ids))
        self.assertTrue(r["ok"], r.get("error"))
        text = cp.format_deck_import_result(r)
        self.assertIn("有差異", text)
        self.assertIn("替換卡", text)

    def test_failed_import_no_content(self):
        r = cp.import_share_link("AB12", manager=FakeManager())  # Step56 誤貼 4 碼
        self.assertFalse(r["ok"])
        self.assertNotIn("牌組內容", cp.format_deck_import_result(r))

    def test_training_pool_shows_content(self):
        cards, ids = _nai_cards_and_ids()
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "examples"))
            with open(os.path.join(tmp, "examples", "nai_deck.txt"),
                      "w", encoding="utf-8") as f:
                f.write(_nai_reference())
            r = cp.add_training_deck_from_official(
                SHARE_URL, name="訓練皇家", base_dir=tmp,
                manager=FakeManager(cards),
                fetcher=lambda url: _html(ids))
            self.assertTrue(r["ok"], r.get("error"))
            text = cp.format_training_deck_result(r)
            self.assertIn("已加入訓練池", text)
            self.assertIn("牌組內容（共 40 張、16 種", text)
            self.assertIn("完全相同", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
