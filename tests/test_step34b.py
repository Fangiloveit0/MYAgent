"""Step34 子任務 B 測試：compile 輸出逐卡 needs_llm 清單。

涵蓋 needs_llm_entries（頂層/effects_v2 旗標優先序、缺旗標
規則式重算、無文字殘留旗標排除、id 排序、段落去重）、
format_needs_llm_report（卡名/id/未解析段落、空清單、無段落
記錄附原文）、write_needs_llm_report（建目錄/utf-8/張數），
以及 batch_compile_database 整合（編譯後與無待編譯時皆寫
data/needs_llm_report.txt；缺 cards.json 不產生清單）。
執行：python3 tests/test_step34b.py（在 step34/ 目錄下）
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest

SRC = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "sv_ai_v2"))
sys.path.insert(0, SRC)

try:
    import pydantic  # noqa: F401
except ModuleNotFoundError:
    _stub = types.ModuleType("pydantic")

    class _BM:
        def __init__(self, **k):
            self.__dict__.update(k)

        def model_dump(self):
            return dict(self.__dict__)

    _stub.BaseModel = _BM
    _stub.Field = lambda default=None, default_factory=None, description="": \
        default_factory() if default_factory else default
    sys.modules["pydantic"] = _stub

import compile_effects_llm as compiler  # noqa: E402
from compile_effects_llm import (  # noqa: E402
    batch_compile_database, format_needs_llm_report, latest_card_set_ids,
    needs_llm_entries, write_needs_llm_report,
)

NEEDS_TEXT = "入場曲 召喚1個「鋼鐵巨像」。"
OK_TEXT = "守護 入場曲 抽取1張卡片。"


def card(cid, name=None, raw_text=NEEDS_TEXT, **extra):
    c = {"id": str(cid), "name": name or f"卡{cid}", "type": "follower",
         "cost": 2, "keywords": [], "raw_text": raw_text}
    c.update(extra)
    return c


class TestNeedsLlmEntries(unittest.TestCase):
    def test_stored_flags_sort_and_dedupe(self):
        cards = {
            "10": card(10, "乙卡", needs_llm=True, effects_v2={
                "needs_llm": True,
                "unparsed_segments": ["段落二\n換行", "段落二 換行",
                                      "段落一"]}),
            "2": card(2, "甲卡", effects_v2={
                "needs_llm": True, "unparsed_segments": ["甲段落"]}),
            "3": card(3, "好卡", raw_text=OK_TEXT, needs_llm=False,
                      effects_v2={"needs_llm": False,
                                  "unparsed_segments": []}),
            # 無技能文字但頂層旗標殘留：不列
            "4": card(4, "白板", raw_text="", needs_llm=True),
            # 頂層旗標優先於 effects_v2（LLM 已補強）
            "5": card(5, "已補強", needs_llm=False, effects_v2={
                "needs_llm": True, "unparsed_segments": ["舊段落"]}),
        }
        entries = needs_llm_entries(cards)
        self.assertEqual([e["id"] for e in entries], ["2", "10"])
        self.assertEqual(entries[0]["name"], "甲卡")
        self.assertEqual(entries[0]["unparsed_segments"], ["甲段落"])
        self.assertEqual(entries[1]["unparsed_segments"],
                         ["段落二 換行", "段落一"])

    def test_missing_flags_recomputed(self):
        # 舊 cards.json 無 needs_llm 欄位：規則式重算判定
        cards = {"1": card(1, "未知衍生物卡"),
                 "2": card(2, "可解析卡", raw_text=OK_TEXT)}
        entries = needs_llm_entries(cards)
        self.assertEqual([e["id"] for e in entries], ["1"])
        self.assertTrue(any("鋼鐵巨像" in seg
                            for seg in entries[0]["unparsed_segments"]))

    def test_iterable_input_and_unnamed(self):
        entries = needs_llm_entries(
            [card("x1", name=" ", needs_llm=True, effects_v2={})])
        self.assertEqual(entries[0]["id"], "x1")
        self.assertEqual(entries[0]["name"], "（未命名）")
        self.assertEqual(entries[0]["unparsed_segments"], [])


class TestLatestSixSets(unittest.TestCase):
    """Nai 指示：清單只列最新 6 彈，舊彈不列。"""

    def _pool(self):
        cards = {}
        for i in range(1, 9):  # card_set_id 10001..10008 共 8 彈
            cards[str(i)] = card(
                i, f"第{i}彈卡", needs_llm=True,
                card_set_id=10000 + i,
                effects_v2={"needs_llm": True,
                            "unparsed_segments": [f"段落{i}"]})
        cards["9"] = card(9, "卡包不明卡", needs_llm=True,
                          effects_v2={"needs_llm": True,
                                      "unparsed_segments": ["段落9"]})
        return cards

    def test_latest_card_set_ids(self):
        self.assertEqual(
            latest_card_set_ids(self._pool()),
            ["10008", "10007", "10006", "10005", "10004", "10003"])
        self.assertEqual(latest_card_set_ids({"1": card(1)}), [])

    def test_entries_only_latest_six(self):
        entries = needs_llm_entries(self._pool())
        self.assertEqual([e["id"] for e in entries],
                         ["3", "4", "5", "6", "7", "8"])
        self.assertEqual(entries[-1]["card_set_id"], "10008")

    def test_format_header_scope(self):
        text = format_needs_llm_report(self._pool())
        self.assertIn("（共 6 張）", text)
        self.assertIn("範圍：最新 6 彈卡包（card_set_id：10008, 10007, "
                      "10006, 10005, 10004, 10003），舊彈不列。", text)
        self.assertIn("卡包（card_set_id）：10008", text)
        self.assertNotIn("第1彈卡", text)
        self.assertNotIn("卡包不明卡", text)

    def test_no_set_info_fallback_lists_all(self):
        text = format_needs_llm_report(
            {"1": card(1, needs_llm=True, effects_v2={})})
        self.assertIn("卡表無 card_set_id 資訊，未篩選卡包", text)
        self.assertIn("卡名：卡1", text)


class TestFormatAndWrite(unittest.TestCase):
    def test_format_lists_name_id_segments(self):
        text = format_needs_llm_report({
            "7": card(7, "問題卡", needs_llm=True, effects_v2={
                "needs_llm": True, "unparsed_segments": ["未解析甲"]}),
            "8": card(8, "無段落卡", needs_llm=True, effects_v2={}),
        })
        self.assertIn("needs_llm 逐卡清單（共 2 張）", text)
        self.assertIn("卡名：問題卡", text)
        self.assertIn("id：7", text)
        self.assertIn("  - 未解析甲", text)
        # 無未解析段落記錄時附原文定位
        self.assertIn("（無未解析段落記錄）原文：" + NEEDS_TEXT, text)

    def test_format_empty(self):
        text = format_needs_llm_report(
            {"1": card(1, raw_text=OK_TEXT, needs_llm=False)})
        self.assertIn("（共 0 張）", text)
        self.assertIn("（無 needs_llm 卡片）", text)

    def test_write_creates_parent_and_returns_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data", "needs_llm_report.txt")
            out_path, count = write_needs_llm_report(
                {"1": card(1, needs_llm=True, effects_v2={
                    "unparsed_segments": ["段落"]})}, path=path)
            self.assertEqual((out_path, count), (path, 1))
            with open(path, encoding="utf-8") as f:
                self.assertIn("卡名：卡1", f.read())

    def test_default_path_is_data_dir(self):
        self.assertEqual(
            os.path.basename(compiler.NEEDS_LLM_REPORT_PATH),
            "needs_llm_report.txt")
        self.assertEqual(
            os.path.dirname(compiler.NEEDS_LLM_REPORT_PATH),
            os.path.dirname(compiler.CARDS_DB_PATH))


class TestBatchIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = os.path.join(self.tmp.name, "data")
        os.makedirs(self.data)
        self.cards_path = os.path.join(self.data, "cards.json")
        self.report_path = os.path.join(self.data, "needs_llm_report.txt")
        self._old = (compiler.CARDS_DB_PATH,
                     compiler.NEEDS_LLM_REPORT_PATH)
        compiler.CARDS_DB_PATH = self.cards_path
        compiler.NEEDS_LLM_REPORT_PATH = self.report_path

    def tearDown(self):
        (compiler.CARDS_DB_PATH,
         compiler.NEEDS_LLM_REPORT_PATH) = self._old
        self.tmp.cleanup()

    def _run_batch(self):
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            ok = batch_compile_database("local", "", 1, False, 25)
        return ok, buf.getvalue()

    def test_compile_writes_report_and_no_target_rerun(self):
        cards = {"1": card(1, "未知衍生物卡", card_set_id=10008),
                 "2": card(2, "可解析卡", raw_text=OK_TEXT,
                           card_set_id=10007),
                 "3": card(3, "舊彈未知卡", card_set_id=10001)}
        # 補齊 10002..10006 使卡池共 8 彈，最新 6 彈為 10003..10008
        for i in range(2, 7):
            cards[str(10 + i)] = card(
                10 + i, f"填充卡{i}", raw_text=OK_TEXT,
                card_set_id=10000 + i)
        with open(self.cards_path, "w", encoding="utf-8") as f:
            json.dump(cards, f, ensure_ascii=False)
        ok, out = self._run_batch()
        self.assertTrue(ok)
        self.assertIn("needs_llm 逐卡清單：1 張", out)
        with open(self.report_path, encoding="utf-8") as f:
            report = f.read()
        self.assertIn("卡名：未知衍生物卡", report)
        self.assertIn("id：1", report)
        self.assertIn("鋼鐵巨像", report)
        self.assertIn("範圍：最新 6 彈卡包", report)
        self.assertNotIn("可解析卡", report)
        self.assertNotIn("舊彈未知卡", report)
        # 無待編譯重跑：清單仍重新產生
        os.remove(self.report_path)
        ok, _out = self._run_batch()
        self.assertTrue(ok)
        self.assertTrue(os.path.exists(self.report_path))

    def test_missing_cards_no_report(self):
        ok, _out = self._run_batch()
        self.assertFalse(ok)
        self.assertFalse(os.path.exists(self.report_path))


if __name__ == "__main__":
    unittest.main(verbosity=2)
