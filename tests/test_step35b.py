"""Step35 子任務 B 測試：主流構築更新檢查工具 check_meta。

涵蓋檔頭蒐集日期/來源 URL 解析（不誤認來源頁更新日、
非法日期不猜）、30/60 天門檻邊界、40 張完整性（多種
數量寫法/無數量行）、data/meta_archetypes.json deck_ids
填滿檢查（缺檔/空/未滿 40/null/壞 JSON/名稱對不上）、
狀態表與建議輸出、真實 meta_decks 14 套、main.py
--mode check-meta 接線，以及純本地不連網（無網路 import）。
執行：python3 tests/test_step35b.py（在 step35/ 目錄下）
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from datetime import date, timedelta

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)

import check_meta as cm  # noqa: E402
from check_meta import (  # noqa: E402
    check_deck_text, check_meta, check_meta_archetypes,
    format_check_meta_report, freshness_status, parse_deck_counts,
    parse_deck_header,
)

TODAY = date(2026, 12, 12)


def deck_text(name="Test Deck", collected="2026-12-12", total=40,
              source="https://example.com/deck", header=None):
    lines = []
    if header is not None:
        lines.append(header)
    else:
        if collected:
            lines.append(f"# {name}（精靈）— 現環境主流構築，"
                         f"{collected} 蒐集")
        if source:
            lines.append(f"# 來源: {source}")
    lines += ["", f"牌組名稱: {name}", ""]
    remaining = total
    i = 0
    while remaining > 0:
        qty = min(3, remaining)
        lines.append(f"卡{i} x{qty}")
        remaining -= qty
        i += 1
    return "\n".join(lines) + "\n"


class TestParseHeader(unittest.TestCase):
    def test_collected_and_source(self):
        h = parse_deck_header(deck_text())
        self.assertEqual(h["collected_date"], TODAY)
        self.assertEqual(h["source_url"], "https://example.com/deck")

    def test_source_update_date_not_mistaken_for_collected(self):
        # 說明行的來源頁更新日（較舊）不可蓋過蒐集日
        text = ("# X — 現環境主流構築，2026-12-12 蒐集\n"
                "# 來源: https://example.com/a\n"
                "# 說明: 來源頁 2026-11-07 更新，合計40張已驗證\n")
        self.assertEqual(parse_deck_header(text)["collected_date"],
                         TODAY)

    def test_collected_label_form(self):
        text = "# 蒐集日期: 2026-12-01\n# 來源：https://example.com\n"
        h = parse_deck_header(text)
        self.assertEqual(h["collected_date"], date(2026, 12, 1))
        self.assertEqual(h["source_url"], "https://example.com")

    def test_illegal_date_not_guessed(self):
        text = ("# X，2026-13-40 蒐集\n"
                "# 說明: 2026-12-01 更新\n")
        self.assertIsNone(parse_deck_header(text)["collected_date"])

    def test_missing_header(self):
        h = parse_deck_header("牌組名稱: X\n卡 x3\n")
        self.assertIsNone(h["collected_date"])
        self.assertIsNone(h["source_url"])


class TestFreshness(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(freshness_status(0), "fresh")
        self.assertEqual(freshness_status(30), "fresh")
        self.assertEqual(freshness_status(31), "warn")
        self.assertEqual(freshness_status(60), "warn")
        self.assertEqual(freshness_status(61), "stale")
        self.assertEqual(freshness_status(-1), "future")
        self.assertEqual(freshness_status(None), "unknown")


class TestParseCounts(unittest.TestCase):
    def test_formats_and_merge(self):
        text = ("牌組名稱: 混寫\n"
                "甲 x3\n乙 ×2\n丙 3張\n2x 丁\n1 戊\n甲 x1\n")
        p = parse_deck_counts(text)
        self.assertEqual(p["name"], "混寫")
        self.assertEqual(p["total"], 12)
        self.assertEqual(dict(p["entries"])["甲"], 4)
        self.assertEqual(p["no_qty_lines"], [])

    def test_pure_id_list_and_no_qty(self):
        p = parse_deck_counts("牌組名稱: X\n10001 10002,10003\n裸卡名\n")
        self.assertEqual(p["total"], 4)
        self.assertEqual(p["no_qty_lines"], ["裸卡名"])


class TestCheckDeckText(unittest.TestCase):
    def check(self, text, today=TODAY):
        return check_deck_text(text, "01_test.txt", today)

    def test_ok(self):
        d = self.check(deck_text())
        self.assertEqual(d["status"], "ok")
        self.assertEqual(d["age_days"], 0)
        self.assertEqual(d["total"], 40)
        self.assertEqual(d["issues"], [])

    def test_warn_after_30_stale_after_60(self):
        d = self.check(deck_text(), TODAY + timedelta(days=31))
        self.assertEqual(d["status"], "warn")
        self.assertIn("超過 30 天", d["issues"][0])
        d = self.check(deck_text(), TODAY + timedelta(days=61))
        self.assertEqual(d["status"], "stale")
        self.assertIn("強烈建議重新蒐集", d["issues"][0])

    def test_not_40_is_error(self):
        d = self.check(deck_text(total=39))
        self.assertEqual(d["status"], "error")
        self.assertTrue(any("39 張" in i for i in d["issues"]))

    def test_missing_date_and_future_are_error(self):
        d = self.check(deck_text(collected=None))
        self.assertEqual(d["status"], "error")
        self.assertIsNone(d["age_days"])
        d = self.check(deck_text(collected="2027-01-01"))
        self.assertEqual(d["status"], "error")
        self.assertEqual(d["freshness"], "future")

    def test_missing_source_is_warn_not_error(self):
        d = self.check(deck_text(source=None))
        self.assertEqual(d["status"], "warn")
        self.assertTrue(any("來源 URL" in i for i in d["issues"]))


class TestCheckArchetypes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "meta_archetypes.json")

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, data):
        with open(self.path, "w", encoding="utf-8") as f:
            if isinstance(data, str):
                f.write(data)
            else:
                json.dump(data, f, ensure_ascii=False)

    def test_missing_file(self):
        r = check_meta_archetypes(self.path, ["Test Deck"])
        self.assertFalse(r["exists"])
        self.assertFalse(r["ok"])
        self.assertIn("build-meta", r["issues"][0])

    def test_filled_ok(self):
        self.write({"1": [{"name": "Test Deck", "prior": 1.0,
                           "deck_ids": ["10001"] * 40}]})
        r = check_meta_archetypes(self.path, ["Test Deck"])
        self.assertTrue(r["ok"], r["issues"])
        self.assertEqual((r["total_archetypes"], r["filled"]), (1, 1))

    def test_empty_short_and_null_deck_ids(self):
        self.write({"1": [
            {"name": "空", "deck_ids": []},
            {"name": "少", "deck_ids": ["1"] * 39},
            {"name": "空值", "deck_ids": ["1"] * 39 + [None]},
        ]})
        r = check_meta_archetypes(self.path)
        self.assertFalse(r["ok"])
        self.assertEqual(r["filled"], 0)
        self.assertEqual(len(r["incomplete"]), 3)
        self.assertTrue(all("build-meta" in i for i in r["issues"]))

    def test_bad_json_and_bad_shape(self):
        self.write("{not json")
        r = check_meta_archetypes(self.path)
        self.assertTrue(r["exists"])
        self.assertFalse(r["ok"])
        self.write([{"name": "X", "deck_ids": ["1"] * 40}])
        self.assertFalse(check_meta_archetypes(self.path)["ok"])

    def test_name_mismatch_both_ways(self):
        self.write({"1": [{"name": "舊構築",
                           "deck_ids": ["1"] * 40}]})
        r = check_meta_archetypes(self.path, ["新構築"])
        self.assertFalse(r["ok"])
        joined = "\n".join(r["issues"])
        self.assertIn("新構築", joined)
        self.assertIn("舊構築", joined)


class TestCheckMetaIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.decks_dir = os.path.join(self.tmp.name, "meta_decks")
        os.makedirs(self.decks_dir)
        self.arch = os.path.join(self.tmp.name, "meta_archetypes.json")

    def tearDown(self):
        self.tmp.cleanup()

    def add_deck(self, fname, name, collected="2026-12-12"):
        with open(os.path.join(self.decks_dir, fname), "w",
                  encoding="utf-8") as f:
            f.write(deck_text(name=name, collected=collected))

    def fill_arch(self, names):
        data = {"1": [{"name": n, "prior": 1.0,
                       "deck_ids": ["10001"] * 40} for n in names]}
        with open(self.arch, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    def test_all_ok_and_report(self):
        self.add_deck("01_a.txt", "Deck A")
        self.add_deck("02_b.txt", "Deck B")
        self.fill_arch(["Deck A", "Deck B"])
        report = check_meta(self.decks_dir, self.arch, today=TODAY)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["summary"]["ok"], 2)
        text = format_check_meta_report(report)
        for needle in ("Deck A", "2026-12-12", "40/40 張", "正常",
                       "未連網", "建議", "deck_ids 填滿 2 套"):
            self.assertIn(needle, text)

    def test_stale_recommends_recollect_then_build_meta(self):
        self.add_deck("01_a.txt", "Deck A", collected="2026-09-01")
        report = check_meta(self.decks_dir, self.arch, today=TODAY)
        self.assertFalse(report["ok"])
        self.assertEqual(report["summary"]["stale"], 1)
        joined = "\n".join(report["recommendations"])
        self.assertIn("重新蒐集", joined)
        self.assertIn("build-meta", joined)  # 缺 archetypes 亦建議

    def test_missing_dir(self):
        report = check_meta(os.path.join(self.tmp.name, "nope"),
                            self.arch, today=TODAY)
        self.assertFalse(report["ok"])
        self.assertTrue(report["dir_issues"])
        self.assertIn("git pull", "\n".join(report["recommendations"]))

    def test_cli_exit_codes(self):
        self.add_deck("01_a.txt", "Deck A")
        self.fill_arch(["Deck A"])
        argv = ["--meta-decks-dir", self.decks_dir,
                "--meta-archetypes", self.arch,
                "--check-date", "2026-12-12"]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cm.main(argv), 0)
            self.assertEqual(
                cm.main(argv[:-1] + ["2027-03-01"]), 1)  # 過期
            self.assertEqual(
                cm.main(["--check-date", "2026/12/12"]), 2)


class TestRealMetaDecksAndWiring(unittest.TestCase):
    def test_real_14_decks_fresh_and_complete_on_collect_day(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = check_meta(
                os.path.join(SRC, "meta_decks"),
                os.path.join(tmp, "meta_archetypes.json"),
                today=date(2026, 12, 13))  # Step124 護符主教蒐集日
        self.assertEqual(len(report["decks"]), 14)
        for d in report["decks"]:
            self.assertEqual(d["status"], "ok", d)
            self.assertIn(d["collected_date"], ("2026-12-12", "2026-12-13"), d)  # Step124 護符主教 12-13 蒐集
            self.assertEqual(d["total"], 40, d)
            self.assertTrue(d["source_url"], d)
        # 本工作區無 data/meta_archetypes.json：整體待處理、
        # 建議 build-meta（不臆測 Nai 本機狀態）
        self.assertFalse(report["archetypes"]["exists"])
        self.assertFalse(report["ok"])

    def test_main_py_check_meta_wiring(self):
        with open(os.path.join(SRC, "main.py"), encoding="utf-8") as f:
            main_src = f.read()
        self.assertIn('"check-meta"', main_src)
        self.assertIn("--check-date", main_src)
        self.assertIn("from check_meta import run_check_meta", main_src)
        # 純本地檢查不需卡片庫：分支須在 CardDatabase 建立之前
        self.assertLess(main_src.index('args.mode == "check-meta"'),
                        main_src.index("db = CardDatabase()"))

    def test_no_network_imports(self):
        with open(os.path.join(SRC, "check_meta.py"),
                  encoding="utf-8") as f:
            src = f.read()
        for banned in ("import urllib", "import requests",
                       "import socket", "playwright", "httpx"):
            self.assertNotIn(banned, src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
