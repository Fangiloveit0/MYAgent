"""線CO255：剪貼簿/貼上牌表 BOM 與全形空白稽核。

實測重現（修前）：UTF-8 BOM（Windows 記事本複製）使
parse_deck_text 首行卡名/註解/牌組名稱/id 列表無法辨識、
deck_import hash/4 碼代碼整段 unknown；零寬空格（網頁複製）
與全形 ｘ（中文輸入法）同樣失敗。全形空白/NBSP/CRLF 原已
正常（屬 \\s），本測試一併鎖住不回退。
執行：python3 -m unittest tests.test_line_co255
"""
import os
import sys
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)

for _name in ("cv2", "httpx", "imagehash"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
sys.modules["httpx"].get = lambda *a, **k: None
sys.modules["httpx"].Client = object
try:
    import PyQt6  # noqa: F401
except Exception:
    _qt = types.ModuleType("PyQt6")
    _w = types.ModuleType("PyQt6.QtWidgets")
    _w.QApplication = object
    _qt.QtWidgets = _w
    sys.modules["PyQt6"] = _qt
    sys.modules["PyQt6.QtWidgets"] = _w

import control_panel as cp  # noqa: E402
import deck_import as di  # noqa: E402
from module_1_database import normalize_card_name  # noqa: E402
from module_3_belief_tracker import parse_deck_text  # noqa: E402

CARDS = {str(10000000 + i): {"name": f"測試卡{i}", "class_id": 1,
                             "is_token": False, "type": 1}
         for i in range(14)}
LINES = [f"測試卡{i} x3" for i in range(13)] + ["測試卡13 x1"]
BASE = "\n".join(LINES)
HASH = "1.2." + ".".join(["Ab3_"] * 40)


class TestPastedDeckText(unittest.TestCase):
    def test_bom_positions(self):
        for text in ("\ufeff" + BASE,
                     "\ufeff# 來源\n" + BASE,
                     BASE.replace("\n測試卡1", "\n\ufeff測試卡1", 1)):
            r = parse_deck_text(text, CARDS)
            self.assertTrue(r["ok"], r)
            self.assertEqual(r["count"], 40)
        r = parse_deck_text("\ufeff牌組名稱: 我的牌\n" + BASE, CARDS)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["name"], "我的牌")

    def test_bom_id_list_and_empty(self):
        ids = [str(10000000 + i) for i in range(13)
               for _ in range(3)] + [str(10000013)]
        r = parse_deck_text("\ufeff" + " ".join(ids), CARDS)
        self.assertTrue(r["ok"], r)
        r = parse_deck_text("\ufeff\u200b", CARDS)
        self.assertFalse(r["ok"])
        self.assertEqual(r["error"], "牌表內容為空")

    def test_fullwidth_and_invisible(self):
        # 全形空白/NBSP/CRLF 原已正常，鎖住不回退
        for text in (BASE.replace(" x", "　x"),
                     BASE.replace(" x", "\xa0x"),
                     BASE.replace("\n", "\r\n"),
                     # 全形 ｘ/數字、零寬空格為修前失敗項
                     BASE.replace(" x3", " ｘ３").replace(" x1", " ｘ１"),
                     BASE.replace("測試卡0", "測試\u200b卡0", 1),
                     BASE.replace(" x3", "\u200b x3", 1)):
            r = parse_deck_text(text, CARDS)
            self.assertTrue(r["ok"], r)

    def test_tsv_paste(self):
        text = "\n".join(l.replace(" x", "\t") for l in LINES)
        r = parse_deck_text(text, CARDS)
        self.assertTrue(r["ok"], r)
        self.assertEqual(cp.count_deck_text_cards(text), 40)
        self.assertEqual(
            cp.parse_reference_deck_text("測試卡0\t3"),
            [("測試卡0", 3)])

    def test_unknown_still_unknown(self):
        r = parse_deck_text("\ufeff不存在的卡 x3\n" + BASE, CARDS)
        self.assertFalse(r["ok"])
        self.assertEqual(r["unknown"], ["不存在的卡 x3"])


class TestPastedImportContent(unittest.TestCase):
    def test_bom_zwsp_fullwidth(self):
        self.assertEqual(di.classify_qr_content("\ufeff" + HASH)["kind"],
                         "deck_hash")
        self.assertEqual(di.classify_qr_content("\u200b" + HASH)["kind"],
                         "deck_hash")
        self.assertEqual(di.classify_qr_content("　" + HASH + "　")["kind"],
                         "deck_hash")
        self.assertEqual(di.classify_qr_content("\ufeffAb12")["kind"],
                         "deck_code")
        self.assertEqual(di.classify_qr_content("Ａｂ１２")["kind"],
                         "deck_code")
        self.assertTrue(di.parse_deck_code("\ufeffAb12")["ok"])
        self.assertTrue(di.parse_deck_hash("\ufeff" + HASH)["ok"])
        self.assertEqual(di.classify_qr_content("\ufeff")["kind"],
                         "empty")

    def test_control_panel_and_normalize(self):
        self.assertEqual(
            cp.count_deck_text_cards("\ufeff# 來源\n" + BASE), 40)
        self.assertEqual(
            cp.count_deck_text_cards(
                BASE.replace(" x3", " ｘ３").replace(" x1", " ｘ１")), 40)
        self.assertEqual(
            cp.parse_reference_deck_text("\ufeff測試卡0 ｘ３"),
            [("測試卡0", 3)])
        self.assertEqual(normalize_card_name("\ufeff測試\u200b卡"),
                         normalize_card_name("測試卡"))
        # hash 內部全形空白仍屬無效，不誤放行
        self.assertIsNotNone(
            di.parse_deck_hash(HASH.replace(".", "　.", 1))["error"])


if __name__ == "__main__":
    unittest.main()
