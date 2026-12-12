"""Step 13 測試：build-meta 對應不到與 import-deck 誤判連結修正。

執行：python3 tests/test_step13.py（在 step13/ 目錄下）
stub 模式同 test_step9。
"""
import contextlib
import json
import os
import random
import sys
import tempfile
import types
import unittest

import numpy as np
from PIL import Image, ImageDraw

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))


def _install_stubs():
    cv2 = types.ModuleType("cv2")
    cv2.COLOR_BGR2RGB = 4
    cv2.COLOR_BGR2HSV = 40
    cv2.cvtColor = lambda img, code: img
    sys.modules.setdefault("cv2", cv2)

    httpx = types.ModuleType("httpx")
    httpx.Client = object
    httpx.get = lambda *a, **k: None
    sys.modules.setdefault("httpx", httpx)

    imagehash = types.ModuleType("imagehash")

    class FakeHash:
        def __init__(self, bits):
            self.bits = tuple(bits)

        def __sub__(self, other):
            return sum(a != b for a, b in zip(self.bits, other.bits))

        def __str__(self):
            value = 0
            for b in self.bits:
                value = (value << 1) | int(b)
            return format(value, "016x")

    def phash(img, hash_size=8):
        small = img.convert("L").resize((hash_size, hash_size))
        pixels = list(small.getdata())
        mean = sum(pixels) / len(pixels)
        return FakeHash([p > mean for p in pixels])

    def hex_to_hash(text):
        value = int(text, 16)
        return FakeHash([(value >> (63 - i)) & 1 for i in range(64)])

    imagehash.phash = phash
    imagehash.hex_to_hash = hex_to_hash
    sys.modules.setdefault("imagehash", imagehash)

    rapid = types.ModuleType("rapidocr_onnxruntime")

    class RapidOCR:
        def __call__(self, img):
            return None, None

    rapid.RapidOCR = RapidOCR
    sys.modules.setdefault("rapidocr_onnxruntime", rapid)

    qt_widgets = types.ModuleType("PyQt6.QtWidgets")

    class QApplication:
        @staticmethod
        def clipboard():
            return None

    qt_widgets.QApplication = QApplication
    qt_widgets.QWidget = object
    qt_core = types.ModuleType("PyQt6.QtCore")
    qt_core.Qt = types.SimpleNamespace(
        WindowType=types.SimpleNamespace(
            FramelessWindowHint=1, WindowStaysOnTopHint=2,
            WindowTransparentForInput=4, Tool=8),
        WidgetAttribute=types.SimpleNamespace(WA_TranslucentBackground=1),
        BrushStyle=types.SimpleNamespace(NoBrush=0),
        PenStyle=types.SimpleNamespace(DashLine=1, NoPen=0),
    )
    qt_core.QRect = lambda *a: a
    qt_gui = types.ModuleType("PyQt6.QtGui")
    qt_gui.QPainter = object
    qt_gui.QPen = lambda *a: None
    qt_gui.QColor = lambda *a: None
    qt_gui.QFont = types.SimpleNamespace(
        Weight=types.SimpleNamespace(Bold=75, Normal=50))
    pyqt6 = types.ModuleType("PyQt6")
    pyqt6.QtCore = qt_core
    pyqt6.QtGui = qt_gui
    pyqt6.QtWidgets = qt_widgets
    for name, mod in (("PyQt6", pyqt6), ("PyQt6.QtCore", qt_core),
                      ("PyQt6.QtGui", qt_gui),
                      ("PyQt6.QtWidgets", qt_widgets)):
        sys.modules.setdefault(name, mod)

    keyboard = types.ModuleType("keyboard")
    keyboard.is_pressed = lambda key: False
    sys.modules.setdefault("keyboard", keyboard)

    torch = types.ModuleType("torch")
    nn = types.ModuleType("torch.nn")

    class Module:
        def __call__(self, *a, **k):
            raise NotImplementedError

        def to(self, device):
            return self

        def eval(self):
            return self

        def parameters(self):
            return []

        def load_state_dict(self, state):
            self._state = state

        def state_dict(self):
            return {}

    class _Layer:
        def __init__(self, *a, **k):
            pass

        def __call__(self, x):
            return x

    nn.Module = Module
    nn.Sequential = _Layer
    nn.Linear = _Layer
    nn.LayerNorm = _Layer
    nn.GELU = _Layer
    nn.Tanh = _Layer
    functional = types.ModuleType("torch.nn.functional")
    functional.gelu = lambda x: x
    functional.softmax = lambda x, dim=-1: x
    functional.log_softmax = lambda x, dim=-1: x
    functional.mse_loss = lambda a, b: 0.0
    nn.functional = functional
    torch.nn = nn
    torch.Tensor = np.ndarray
    torch.device = lambda name: name
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.no_grad = contextlib.nullcontext
    torch.from_numpy = lambda arr: arr
    torch.tensor = lambda arr, device=None: np.asarray(arr)
    torch.optim = types.SimpleNamespace(
        AdamW=lambda *a, **k: types.SimpleNamespace(
            zero_grad=lambda: None, step=lambda: None))
    torch.load = lambda *a, **k: {}
    torch.save = lambda *a, **k: None
    sys.modules.setdefault("torch", torch)
    sys.modules.setdefault("torch.nn", nn)
    sys.modules.setdefault("torch.nn.functional", functional)


_install_stubs()

_pydantic = types.ModuleType("pydantic")
class _BaseModel:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
_pydantic.BaseModel = _BaseModel
_pydantic.Field = lambda default=None, **k: default
sys.modules.setdefault("pydantic", _pydantic)



from build_meta import (  # noqa: E402
    build_name_index, fuzzy_name_candidates, has_kana, map_draft,
    pick_card_id, validate_mapped,
)
from module_1_database import normalize_card_name, parse_raw_card  # noqa: E402
from module_3_belief_tracker import parse_deck_text  # noqa: E402


def _card(cid, name, class_id=1, name_ja=None, **kw):
    card = {"id": cid, "name": name, "class_id": class_id,
            "cost": 1, "atk": 1, "hp": 1, "type": "follower", **kw}
    if name_ja:
        card["name_ja"] = name_ja
    return card


def _draft():
    # 兩種卡各 20 張份額改以 3+... 組成 40：13 種 x3 + 1 種 x1
    entries = [{"name_ja": f"テストカード{i}", "count": 3,
                "card_id": None, "status": "待對應 card_id"}
               for i in range(13)]
    entries.append({"name_ja": "制限カード", "count": 1,
                    "card_id": None, "status": "待對應 card_id"})
    return {"1": [{"name": "Test Forest", "prior": 1.0,
                   "deck_ids": [], "deck_cards": entries}]}


def _cards():
    cards = {}
    for i in range(13):
        cid = str(10100000 + i)
        cards[cid] = _card(cid, f"測試卡{i}", name_ja=f"テストカード{i}")
    cards["10199910"] = _card("10199910", "限制卡",
                              name_ja="制限カード",
                              deck_enabled_num=1)
    return cards


class TestNormalizeAmpersand(unittest.TestCase):
    def test_halfwidth_vs_fullwidth_ampersand(self):
        # 實機證據：牌表半形 & 對應不到，API 名稱疑用全形 ＆
        self.assertEqual(
            normalize_card_name("恩愛の大地テトラ&ラティカ"),
            normalize_card_name("恩愛の大地テトラ＆ラティカ"))

    def test_separator_variants_unified(self):
        self.assertEqual(
            normalize_card_name("金銀絢爛リュミオール＆アルジャンテ"),
            normalize_card_name("金銀絢爛リュミオール・アルジャンテ"))
        self.assertEqual(normalize_card_name("ＡＢＣ　１２３"),
                         "abc123")


class TestImportDeckCommentUrl(unittest.TestCase):
    def _deck_text(self, header):
        lines = [header, "牌組名稱: 日文牌組"]
        lines += [f"テストカード{i} x3" for i in range(13)]
        lines.append("制限カード x1")
        return "\n".join(lines)

    def test_source_url_in_comment_not_link(self):
        # 實機證據：meta_decks 檔頭註解含來源 URL 被誤判
        text = self._deck_text(
            "# 來源: https://gamewith.jp/shadowverse-wb/503027")
        result = parse_deck_text(text, _cards())
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["count"], 40)

    def test_real_link_still_rejected(self):
        result = parse_deck_text(
            "https://shadowverse-wb.com/cht/deck/xxxx", _cards())
        self.assertFalse(result["ok"])
        self.assertIn("連結", result["error"])


class TestFuzzyMapping(unittest.TestCase):
    def _duo_cards(self):
        cards = _cards()
        cards["10300001"] = _card(
            "10300001", "恩愛大地", class_id=3,
            name_ja="恩愛の大地テトラ＆ラティカ")
        return cards

    def test_ampersand_variant_maps_exactly(self):
        cards = self._duo_cards()
        index = build_name_index(cards, name_keys=("name_ja",))
        draft = {"3": [{"name": "Rune", "prior": 1.0, "deck_ids": [],
                        "deck_cards": [{
                            "name_ja": "恩愛の大地テトラ&ラティカ",
                            "count": 3, "card_id": None}]}]}
        mapped, report = map_draft(draft, index, cards)
        self.assertEqual(report[0]["unresolved"], [])
        self.assertEqual(report[0]["total"], 3)
        self.assertEqual(
            mapped["3"][0]["deck_cards"][0]["status"], "已對應")

    def test_unique_near_name_auto_adopted_marked(self):
        cards = self._duo_cards()
        index = build_name_index(cards, name_keys=("name_ja",))
        # 少一字（編輯距離 1、唯一最佳）→ 採用並標記模糊
        draft = {"3": [{"name": "Rune", "prior": 1.0, "deck_ids": [],
                        "deck_cards": [{
                            "name_ja": "恩愛の大地テトラ＆ラティ",
                            "count": 2, "card_id": None}]}]}
        mapped, report = map_draft(draft, index, cards)
        self.assertEqual(report[0]["total"], 2)
        self.assertEqual(len(report[0]["fuzzy"]), 1)
        self.assertIn("模糊", mapped["3"][0]["deck_cards"][0]["status"])

    def test_ambiguous_near_names_not_guessed(self):
        cards = {
            "1": _card("1", "甲", name_ja="ストームブラスト甲"),
            "2": _card("2", "乙", name_ja="ストームブラスト乙"),
        }
        index = build_name_index(cards, name_keys=("name_ja",))
        draft = {"3": [{"name": "Rune", "prior": 1.0, "deck_ids": [],
                        "deck_cards": [{
                            "name_ja": "ストームブラスト丙",
                            "count": 3, "card_id": None}]}]}
        mapped, report = map_draft(draft, index, cards)
        self.assertEqual(report[0]["total"], 0)
        self.assertEqual(report[0]["unresolved"],
                         ["ストームブラスト丙"])
        self.assertEqual(
            len(report[0]["suggestions"]["ストームブラスト丙"]), 2)

    def test_far_name_no_candidates(self):
        index = build_name_index(_cards(), name_keys=("name_ja",))
        self.assertEqual(
            fuzzy_name_candidates("全然違う名前のカード", index), [])


class TestPickDisambiguation(unittest.TestCase):
    def test_exact_class_beats_neutral(self):
        cards = {
            "10131320": _card("10131320", "甲", class_id=0),
            "10331310": _card("10331310", "乙", class_id=3),
        }
        cid, amb = pick_card_id(list(cards), cards, class_id=3)
        self.assertEqual(cid, "10331310")
        self.assertFalse(amb)

    def test_neutral_beats_other_class(self):
        # 實機：ストームブラスト 候選跨職業，構築為巫師(3)
        cards = {
            "10131320": _card("10131320", "甲", class_id=1),
            "10831310": _card("10831310", "乙", class_id=0),
        }
        cid, amb = pick_card_id(list(cards), cards, class_id=3)
        self.assertEqual(cid, "10831310")
        self.assertFalse(amb)

    def test_cost_breaks_tie(self):
        cards = {
            "1": _card("1", "甲", class_id=0, cost=2),
            "2": _card("2", "乙", class_id=0, cost=5),
        }
        cid, amb = pick_card_id(["1", "2"], cards, class_id=3, cost=5)
        self.assertEqual(cid, "2")
        self.assertFalse(amb)


if __name__ == "__main__":
    unittest.main(verbosity=2)
