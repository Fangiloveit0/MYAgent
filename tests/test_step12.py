"""Step 12 測試：主流構築 card_id 對應工具。

執行：python3 tests/test_step12.py（在 step12/ 目錄下）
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
    build_name_index, has_kana, map_draft, pick_card_id,
    validate_mapped,
)
from module_1_database import parse_raw_card  # noqa: E402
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


class TestNameIndexAndPick(unittest.TestCase):
    def test_index_uses_name_ja(self):
        index = build_name_index(_cards(), name_keys=("name_ja",))
        self.assertEqual(index["テストカード0"], ["10100000"])

    def test_pick_prefers_class_and_deck_card(self):
        cards = {
            "1": _card("1", "甲", class_id=2),
            "2": _card("2", "乙", class_id=1),
            "3": _card("3", "丙", class_id=1, is_token=True),
        }
        cid, amb = pick_card_id(["1", "2", "3"], cards, class_id=1)
        self.assertEqual(cid, "2")
        self.assertFalse(amb)

    def test_pick_ambiguous_same_rank(self):
        cards = {"1": _card("1", "甲"), "2": _card("2", "乙")}
        cid, amb = pick_card_id(["1", "2"], cards, class_id=1)
        self.assertTrue(amb)
        self.assertIn(cid, ("1", "2"))

    def test_pick_none(self):
        self.assertEqual(pick_card_id([], {}), (None, False))

    def test_has_kana(self):
        self.assertFalse(has_kana("大遊戯世界"))  # 純漢字日文名無假名
        self.assertTrue(has_kana("グルーミーガールモエル"))
        self.assertFalse(has_kana("神域的物證"))


class TestMapAndValidate(unittest.TestCase):
    def test_map_fills_40_and_validates(self):
        cards = _cards()
        index = build_name_index(cards, name_keys=("name_ja",))
        mapped, report = map_draft(_draft(), index, cards)
        self.assertEqual(report[0]["total"], 40)
        self.assertEqual(report[0]["unresolved"], [])
        self.assertEqual(len(mapped["1"][0]["deck_ids"]), 40)
        problems, _ = validate_mapped(mapped, cards)
        self.assertEqual(problems, [])

    def test_unresolved_listed_not_guessed(self):
        cards = _cards()
        del cards["10100000"]
        index = build_name_index(cards, name_keys=("name_ja",))
        mapped, report = map_draft(_draft(), index, cards)
        self.assertEqual(report[0]["unresolved"], ["テストカード0"])
        self.assertEqual(report[0]["total"], 37)
        problems, _ = validate_mapped(mapped, cards)
        self.assertTrue(any("37" in p for p in problems))

    def test_restricted_card_over_cap_flagged(self):
        cards = _cards()
        draft = _draft()
        draft["1"][0]["deck_cards"][-1]["count"] = 3
        draft["1"][0]["deck_cards"][0]["count"] = 1
        index = build_name_index(cards, name_keys=("name_ja",))
        mapped, _ = map_draft(draft, index, cards)
        problems, _ = validate_mapped(mapped, cards)
        self.assertTrue(any("超過同名上限 1" in p for p in problems))

    def test_unknown_id_in_pool_flagged(self):
        cards = _cards()
        index = build_name_index(cards, name_keys=("name_ja",))
        mapped, _ = map_draft(_draft(), index, cards)
        del cards["10100001"]
        problems, _ = validate_mapped(mapped, cards)
        self.assertTrue(any("不在本機卡池" in p for p in problems))


class TestJapaneseImportDeck(unittest.TestCase):
    def _deck_text(self):
        lines = ["牌組名稱: 日文牌組"]
        lines += [f"テストカード{i} x3" for i in range(13)]
        lines.append("制限カード x1")
        return "\n".join(lines)

    def test_import_via_name_ja_field(self):
        result = parse_deck_text(self._deck_text(), _cards())
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["count"], 40)

    def test_import_via_alias_cache(self):
        cards = {cid: {k: v for k, v in c.items() if k != "name_ja"}
                 for cid, c in _cards().items()}
        alias = {f"テストカード{i}": str(10100000 + i)
                 for i in range(13)}
        alias["制限カード"] = "10199910"
        result = parse_deck_text(self._deck_text(), cards,
                                 alias_index=alias)
        self.assertTrue(result["ok"], result)

    def test_japanese_unknown_hints_build_meta(self):
        result = parse_deck_text("グルーミーガールモエル x3",
                                 _cards())
        self.assertFalse(result["ok"])
        self.assertIn("build-meta", result["error"])


class TestParseRawCardNameJa(unittest.TestCase):
    def test_name_ja_preserved(self):
        card = parse_raw_card({
            "card_id": 10100000, "name": "測試卡",
            "name_ja": "テストカード", "cost": 1, "atk": 1,
            "life": 1, "type": 1, "class": 1})
        self.assertEqual(card["name_ja"], "テストカード")


class TestBundledMetaDecks(unittest.TestCase):
    def test_draft_eight_decks_each_40(self):
        path = os.path.join(SRC, "meta_decks",
                            "meta_archetypes_draft.json")
        with open(path, encoding="utf-8") as f:
            draft = json.load(f)
        archs = [a for v in draft.values() for a in v]
        self.assertEqual(len(archs), 14)  # Step124 補護符主教至14套
        for arch in archs:
            total = sum(e["count"] for e in arch["deck_cards"])
            self.assertEqual(total, 40, arch["name"])
            self.assertTrue(all(e["count"] <= 3
                                for e in arch["deck_cards"]))

    def test_txt_files_present(self):
        meta_dir = os.path.join(SRC, "meta_decks")
        txts = [f for f in os.listdir(meta_dir)
                if f.endswith(".txt")]
        self.assertEqual(len(txts), 14)  # Step124


if __name__ == "__main__":
    unittest.main(verbosity=2)
