"""Step 11 測試：費用/語言消歧、文字牌表匯入。

執行：python3 tests/test_step11.py（在 step11/ 目錄下）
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
            # 真 torch 優化器必有 param_groups；train_offline_v2
            # 每回合走訪 param_groups 調 lr，缺了即 AttributeError。
            # 全 discover 執行時此 stub（test_step11 最先安裝）
            # 決定 module_4_brain 綁定的 torch，後面
            # test_step49a/54/55 自帶 param_groups 的 stub 裝不上。
            param_groups=[{"lr": k.get("lr", 1e-3)}],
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



from module_1_database import match_card_name  # noqa: E402
from module_3_belief_tracker import (  # noqa: E402
    PlayerDeckManager, parse_deck_text,
)
from module_5_perception import parse_hand_cost_text  # noqa: E402
from module_7_calibrator import format_identify_entry  # noqa: E402


def _card(cid, name, cost, **kw):
    return {"id": cid, "name": name, "cost": cost,
            "atk": 1, "hp": 1, "type": "follower", **kw}


# 實機情境：OCR「奧夜花」，同前綴兩卡費用不同
AMBIG_CARDS = {
    "90009910": _card("90009910", "奧夜花·釋鋼", 9),
    "10551310": _card("10551310", "奧夜花の開戰", 5),
}


class TestCostDisambiguation(unittest.TestCase):
    def test_cost_picks_correct_same_prefix(self):
        m = match_card_name("奧夜花", AMBIG_CARDS, ocr_cost=9)
        self.assertEqual(m["name"], "奧夜花·釋鋼")
        self.assertGreater(m["margin"], 0.05)

    def test_cost_other_value_picks_other(self):
        m = match_card_name("奧夜花", AMBIG_CARDS, ocr_cost=5)
        self.assertEqual(m["name"], "奧夜花の開戰")

    def test_kana_penalty_without_cost(self):
        # 無費用證據時中文名優先，不被日文名以微小分差搶先
        m = match_card_name("奧夜花", AMBIG_CARDS)
        self.assertEqual(m["name"], "奧夜花·釋鋼")

    def test_clear_match_not_flipped_by_wrong_cost(self):
        # 完整卡名明確命中時，費用 OCR 誤讀不翻轉結果
        cards = dict(AMBIG_CARDS)
        cards["90001210"] = _card("90001210", "神域的物證", 1)
        m = match_card_name("神域的物證", cards, ocr_cost=9)
        self.assertEqual(m["name"], "神域的物證")

    def test_candidates_carry_cost_and_adj(self):
        m = match_card_name("奧夜花", AMBIG_CARDS, ocr_cost=9)
        self.assertEqual(m["ocr_cost"], 9)
        self.assertEqual(m["candidates"][0]["cost"], 9)
        self.assertIn("adj_score", m["candidates"][0])


class TestParseHandCost(unittest.TestCase):
    def test_values(self):
        self.assertEqual(parse_hand_cost_text("9"), 9)
        self.assertEqual(parse_hand_cost_text("10"), 10)
        self.assertEqual(parse_hand_cost_text("0"), 0)

    def test_rejects_implausible(self):
        self.assertIsNone(parse_hand_cost_text("30"))
        self.assertIsNone(parse_hand_cost_text(""))
        self.assertIsNone(parse_hand_cost_text(None))
        self.assertIsNone(parse_hand_cost_text("PP"))


def _deck_cards(n_kinds=14):
    cards = {}
    for i in range(n_kinds):
        cid = str(10000000 + i)
        cards[cid] = _card(cid, f"測試卡{i}", i % 8)
    return cards


def _deck_text(cards, name="我的牌組"):
    lines = [f"牌組名稱: {name}", "# 註解行"]
    ids = list(cards)
    # 13 種 x3 + 1 種 x1 = 40
    for cid in ids[:13]:
        lines.append(f"{cards[cid]['name']} x3")
    lines.append(f"{cards[ids[13]]['name']} x1")
    return "\n".join(lines)


class TestParseDeckText(unittest.TestCase):
    def setUp(self):
        self.cards = _deck_cards()

    def test_name_quantity_format(self):
        r = parse_deck_text(_deck_text(self.cards), self.cards)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["count"], 40)
        self.assertEqual(r["name"], "我的牌組")

    def test_alternate_formats(self):
        ids = list(self.cards)
        lines = [f"3x {self.cards[ids[0]]['name']}",
                 f"{self.cards[ids[1]]['name']} ×3",
                 f"{self.cards[ids[2]]['name']} 3張",
                 f"{ids[3]} x3"]
        for cid in ids[4:13]:
            lines.append(f"{self.cards[cid]['name']} x3")
        lines.append(f"{self.cards[ids[13]]['name']} x1")
        r = parse_deck_text("\n".join(lines), self.cards)
        self.assertTrue(r["ok"], r)

    def test_id_list_format(self):
        ids = list(self.cards)
        deck = []
        for cid in ids[:13]:
            deck += [cid] * 3
        deck.append(ids[13])
        r = parse_deck_text(" ".join(deck), self.cards)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["count"], 40)

    def test_unknown_and_count_errors(self):
        r = parse_deck_text("不存在的卡 x3", self.cards)
        self.assertFalse(r["ok"])
        self.assertEqual(len(r["unknown"]), 1)
        r = parse_deck_text(f"{self.cards['10000000']['name']} x3",
                            self.cards)
        self.assertFalse(r["ok"])
        self.assertIn("40", r["error"])

    def test_over_cap_truncated_with_warning(self):
        text = _deck_text(self.cards).replace("測試卡0 x3", "測試卡0 x5")
        r = parse_deck_text(text, self.cards)
        self.assertTrue(r["warnings"])
        self.assertEqual(r["count"], 40)

    def test_url_rejected_unverified(self):
        r = parse_deck_text(
            "https://shadowverse-wb.com/cht/deck/abc", self.cards)
        self.assertFalse(r["ok"])
        self.assertIn("未驗證", r["error"])

    def test_token_name_not_importable(self):
        cards = dict(self.cards)
        cards["90000001"] = _card("90000001", "衍生物卡", 1,
                                  is_token=True)
        r = parse_deck_text("衍生物卡 x3", cards)
        self.assertFalse(r["ok"])


class TestImportDeck(unittest.TestCase):
    def test_import_sets_active_and_remaining(self):
        cards = _deck_cards()
        db = types.SimpleNamespace(cards=cards,
                                   deck_cards=lambda: list(cards.values()))
        mgr = PlayerDeckManager.__new__(PlayerDeckManager)
        mgr.db = db
        mgr.saved_decks = {}
        mgr.active_deck_name = ""
        mgr.active_deck_ids = []
        mgr._last_clip = ""
        with tempfile.TemporaryDirectory() as tmp:
            import module_3_belief_tracker as m3
            orig = m3.DECKS_DIR
            m3.DECKS_DIR = tmp
            try:
                result = mgr.import_deck_text(_deck_text(cards))
            finally:
                m3.DECKS_DIR = orig
            self.assertTrue(result["ok"], result)
            self.assertTrue(mgr.has_imported_deck)
            self.assertEqual(len(mgr.active_deck_ids), 40)
            remaining = mgr.get_remaining_self_deck(
                ["10000000"], ["10000001"])
            self.assertEqual(len(remaining), 38)


class TestDiagFormat(unittest.TestCase):
    def test_ocr_cost_shown(self):
        lines = format_identify_entry({
            "index": 0, "box_px": (0, 0, 1, 1), "candidates": [],
            "ocr_name": "奧夜花", "ocr_cost": 9,
            "name_match": None, "card": None})
        self.assertTrue(any("OCR 費用: 9" in ln for ln in lines))


if __name__ == "__main__":
    unittest.main()
