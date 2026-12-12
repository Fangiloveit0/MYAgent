"""Step 8 測試：手牌格子校準、卡名 OCR 辨識、空格不辨識。

執行：python3 tests/test_step7.py（在 step8/ 目錄下）
stub 模式同 test_step6（簡化 pHash 為 8x8 灰階門檻）。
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


from config import ROI_MAP, hand_slot_boxes  # noqa: E402
from module_1_database import (  # noqa: E402
    CardDatabase, card_name_similarity, match_card_name,
    normalize_card_name,
)
from module_5_perception import ScreenPerception  # noqa: E402
from module_7_calibrator import format_identify_entry  # noqa: E402

CARDS = {
    "1": {"id": "1", "name": "神域的物證", "cost": 1},
    "2": {"id": "2", "name": "告別之入殮師", "cost": 2},
    "3": {"id": "3", "name": "奧夜花·釋鋼", "cost": 9},
    "4": {"id": "4", "name": "神域的守護者", "cost": 3},
    "5": {"id": "5", "name": "シンイキのあかし", "cost": 1},
}


def make_perception(ocr_texts):
    """ocr_texts: 依序回傳的 OCR 文字清單（最後一個重複）。"""
    perc = ScreenPerception.__new__(ScreenPerception)
    perc.db = CardDatabase.__new__(CardDatabase)
    perc.db.cards = {k: dict(v) for k, v in CARDS.items()}
    perc.db.hash_index = []
    state = {"i": 0}

    def fake_ocr(img):
        text = ocr_texts[min(state["i"], len(ocr_texts) - 1)]
        state["i"] += 1
        if text is None:
            return None, None
        return [([[0, 0], [10, 0], [10, 10], [0, 10]], text, 0.99)], None

    perc.ocr = fake_ocr
    return perc


class TestHandGeometry(unittest.TestCase):
    def test_six_cards_match_measured_centers(self):
        boxes = hand_slot_boxes(6)
        centers = [round((b[0] + b[2]) / 2 * 1920) for b in boxes]
        # 費用圓圈中心 471..1397 + 77 = 卡片中心 548..1474
        for got, want in zip(centers, [548, 732, 916, 1101, 1287, 1474]):
            self.assertAlmostEqual(got, want, delta=8)

    def test_box_top_covers_banner(self):
        for b in hand_slot_boxes(6):
            self.assertAlmostEqual(b[1] * 1080, 825, delta=1)
            self.assertEqual(b[3], 1.0)

    def test_counts_extrapolation_monotonic_spacing(self):
        for count in range(4, 10):
            boxes = hand_slot_boxes(count)
            self.assertEqual(len(boxes), count)
            centers = [(b[0] + b[2]) / 2 for b in boxes]
            self.assertEqual(centers, sorted(centers))

    def test_hand_count_roi_covers_digit(self):
        x1, y1, x2, y2 = ROI_MAP["my_hand_count"]
        # 數字實際約 x 90-107、y 980-1041（1920x1080）
        self.assertLessEqual(x1 * 1920, 90)
        self.assertGreaterEqual(x2 * 1920, 107)
        self.assertLessEqual(y1 * 1080, 980)
        self.assertGreaterEqual(y2 * 1080, 1041)


class TestNameMatch(unittest.TestCase):
    def test_exact_and_punct(self):
        self.assertEqual(normalize_card_name("奧夜花 · 釋鋼"), "奧夜花釋鋼")
        m = match_card_name("神域的物證", CARDS)
        self.assertEqual(m["id"], "1")
        self.assertEqual(m["score"], 1.0)

    def test_ocr_typo_tolerated(self):
        m = match_card_name("神域的物証", CARDS)  # 證->証 錯字
        self.assertEqual(m["id"], "1")
        self.assertGreaterEqual(m["score"], 0.8)

    def test_truncated_banner(self):
        m = match_card_name("告別之入殮", CARDS)
        self.assertEqual(m["id"], "2")

    def test_garbage_rejected(self):
        self.assertIsNone(match_card_name("桌面圖示", CARDS))
        self.assertIsNone(match_card_name("", CARDS))
        self.assertIsNone(match_card_name(None, CARDS))

    def test_similarity_bounds(self):
        self.assertEqual(card_name_similarity("神域的物證", "神域的物證"), 1.0)
        self.assertLess(card_name_similarity("神域的物證", "告別之入殮師"), 0.55)


class TestIdentifyHandSlot(unittest.TestCase):
    def test_name_ocr_priority(self):
        perc = make_perception(["神域的物證"])
        result = perc.identify_hand_slot(np.zeros((255, 190, 3), np.uint8))
        self.assertEqual(result["card"]["id"], "1")
        self.assertEqual(result["method"], "name_ocr")
        self.assertEqual(result["confidence"], "high")

    def test_unknown_when_both_fail(self):
        perc = make_perception(["看不懂的東西"])
        result = perc.identify_hand_slot(np.zeros((255, 190, 3), np.uint8))
        self.assertIsNone(result["card"])
        self.assertEqual(result["method"], "unknown")


class TestHandCountAndEmptySlots(unittest.TestCase):
    def test_diagnose_only_actual_count(self):
        # 第一次 OCR 為手牌張數 6，之後為卡名
        perc = make_perception(["6", "神域的物證"])
        frame = np.zeros((1080, 1920, 3), np.uint8)
        entries = perc.diagnose_hand_cards(frame)
        self.assertEqual(len(entries), 6)
        self.assertEqual(entries[0]["hand_count_source"], "ocr")
        self.assertEqual(entries[0]["card"]["name"], "神域的物證")

    def test_extract_returns_six_cards(self):
        perc = make_perception(["6", "告別之入殮師"])
        frame = np.zeros((1080, 1920, 3), np.uint8)
        cards, boxes = perc.extract_all_hand_cards(frame, cur_pp=6)
        self.assertEqual(len(cards), 6)
        self.assertEqual(len(boxes), 6)
        self.assertTrue(all(c["id"] == "2" for c in cards))

    def test_zero_hand_returns_empty(self):
        perc = make_perception(["0"])
        frame = np.zeros((1080, 1920, 3), np.uint8)
        cards, boxes = perc.extract_all_hand_cards(frame, cur_pp=6)
        self.assertEqual((cards, boxes), ([], []))

    def test_format_entry_shows_ocr(self):
        entry = {"index": 0, "box_px": (457, 825, 647, 1080),
                 "candidates": [], "ocr_name": "神域的物證",
                 "name_match": {"name": "神域的物證", "id": "1",
                                "score": 1.0, "margin": 0.4},
                 "card": {"name": "神域的物證"}, "method": "name_ocr",
                 "confidence": "high", "conflict": False}
        text = "\n".join(format_identify_entry(entry))
        self.assertIn("OCR 卡名", text)
        self.assertIn("方法=name_ocr", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
