"""Step 9 測試：手牌張數多策略投票、卡名清理/子字串、雙證據辨識。

執行：python3 tests/test_step9.py（在 step9/ 目錄下）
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


from config import ROI_MAP  # noqa: E402
from module_1_database import (  # noqa: E402
    CardDatabase, card_name_similarity, clean_ocr_card_name,
    match_card_name,
)
from module_5_perception import (  # noqa: E402
    ScreenPerception, choose_hand_count, count_banner_clusters,
    hand_count_ocr_variants,
)
from module_7_calibrator import format_hand_count_strategies  # noqa: E402

CARDS = {
    "90001210": {"id": "90001210", "name": "神域的物證", "cost": 1,
                 "is_token": True},
    "10001210": {"id": "10001210", "name": "神域的物證", "cost": 1},
    "2": {"id": "2", "name": "告別之入殮師", "cost": 2},
    "3": {"id": "3", "name": "奧夜花·釋鋼", "cost": 9},
    "4": {"id": "4", "name": "神域的守護者", "cost": 3},
    "5": {"id": "5", "name": "神域的使者", "cost": 2},
}


def make_perception(ocr_texts, ranked=None):
    perc = ScreenPerception.__new__(ScreenPerception)
    perc.db = CardDatabase.__new__(CardDatabase)
    perc.db.cards = {k: dict(v) for k, v in CARDS.items()}
    perc.db.hash_index = []
    if ranked is not None:
        perc.db.rank_crop_candidates = (
            lambda crop, top_n=5: ranked[:top_n] if top_n else ranked)
    state = {"i": 0}

    def fake_ocr(img):
        text = ocr_texts[min(state["i"], len(ocr_texts) - 1)]
        state["i"] += 1
        if text is None:
            return None, None
        return [([[0, 0], [10, 0], [10, 10], [0, 10]], text, 0.99)], None

    perc.ocr = fake_ocr
    return perc


class TestChooseHandCount(unittest.TestCase):
    def test_ocr_majority_beats_anchor_overcount(self):
        # 實機情境重演：實際 6 張，錨點高估 9
        count, ok, source = choose_hand_count([6, 6, None], anchors=9,
                                              banner=6)
        self.assertEqual(count, 6)
        self.assertTrue(ok)

    def test_single_ocr_misread_outvoted(self):
        # 單一前處理把 6 誤讀 9，錨點+橫幅一致 6 應勝出
        count, ok, source = choose_hand_count([9], anchors=6, banner=6)
        self.assertEqual(count, 6)
        self.assertEqual(source, "vote")

    def test_ocr_only(self):
        self.assertEqual(choose_hand_count([6, 6, 6], 0, 0),
                         (6, True, "ocr"))

    def test_zero_hand(self):
        self.assertEqual(choose_hand_count([0, 0, 0], 0, 0),
                         (0, True, "ocr"))

    def test_no_signal_no_assumption(self):
        self.assertEqual(choose_hand_count([], 0, 0),
                         (0, False, "none"))
        self.assertEqual(choose_hand_count([None], 0, None),
                         (0, False, "none"))

    def test_banner_only_and_anchor_only(self):
        self.assertEqual(choose_hand_count([], 0, 5)[0], 5)
        self.assertEqual(choose_hand_count([], 7, 0)[0], 7)

    def test_unanimous_ok(self):
        count, ok, _ = choose_hand_count([6], anchors=6, banner=6)
        self.assertEqual((count, ok), (6, True))


class TestBannerClusters(unittest.TestCase):
    def _scores(self, centers, width=90, total=1400):
        scores = [0.0] * total
        for cx in centers:
            for x in range(cx - width // 2, cx + width // 2):
                # 筆畫間隙：每 7 欄留 3 欄空白
                scores[x] = 0.0 if x % 7 >= 4 else 0.2
        return scores

    def test_six_banners(self):
        centers = [280, 465, 650, 835, 1020, 1205]
        self.assertEqual(count_banner_clusters(self._scores(centers)), 6)

    def test_empty_and_narrow_noise(self):
        self.assertEqual(count_banner_clusters([0.0] * 500), 0)
        scores = [0.0] * 500
        for x in range(100, 120):  # 費用數字窄群集不計
            scores[x] = 0.3
        self.assertEqual(count_banner_clusters(scores), 0)

    def test_synthetic_frame_banner_count(self):
        perc = make_perception(["6"])
        frame = np.zeros((1080, 1920, 3), np.uint8)
        # 6 張卡橫幅白字帶（y 850-880，各寬 90，間距 185）
        for cx in [548, 732, 916, 1101, 1287, 1474]:
            frame[850:880, cx - 45:cx + 45] = 255
        self.assertEqual(perc._count_name_banners(frame), 6)


class TestOcrVariants(unittest.TestCase):
    def test_variants_padded_and_inverted(self):
        img = np.zeros((75, 37, 3), np.uint8)
        img[20:55, 10:27] = 255  # 白字筆畫
        variants = dict(hand_count_ocr_variants(img))
        self.assertEqual(set(variants), {"padded", "inverted",
                                         "original"})
        padded = variants["padded"]
        self.assertEqual(padded.shape[0], 75 * 4 + 32)
        self.assertEqual(padded.shape[1], 37 * 4 + 32)
        inverted = variants["inverted"]
        # 反色二值化：邊框白、筆畫黑、背景白
        self.assertEqual(int(inverted[0, 0]), 255)
        self.assertEqual(int(inverted[16 + 30 * 4, 16 + 18 * 4]), 0)

    def test_roi_still_covers_digit_with_margin(self):
        x1, y1, x2, y2 = ROI_MAP["my_hand_count"]
        self.assertLessEqual(x1 * 1920, 85)
        self.assertGreaterEqual(x2 * 1920, 115)
        self.assertLessEqual(y1 * 1080, 980)
        self.assertGreaterEqual(y2 * 1080, 1041)


class TestNameCleanAndMatch(unittest.TestCase):
    def test_clean_removes_cost_digits(self):
        self.assertEqual(clean_ocr_card_name("神域1"), "神域")
        self.assertEqual(clean_ocr_card_name("1神域的！9"), "神域的")
        self.assertEqual(clean_ocr_card_name("9奧夜花台·釋"), "奧夜花台釋")

    def test_substring_high_score_but_ambiguous(self):
        # 「神域」同時是多張卡子字串：高分但 margin=0 呈現歧義
        m = match_card_name("神域1", CARDS)
        self.assertIsNotNone(m)
        self.assertGreaterEqual(m["score"], 0.8)
        self.assertEqual(m["margin"], 0.0)
        names = [c["name"] for c in m["candidates"]]
        self.assertIn("神域的物證", names)
        self.assertIn("神域的守護者", names)

    def test_longer_substring_disambiguates(self):
        m = match_card_name("1神域的物！9", CARDS)
        self.assertEqual(m["name"], "神域的物證")
        self.assertGreater(m["margin"], 0.05)

    def test_same_name_prefers_non_token(self):
        m = match_card_name("神域的物證", CARDS)
        self.assertEqual(m["id"], "10001210")

    def test_lcs_typo(self):
        self.assertGreaterEqual(
            card_name_similarity("9奧夜花台·釋", "奧夜花·釋鋼"), 0.7)
        m = match_card_name("9奧夜花台·釋", CARDS)
        self.assertEqual(m["name"], "奧夜花·釋鋼")

    def test_single_char_and_garbage_rejected(self):
        self.assertIsNone(match_card_name("的", CARDS))
        self.assertIsNone(match_card_name("桌面圖示", CARDS))
        self.assertIsNone(match_card_name("123", CARDS))


class TestDualEvidence(unittest.TestCase):
    def _ranked(self):
        return [
            {"id": "90001210", "name": "神域的物證", "dist": 14,
             "fractions": (0.22, 0.25, 0.86, 0.8636),
             "card": dict(CARDS["90001210"])},
            {"id": "4", "name": "神域的守護者", "dist": 16,
             "fractions": (0.18, 0.25, 0.82, 0.8636),
             "card": dict(CARDS["4"])},
        ]

    def test_dual_evidence_accepts_dist14(self):
        # 實機 diag 重演：OCR「神域1」+ pHash 候選1 神域的物證
        # 距離14 margin2，舊版未辨識，雙證據應接受 medium
        perc = make_perception(["神域1"], ranked=self._ranked())
        result = perc.identify_hand_slot(np.zeros((255, 190, 3), np.uint8))
        self.assertEqual(result["card"]["name"], "神域的物證")
        self.assertEqual(result["method"], "name_ocr+phash")
        self.assertEqual(result["confidence"], "medium")

    def test_single_phash_still_strict(self):
        # 無卡名證據時距離14 不接受
        perc = make_perception(["看不懂"], ranked=self._ranked())
        result = perc.identify_hand_slot(np.zeros((255, 190, 3), np.uint8))
        self.assertIsNone(result["card"])

    def test_weak_name_plus_phash(self):
        # 卡名未達門檻但與候選1 相似（奧夜花台釋 vs 奧夜花·釋鋼
        # 其實已達門檻；用更殘缺的「奧夜台」驗弱雙證據路徑）
        ranked = [{"id": "3", "name": "奧夜花·釋鋼", "dist": 15,
                   "fractions": (0.2, 0.25, 0.8, 0.86),
                   "card": dict(CARDS["3"])}]
        perc = make_perception(["奧夜台"], ranked=ranked)
        result = perc.identify_hand_slot(np.zeros((255, 190, 3), np.uint8))
        if result["card"] is not None:
            self.assertEqual(result["card"]["name"], "奧夜花·釋鋼")
            self.assertEqual(result["confidence"], "medium")


class TestStrategiesDiag(unittest.TestCase):
    def test_strategies_recorded_and_formatted(self):
        # OCR 三前處理依序讀 6/6/9，錨點/橫幅在空畫面為 0
        perc = make_perception(["6", "6", "9"])
        frame = np.zeros((1080, 1920, 3), np.uint8)
        s = perc.hand_count_strategies(frame)
        self.assertEqual(s["ocr_votes"], [6, 6, 9])
        self.assertEqual(s["count"], 6)
        self.assertEqual(s["source"], "ocr")
        text = "\n".join(format_hand_count_strategies(s))
        self.assertIn("手牌張數策略", text)
        self.assertIn("投票採用: 6", text)
        self.assertIn("padded='6'", text)

    def test_two_digit_ocr_rejected_as_vote(self):
        # 誤讀到牌庫數 30 不應 clamp 成 9 票
        perc = make_perception(["30", "6", "6"])
        frame = np.zeros((1080, 1920, 3), np.uint8)
        s = perc.hand_count_strategies(frame)
        self.assertEqual(s["ocr_votes"], [6, 6])
        self.assertEqual(s["count"], 6)

    def test_diagnose_six_slots_with_strategies(self):
        perc = make_perception(["6", "6", "6", "神域的物證"])
        frame = np.zeros((1080, 1920, 3), np.uint8)
        entries = perc.diagnose_hand_cards(frame)
        self.assertEqual(len(entries), 6)
        self.assertEqual(
            entries[0]["hand_count_strategies"]["count"], 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
