"""Step 7 測試：手牌多假設辨識/診斷、回合校正、記牌器推估標示、
覆蓋率統計、訓練進度。

執行：python3 tests/test_step7.py（在 step7/ 目錄下）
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

from collections import Counter  # noqa: E402
from module_1_database import (  # noqa: E402
    ART_CROP_FRACTIONS, CardDatabase, art_query_fractions,
    compute_art_phash, crop_art_region, query_art_hashes,
)
from module_3_belief_tracker import PlayerDeckManager  # noqa: E402
from module_4_brain import format_train_progress  # noqa: E402
from module_5_perception import (  # noqa: E402
    MatchLifecycleTracker, estimate_turn,
)
from module_6_overlay import tracker_panel_lines  # noqa: E402
from module_7_calibrator import format_identify_entry  # noqa: E402
from tracker_panel import (  # noqa: E402
    build_from_managers, build_tracker_panel_data,
)
from compile_effects_llm import (  # noqa: E402
    effects_coverage, format_coverage_summary,
)


def make_card(cid, **extra):
    card = {"id": str(cid), "name": f"卡{cid}", "class_id": 0,
            "cost": 2, "atk": 2, "hp": 2, "type": "follower",
            "target": "none", "keywords": [], "effects": {},
            "raw_text": "", "phash": ""}
    card.update(extra)
    return card


def make_db(cards):
    db = CardDatabase.__new__(CardDatabase)
    db.db_path = "/nonexistent/cards.json"
    db.cards = {c["id"]: c for c in cards}
    db.hash_index = []
    return db


def synthetic_card():
    """200x280 全卡圖：邊框 + 中央插畫（非對稱圖案）。"""
    img = Image.new("RGB", (200, 280), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle([30, 55, 170, 220], fill=(30, 30, 90))
    draw.ellipse([55, 70, 120, 150], fill=(255, 255, 255))
    draw.rectangle([100, 150, 165, 215], fill=(200, 40, 40))
    draw.rectangle([35, 180, 80, 218], fill=(20, 180, 60))
    return img


def make_identify_db(entries):
    db = make_db([make_card(cid) for cid, _ in entries])
    import imagehash
    db.hash_index = [
        (cid, imagehash.hex_to_hash(compute_art_phash(img)),
         db.cards[cid]) for cid, img in entries]
    return db


class TestMultiFractionIdentify(unittest.TestCase):
    def test_variants_include_base_and_clamped(self):
        variants = art_query_fractions()
        self.assertIn(ART_CROP_FRACTIONS, variants)
        self.assertGreater(len(variants), 4)
        for fx1, fy1, fx2, fy2 in variants:
            self.assertTrue(0 <= fx1 < fx2 <= 1)
            self.assertTrue(0 <= fy1 < fy2 <= 1)

    def test_query_hashes_count(self):
        hashes = query_art_hashes(synthetic_card())
        self.assertEqual(len(hashes), len(art_query_fractions()))

    def test_truncated_hand_crop_identified(self):
        """手牌只看見全卡上方 88% 時，多假設應找回正確卡。"""
        full = synthetic_card()
        other = Image.new("RGB", (200, 280), (0, 0, 0))
        draw = ImageDraw.Draw(other)
        for x in range(0, 200, 25):
            draw.rectangle([x, 0, x + 12, 280], fill=(255, 255, 255))
        db = make_identify_db([("a", full), ("b", other)])
        hand = full.crop((0, 0, 200, int(280 * 0.88)))
        ranked = db.rank_crop_candidates(np.asarray(hand), top_n=2)
        self.assertEqual(ranked[0]["id"], "a")
        found = db.identify_crop_detailed(np.asarray(hand))
        self.assertIsNotNone(found)
        self.assertEqual(found["card"]["id"], "a")
        self.assertIn("fractions", found)

    def test_rank_no_threshold_for_diag(self):
        db = make_identify_db([("a", synthetic_card())])
        alien = Image.new("RGB", (200, 280), (128, 128, 128))
        ranked = db.rank_crop_candidates(np.asarray(alien), top_n=1)
        self.assertEqual(len(ranked), 1)  # 診斷不套門檻
        self.assertIn("dist", ranked[0])

    def test_format_identify_entry(self):
        entry = {
            "index": 2, "box_px": (600, 855, 790, 1080),
            "candidates": [
                {"id": "1", "name": "神域的物證", "dist": 8,
                 "fractions": ART_CROP_FRACTIONS},
                {"id": "2", "name": "其他", "dist": 20,
                 "fractions": ART_CROP_FRACTIONS},
            ],
            "identified": None,
        }
        text = "\n".join(format_identify_entry(entry))
        self.assertIn("hand_crop_2.png", text)
        self.assertIn("神域的物證", text)
        self.assertIn("margin（次佳-最佳）: 12", text)
        self.assertIn("未辨識", text)


class TestEstimateTurn(unittest.TestCase):
    def test_pp6_corrects_turn2(self):
        self.assertEqual(estimate_turn(2, 6), 6)
        self.assertEqual(estimate_turn(1, 6), 6)

    def test_never_decreases(self):
        self.assertEqual(estimate_turn(6, 3), 6)
        self.assertEqual(estimate_turn(6, 0), 6)
        self.assertEqual(estimate_turn(6, None), 6)

    def test_clamped(self):
        self.assertEqual(estimate_turn(1, 10), 10)
        self.assertEqual(estimate_turn(99, 10), 15)

    def test_fsm_update_syncs_turn(self):
        belief = types.SimpleNamespace(
            reset_for_new_match=lambda cid: None,
            observe_opponent_board=lambda ids: [])
        fsm = MatchLifecycleTracker(belief)
        fsm.update({"my_max_pp": 6, "is_my_turn": True,
                    "my_hp": 15, "opp_hp": 20})
        self.assertEqual(fsm.turn, 6)


class TestTrackerEstimated(unittest.TestCase):
    def test_panel_estimated_flag_and_lines(self):
        panel = build_tracker_panel_data(
            remaining_cards=[make_card(1)] * 3,
            deck_imported=False)
        self.assertTrue(panel["self"]["estimated"])
        self.assertFalse(panel["self"]["deck_imported"])
        text = "\n".join(t for t, _ in tracker_panel_lines(panel))
        self.assertIn("未匯入牌組（顯示為推估）", text)
        self.assertIn("（推估）", text)

    def test_panel_imported_no_warning(self):
        panel = build_tracker_panel_data(
            remaining_cards=[make_card(1)], deck_imported=True)
        text = "\n".join(t for t, _ in tracker_panel_lines(panel))
        self.assertNotIn("未匯入牌組", text)

    def test_opponent_key_cards_capped_at_3(self):
        """舊種子構築 28 張同名不可再顯示（面板防線）。"""
        arch = {"name": "海盜快攻皇家",
                "deck_ids": ["g"] * 28 + ["x"] * 3}
        lookup = {"g": make_card("g", name="鋼鐵守護者", cost=3),
                  "x": make_card("x", cost=1)}
        panel = build_tracker_panel_data(
            posteriors=[(arch, 0.65)], card_lookup=lookup)
        rows = {r["id"]: r for r in panel["opponent"]["rows"]}
        self.assertEqual(rows["g"]["remaining"], 3)
        self.assertEqual(panel["opponent"]["total_remaining"], 6)

    def test_build_from_managers_detects_no_deck(self):
        db = make_db([make_card(1)])
        deck_mgr = PlayerDeckManager.__new__(PlayerDeckManager)
        deck_mgr.db = db
        deck_mgr.saved_decks = {}
        deck_mgr.active_deck_name = ""
        deck_mgr.active_deck_ids = []
        self.assertFalse(deck_mgr.has_imported_deck)
        panel = build_from_managers(deck_mgr, None)
        self.assertTrue(panel["self"]["estimated"])
        deck_mgr.active_deck_ids = ["1"] * 40
        self.assertTrue(deck_mgr.has_imported_deck)


class TestCoverageSummary(unittest.TestCase):
    def test_three_categories(self):
        cards = {
            "1": make_card(1, raw_text="【守護】"),
            "2": make_card(2, raw_text="選擇1個模式：複製自己場上的從者。"),
            "3": make_card(3, raw_text=""),
        }
        cov = effects_coverage(cards)
        self.assertEqual(cov["total"], 3)
        self.assertEqual(cov["no_text"], 1)
        self.assertEqual(cov["fully_parsed"] + cov["needs_llm"],
                         cov["with_text"])
        text = "\n".join(format_coverage_summary(cov))
        self.assertIn("完整解析", text)
        self.assertIn("needs_llm", text)
        self.assertIn("無技能文字: 1 張", text)


class TestTrainProgress(unittest.TestCase):
    def test_format(self):
        line = format_train_progress(2, 5, 120.0, 300, steps=45)
        self.assertIn("2/5", line)
        self.assertIn("45 步", line)
        self.assertIn("已耗時 120s", line)
        self.assertIn("平均 60.0s/episode", line)
        self.assertIn("預估剩餘 180s", line)


if __name__ == "__main__":
    unittest.main(verbosity=2)
