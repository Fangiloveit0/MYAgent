"""線BD255：感知快照欄位完整性守衛。

涵蓋：場上護符登記 amulet_entities（非從者）、對手 PP
（opp_pp ROI）填入 env、對手手牌數（opp_hand_count ROI）
決定抽樣手牌張數；OCR 失敗皆回退並標 low_confidence。
stub 模式同 test_step25a。
"""
import os
import sys
import threading
import types
import unittest

import numpy as np

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))


def _install_stubs():
    cv2 = types.ModuleType("cv2")
    cv2.COLOR_BGR2RGB = 4
    cv2.COLOR_BGR2HSV = 40
    cv2.RETR_EXTERNAL = 0
    cv2.CHAIN_APPROX_SIMPLE = 2
    cv2.cvtColor = lambda img, code: img
    cv2.resize = lambda img, size: np.zeros(
        (size[1], size[0], 3), dtype=np.uint8)
    cv2.absdiff = lambda a, b: np.abs(
        a.astype(int) - b.astype(int)).astype(np.uint8)
    cv2.inRange = lambda img, lo, hi: np.zeros(
        img.shape[:2], dtype=np.uint8)
    cv2.bitwise_or = lambda a, b: np.bitwise_or(a, b)
    cv2.findContours = lambda *a, **k: ([], None)
    cv2.boundingRect = lambda c: (0, 0, 20, 20)
    cv2.getRotationMatrix2D = lambda *a, **k: np.eye(
        2, 3, dtype=np.float32)
    cv2.warpAffine = lambda img, m, size: img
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

    imagehash.phash = lambda img, hash_size=8: FakeHash([0] * 64)
    imagehash.hex_to_hash = lambda h: FakeHash([0] * 64)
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

    class QWidget:
        def setWindowFlags(self, flags):
            pass

        def setAttribute(self, attr):
            pass

        def setGeometry(self, *a):
            pass

        def update(self):
            pass

    qt_widgets.QApplication = QApplication
    qt_widgets.QWidget = QWidget
    qt_core = types.ModuleType("PyQt6.QtCore")
    qt_core.Qt = types.SimpleNamespace(
        WindowType=types.SimpleNamespace(
            FramelessWindowHint=1, WindowStaysOnTopHint=2,
            WindowTransparentForInput=4, Tool=8),
        WidgetAttribute=types.SimpleNamespace(
            WA_TranslucentBackground=1),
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

_install_stubs()

import config  # noqa: E402
_r = sys.modules.get("rapidocr_onnxruntime")
if _r is not None and not hasattr(_r, "RapidOCR"):
    _r.RapidOCR = object
from module_5_perception import (  # noqa: E402
    MatchLifecycleTracker, ScreenPerception, ZeroDiskRingBuffer)


def _card(cid, **kw):
    base = {"id": cid, "name": cid, "cost": 2, "atk": 2, "hp": 2,
            "type": "follower", "target": "none", "keywords": [],
            "effects": {}, "effects_v2": {"branches": []}}
    base.update(kw)
    return base


class TestSnapshotCompleteness(unittest.TestCase):
    def _perc(self, my_board, opp_board, opp_hand=(7, True),
              opp_pp=(3, 5, True)):
        belief = types.SimpleNamespace(
            active_class_id="unknown",
            sample_hidden_pool=lambda: [_card(f"h{i}")
                                        for i in range(40)],
            set_opp_class=lambda *a, **k: None,
            reset_for_new_match=lambda *a, **k: None)
        perc = ScreenPerception.__new__(ScreenPerception)
        perc.db = types.SimpleNamespace(cards={})
        perc.deck_mgr = types.SimpleNamespace(
            active_deck_name="deck",
            get_remaining_self_deck=lambda h, seen: [_card("d")] * 20)
        perc.belief = belief
        perc.ring_buffer = ZeroDiskRingBuffer(1080, 1920)
        perc.fsm = MatchLifecycleTracker(belief)
        perc.fsm.is_first_player = True
        perc.last_known = {}
        perc.last_snapshot_meta = {}
        perc.camera = types.SimpleNamespace(
            grab=lambda: np.zeros((1080, 1920, 3), dtype=np.uint8))
        perc.ocr = lambda img: (None, None)
        perc._lock = threading.RLock()
        perc.extract_all_hand_cards = lambda frame, pp: (
            [_card("a")], [config.ROI_MAP["my_hand_slots"][0]])
        perc.detect_board_boxes = lambda frame, side: \
            config.board_slot_boxes(
                len(my_board) if side == "my" else len(opp_board),
                side)
        boards = {"my": list(my_board), "opp": list(opp_board)}

        def identify(img):
            # 我方格高 230px、對手 205px（同 test_step25a）
            side = "my" if img.shape[0] > 215 else "opp"
            return boards[side].pop(0), 2, 2

        perc.identify_board_slot = identify
        perc._color_ratio = lambda img, hsv: 0.0
        perc._read_orb_count = lambda frame, roi, hsv, key: (2, True)
        perc._read_int_safe = lambda img, key, d, lo, hi: (
            opp_hand if key == "opp_hand_count"
            else (20, True) if "hp" in key else (0, True))
        perc._extract_opp_class_icon = lambda frame: {
            "opp_class_id": "unknown"}
        perc._extract_class_icon = lambda frame, key: {
            "opp_class_id": "unknown"}
        perc._read_deck_count = lambda frame, key: (25, True)
        # 我方 PP 4/6、對手 PP 以 opp_pp 參數注入
        perc._ocr_text = lambda img: "4/6"
        import module_5_perception as m5
        orig_parse = m5.parse_pp_text
        calls = {"n": 0}

        def fake_parse(text):
            calls["n"] += 1
            return (4, 6, True) if calls["n"] == 1 else opp_pp

        self._orig_parse = orig_parse
        m5.parse_pp_text = fake_parse
        self.addCleanup(setattr, m5, "parse_pp_text", orig_parse)
        return perc

    def test_board_amulet_registered_not_follower(self):
        sigil = _card("sigil", type="amulet", atk=0, hp=0,
                      effects_v2={"is_earth_sigil": True,
                                  "branches": []})
        ev = _card("ev", type="3", atk=0, hp=0, countdown=2,
                   effects_v2={"countdown": 2, "branches": [
                       {"trigger": "act", "actions": []}]})
        perc = self._perc([sigil, _card("f1")], [ev, _card("f2")])
        perc.fsm.evidence_count = [0, 3]
        env, _ = perc.capture_full_snapshot()
        self.assertEqual([f.card_id for f in env.boards[0]], ["f1"])
        self.assertEqual([f.card_id for f in env.boards[1]], ["f2"])
        self.assertEqual(env.amulet_count, [1, 1])
        self.assertEqual(env.amulet_entities[0][0]["card"]["id"],
                         "sigil")
        self.assertEqual(env.amulet_entities[1][0]["countdown"], 2)
        # 土印攜帶數與 env.earth_sigils 同步（掃描 1）
        self.assertEqual(env.earth_sigils[0], 1)
        self.assertEqual(
            env.amulet_entities[0][0].get("earth_sigils"), 1)

    def test_opp_pp_and_hand_count_filled(self):
        perc = self._perc([], [])
        env, _ = perc.capture_full_snapshot()
        self.assertEqual(env.max_pp, [6, 5])
        self.assertEqual(env.cur_pp[1], 3)
        self.assertEqual(len(env.hands[1]), 7)
        self.assertEqual(len(env.decks[1]), 33)
        self.assertEqual(
            perc.last_snapshot_meta["opp_hand_count"],
            {"count": 7, "ok": True})

    def test_opp_pp_hand_ocr_fail_fallback_low_confidence(self):
        perc = self._perc([], [], opp_hand=(5, False),
                          opp_pp=(0, 0, False))
        env, _ = perc.capture_full_snapshot()
        # 先攻我方 max6 -> 對手 max 推導 5；手牌回退 5
        self.assertEqual(env.max_pp[1], 5)
        self.assertEqual(len(env.hands[1]), 5)
        low = perc.last_snapshot_meta["low_confidence"]
        self.assertIn("opp_pp", low)
        self.assertIn("opp_hand_count", low)


if __name__ == "__main__":
    unittest.main()
